"""Fine-tune D-FINE-S to find potholes. Keeps the epoch with the best validation AP50.

    python ml/scripts/train.py --name rdd-india

The model and its training log go to ~/.cache/khanakhondo/runs/<name>.
"""
import argparse
import copy
import json
import math
import time

import torch
from transformers import AutoModelForObjectDetection

from detector import Images, collate, load_coco, predict, to_input
from metrics import ap50
from paths import data_dir, runs_dir

BASE = "ustc-community/dfine-small-coco"
REVISION = "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="folder name for this run")
    parser.add_argument("--country", default="India")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, default=4e-5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--limit", type=int, help="use only this many images, for a quick trial")
    args = parser.parse_args()

    run = runs_dir() / args.name
    if run.exists():
        parser.error(f"{run} already exists. Choose another name.")
    if not torch.cuda.is_available():
        parser.error("PyTorch cannot see a GPU. See ml/README.md.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    source = data_dir() / "rdd2022"
    folder = source / args.country / "train" / "images"
    train = load_coco(source / "coco" / args.country / "train.json")[: args.limit]
    val = load_coco(source / "coco" / args.country / "val.json")[: args.limit]

    model = AutoModelForObjectDetection.from_pretrained(
        BASE, revision=REVISION, ignore_mismatched_sizes=True,
        id2label={0: "pothole"}, label2id={"pothole": 0},
        # Start every candidate box at 1% confidence. The library's default is
        # 1 / (classes + 1), which is 50% for one class and swamps the loss.
        initializer_bias_prior_prob=0.01,
        use_kernels=False,  # do not fetch optional GPU code from the internet
    ).to(device)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimiser = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr}, {"params": rest, "lr": args.lr}],
        weight_decay=1e-4,
    )
    loader = torch.utils.data.DataLoader(
        Images(train, folder, training=True), batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.workers, collate_fn=collate, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    total = args.epochs * len(loader)
    warmup = min(300, total // 10 + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: min(1, (s + 1) / warmup) * (0.05 + 0.95 * (1 + math.cos(math.pi * s / total)) / 2),
    )
    # A running average of the weights is steadier than the weights themselves.
    average = copy.deepcopy(model).eval().requires_grad_(False)

    run.mkdir(parents=True)
    log = {"settings": vars(args), "base": BASE, "revision": REVISION, "epochs": []}
    best, step, started = -1.0, 0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for pixels, targets, _ in loader:
            labels = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=to_input(pixels, device), labels=labels).loss
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimiser.step()
            schedule.step()
            step += 1
            decay = 0.999 * (1 - math.exp(-step / 200))
            with torch.no_grad():
                for a, b in zip(average.state_dict().values(), model.state_dict().values()):
                    if a.dtype.is_floating_point:
                        a.lerp_(b, 1 - decay)
                    else:
                        a.copy_(b)
            loss_sum += loss.detach()
        mean_loss = loss_sum.item() / len(loader)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Loss became {mean_loss} in epoch {epoch}")
        score = ap50(predict(average, val, folder, device, workers=args.workers))
        row = {
            "epoch": epoch, "loss": round(mean_loss, 3), "val_ap50": round(score, 4),
            "minutes": round((time.perf_counter() - started) / 60, 1),
        }
        log["epochs"].append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best = score
            log["best_epoch"] = epoch
            average.save_pretrained(run / "model")
        (run / "log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation AP50 {best:.4f}. Saved in {run}")


if __name__ == "__main__":
    main()
