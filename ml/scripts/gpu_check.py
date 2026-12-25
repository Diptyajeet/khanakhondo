"""Check that PyTorch can train on the GPU, and time it.

    python ml/scripts/gpu_check.py
    python ml/scripts/gpu_check.py --detector ustc-community/dfine-small-coco

The first form times ResNet-50 on made-up images, on GPU and CPU. The second
times a detector built from its published config with random weights, so no
weights are downloaded. Neither says anything about accuracy.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torchvision

REPO = Path(__file__).resolve().parents[2]


def resnet_step(device, batch, size):
    model = torchvision.models.resnet50(num_classes=10).to(device).train()
    images = torch.randn(batch, 3, size, size, device=device)
    labels = torch.randint(0, 10, (batch,), device=device)
    return model, lambda: torch.nn.functional.cross_entropy(model(images), labels)


def detector_step(device, batch, size, name):
    from transformers import AutoConfig, AutoModelForObjectDetection

    config = AutoConfig.from_pretrained(name, id2label={0: "pothole"}, label2id={"pothole": 0})
    model = AutoModelForObjectDetection.from_config(config).to(device).train()
    images = torch.rand(batch, 3, size, size, device=device)
    # Five fixed boxes per image, as normalised centre-x, centre-y, width, height.
    boxes = torch.tensor([[0.2 * i + 0.1, 0.7, 0.1, 0.08] for i in range(5)], device=device)
    labels = [
        {"class_labels": torch.zeros(5, dtype=torch.long, device=device), "boxes": boxes.clone()}
        for _ in range(batch)
    ]
    return model, lambda: model(pixel_values=images, labels=labels).loss


def time_training(device, model, loss_fn, steps, warmup, batch, amp):
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    on_gpu = device.type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    losses = []
    for step in range(warmup + steps):
        if step == warmup:
            if on_gpu:
                torch.cuda.synchronize()
            start = time.perf_counter()
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        losses.append(loss.detach())
    if on_gpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    values = torch.stack(losses).float().cpu()
    return {
        "device": device.type,
        "batch": batch,
        "timed_steps": steps,
        "images_per_second": round(steps * batch / seconds, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_gpu else None,
        "all_losses_finite": bool(values.isfinite().all()),
        "first_loss": round(values[0].item(), 3),
        "last_loss": round(values[-1].item(), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", help="Hugging Face model id to time instead of ResNet-50")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--no-amp", action="store_true", help="use full 32-bit precision")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a GPU. See ml/README.md.")
    torch.manual_seed(0)
    gpu = torch.device("cuda")
    amp = not args.no_amp
    size = 640 if args.detector else 224
    batch = args.batch or (8 if args.detector else 64)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "workload": args.detector or "resnet50",
        "image_size": size,
        "precision": "bfloat16 autocast" if amp else "float32",
    }
    if args.detector:
        step = detector_step(gpu, batch, size, args.detector)
        report["runs"] = [time_training(gpu, *step, args.steps, 10, batch, amp)]
    else:
        report["runs"] = [
            time_training(gpu, *resnet_step(gpu, batch, size), args.steps, 10, batch, amp),
            time_training(torch.device("cpu"), *resnet_step("cpu", 8, size), 3, 1, 8, amp),
        ]
    name = report["workload"].split("/")[-1] + ("" if amp else "-float32")
    path = REPO / "docs" / "results" / f"gpu-{name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
