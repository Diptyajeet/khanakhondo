"""Measure precision, recall and AP50, and write docs/results/<name>-<dataset>.json.

    python ml/scripts/evaluate.py --name rdd-india --choose-threshold
    python ml/scripts/evaluate.py --name rdd-india --dataset kolkata-test \\
        --annotations path/to/coco.json --images path/to/frames

--choose-threshold picks the operating threshold on this dataset and saves it
with the model. Never use it on the Kolkata test roads: that would tune the
model on its own exam. Later evaluations reuse the saved threshold.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForObjectDetection

from detector import load_coco, predict
from metrics import ap50, at_threshold, choose_threshold, error_breakdown
from paths import data_dir, runs_dir

REPO = Path(__file__).resolve().parents[2]
MIN_PRECISION = 0.70


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="run to evaluate")
    parser.add_argument("--dataset", default="rdd2022-india-val", help="label for the report")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--choose-threshold", action="store_true")
    args = parser.parse_args()
    if (args.annotations is None) != (args.images is None):
        parser.error("Give both --annotations and --images, or neither")
    if args.annotations is None and args.dataset != "rdd2022-india-val":
        parser.error("Another dataset needs --annotations and --images")

    source = data_dir() / "rdd2022"
    annotations = args.annotations or source / "coco" / "India" / "val.json"
    images = args.images or source / "India" / "train" / "images"
    run = runs_dir() / args.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForObjectDetection.from_pretrained(run / "model", use_kernels=False).to(device)
    records = load_coco(annotations)
    results = predict(model, records, images, device)

    saved = run / "threshold.json"
    if args.choose_threshold:
        threshold = choose_threshold(results, MIN_PRECISION)
        saved.write_text(json.dumps({"threshold": threshold, "chosen_on": args.dataset}), encoding="utf-8")
    elif not saved.exists():
        parser.error("No saved threshold. Run once with --choose-threshold on tuning data.")
    choice = json.loads(saved.read_text(encoding="utf-8"))

    report = {
        "run": args.name,
        "dataset": args.dataset,
        "images": len(records),
        "potholes": sum(len(b) for _, b in records),
        "ap50": round(ap50(results), 4),
        "threshold_chosen_on": choice["chosen_on"],
        "at_chosen_threshold": at_threshold(results, choice["threshold"]),
        "errors_at_chosen_threshold": error_breakdown(results, choice["threshold"]),
        "at_other_thresholds": [at_threshold(results, t / 10) for t in range(1, 10)],
    }
    path = REPO / "docs" / "results" / f"{args.name}-{args.dataset}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "at_other_thresholds"}, indent=2))


if __name__ == "__main__":
    main()
