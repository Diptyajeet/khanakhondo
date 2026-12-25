"""Save contact sheets of good detections and failures, for docs/results.md.

    python ml/scripts/examples.py --name rdd-india

Good detections are drawn at random from the correct ones above the chosen
threshold. Failures are the 5 most confident false detections and 5 random missed
potholes, at most one per image. Red is the model, green is the human label.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForObjectDetection

from detector import load_coco, predict
from metrics import match
from paths import data_dir, runs_dir

REPO = Path(__file__).resolve().parents[2]
TILE = 360


def tile(path, number, focus, detections, truth):
    """Crop around the box of interest and draw every box."""
    with Image.open(path) as file:
        image = file.convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in truth:
        draw.rectangle(tuple(map(float, box)), outline="lime", width=3)
    for box in detections:
        draw.rectangle(tuple(map(float, box)), outline="red", width=2)
    side = int(min(max(300, 1.6 * max(focus[2] - focus[0], focus[3] - focus[1])), *image.size))
    left = int(np.clip((focus[0] + focus[2]) / 2 - side / 2, 0, image.width - side))
    top = int(np.clip((focus[1] + focus[3]) / 2 - side / 2, 0, image.height - side))
    image = image.crop((left, top, left + side, top + side)).resize((TILE, TILE))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 44, 30), fill="black")
    draw.text((8, 4), str(number), fill="white", font_size=20)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run = runs_dir() / args.name
    threshold = json.loads((run / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    source = data_dir() / "rdd2022"
    folder = source / "India" / "train" / "images"
    records = load_coco(source / "coco" / "India" / "val.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForObjectDetection.from_pretrained(run / "model", use_kernels=False).to(device)
    results = predict(model, records, folder, device)

    good, false, missed = [], [], []
    for index, (boxes, scores, truth) in enumerate(results):
        boxes, scores = boxes[scores >= threshold], scores[scores >= threshold]
        results[index] = (boxes, scores, truth)
        correct, found = match(boxes, scores, truth)
        good += [(index, box, float(s)) for box, s in zip(boxes[correct], scores[correct])]
        false += [(index, box, float(s)) for box, s in zip(boxes[~correct], scores[~correct])]
        missed += [(index, box, None) for box in truth[~found]]

    def one_per_image(items, count, used):
        picked = []
        for item in items:
            if item[0] not in used and len(picked) < count:
                used.add(item[0])
                picked.append(item)
        return picked

    rng = random.Random(args.seed)
    rng.shuffle(good)
    rng.shuffle(missed)
    false.sort(key=lambda item: -item[2])
    used = set()
    failures = one_per_image(false, 5, used) + one_per_image(missed, 5, used)
    for kind, items in (("good", one_per_image(good, 10, set())), ("failures", failures)):
        sheet = Image.new("RGB", (5 * TILE, 2 * TILE))
        for i, (index, box, score) in enumerate(items):
            boxes, _, truth = results[index]
            path = folder / records[index][0]["file_name"]
            sheet.paste(tile(path, i + 1, box, boxes, truth), (i % 5 * TILE, i // 5 * TILE))
            print(kind, i + 1, path.name, "missed" if score is None else f"score {score:.2f}")
        sheet.save(REPO / "docs" / "results" / f"{args.name}-{kind}.jpg", quality=85)


if __name__ == "__main__":
    main()
