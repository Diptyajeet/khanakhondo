"""Convert one RDD2022 country from Pascal VOC to COCO, potholes (D40) only.

Images without a pothole are kept as negatives. The official test images have no
public labels, so validation is held out from the training images. Image numbers
are shuffled and carry no road or GPS information, so near-duplicate frames are
found by appearance and kept on the same side of the split.

    python ml/scripts/rdd2022_convert.py --country India
"""
import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from paths import data_dir

POTHOLE = "D40"
REPO = Path(__file__).resolve().parents[2]


def parse_annotation(path: Path) -> dict:
    root = ET.parse(path).getroot()
    width = int(float(root.findtext("size/width")))
    height = int(float(root.findtext("size/height")))
    objects = []
    for obj in root.iter("object"):
        corners = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
        objects.append((obj.findtext("name").strip(), corners))
    return {"width": width, "height": height, "objects": objects}


def to_coco_box(corners, width, height):
    """Clip to the image and return [x, y, w, h], or None if nothing is left."""
    x1, x2 = (min(max(v, 0), width) for v in (corners[0], corners[2]))
    y1, y2 = (min(max(v, 0), height) for v in (corners[1], corners[3]))
    return [x1, y1, x2 - x1, y2 - y1] if x2 > x1 and y2 > y1 else None


def thumbnail(path: Path) -> np.ndarray:
    """A small grey copy, normalised so a dot product gives the correlation."""
    with Image.open(path) as image:
        image.draft("L", (90, 90))
        pixels = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32).ravel()
    pixels = pixels - pixels.mean()
    return pixels / (np.linalg.norm(pixels) + 1e-6)


def similar_pairs(vectors: np.ndarray, threshold: float) -> list:
    rows, columns = np.where(np.triu(vectors @ vectors.T, k=1) > threshold)
    return list(zip(rows.tolist(), columns.tolist()))


def group_images(count: int, pairs) -> list:
    """Join images linked by any chain of similar pairs. Returns lists of indices."""
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


def choose_validation(groups, val_fraction: float, seed: int) -> set:
    """Pick whole groups at random until validation is large enough."""
    target = round(sum(map(len, groups)) * val_fraction)
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    chosen = set()
    for group in shuffled:
        if len(chosen) + len(group) <= target:
            chosen.update(group)
    return chosen


def build_coco(records: dict) -> dict:
    images, annotations = [], []
    for image_id, (stem, record) in enumerate(sorted(records.items()), start=1):
        width, height = record["width"], record["height"]
        images.append(
            {"id": image_id, "file_name": f"{stem}.jpg", "width": width, "height": height}
        )
        for name, corners in record["objects"]:
            box = to_coco_box(corners, width, height) if name == POTHOLE else None
            if box:
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": box,
                        "area": box[2] * box[3],
                        "iscrowd": 0,
                    }
                )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "pothole"}],
    }


def summarise(coco: dict) -> dict:
    positive = {a["image_id"] for a in coco["annotations"]}
    return {
        "images": len(coco["images"]),
        "images_with_potholes": len(positive),
        "images_without_potholes": len(coco["images"]) - len(positive),
        "potholes": len(coco["annotations"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", default="India")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--similarity", type=float, default=0.96)
    parser.add_argument("--seed", type=int, default=2022)
    args = parser.parse_args()

    root = data_dir() / "rdd2022"
    source = root / args.country
    image_stems = {p.stem for p in (source / "train" / "images").glob("*.jpg")}
    xml_paths = {p.stem: p for p in (source / "train" / "annotations" / "xmls").glob("*.xml")}
    if not image_stems:
        parser.error(f"No images in {source}. Run rdd2022_download.py first.")
    paired = sorted(image_stems & xml_paths.keys())
    records = {stem: parse_annotation(xml_paths[stem]) for stem in paired}

    with ThreadPoolExecutor() as pool:
        paths = [source / "train" / "images" / f"{stem}.jpg" for stem in paired]
        vectors = np.stack(list(pool.map(thumbnail, paths)))
    groups = group_images(len(paired), similar_pairs(vectors, args.similarity))
    val_indices = choose_validation(groups, args.val_fraction, args.seed)
    val = {paired[i] for i in val_indices}
    splits = {
        "train": build_coco({s: r for s, r in records.items() if s not in val}),
        "val": build_coco({s: r for s, r in records.items() if s in val}),
    }
    output = root / "coco" / args.country
    output.mkdir(parents=True, exist_ok=True)
    for name, coco in splits.items():
        (output / f"{name}.json").write_text(json.dumps(coco), encoding="utf-8")

    labels = Counter(name for r in records.values() for name, _ in r["objects"])
    kept = sum(len(c["annotations"]) for c in splits.values())
    report = {
        "country": args.country,
        "split": {
            "similarity": args.similarity,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "groups": len(groups),
            "images_in_shared_groups": sum(len(g) for g in groups if len(g) > 1),
            "largest_group": max(map(len, groups)),
        },
        "labelled_images": len(paired),
        "images_missing_labels": len(image_stems - xml_paths.keys()),
        "labels_missing_images": len(xml_paths.keys() - image_stems),
        "official_test_images_unlabelled": len(list((source / "test" / "images").glob("*.jpg"))),
        "image_sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in records.values()).most_common()),
        "all_label_counts": dict(sorted(labels.items())),
        "pothole_boxes_dropped_as_empty": labels[POTHOLE] - kept,
        "train": summarise(splits["train"]),
        "val": summarise(splits["val"]),
    }
    report_path = REPO / "docs" / "results" / f"rdd2022-{args.country.lower()}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
