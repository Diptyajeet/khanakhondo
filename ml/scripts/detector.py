"""Loading images and running the detector. Shared by training and evaluation."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance

SIZE = 640
MAX_DETECTIONS = 100


def load_coco(path: Path) -> list:
    """Return (image info, boxes as x1, y1, x2, y2) for every image."""
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    boxes = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return [
        (info, np.array(boxes.get(info["id"], []), dtype=np.float32).reshape(-1, 4))
        for info in coco["images"]
    ]


def crop_boxes(boxes, left, top, side, min_visible=0.5):
    """Move boxes into a square crop, dropping those mostly cut off."""
    moved = boxes - np.array([left, top, left, top], dtype=np.float32)
    clipped = moved.clip(0, side)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    visible = (clipped[:, 2:] - clipped[:, :2]).prod(axis=1)
    return clipped[visible >= min_visible * np.maximum(area, 1e-6)]


def augment(image: Image.Image, boxes: np.ndarray, rng: random.Random):
    if rng.random() < 0.5:
        side = int(min(image.size) * rng.uniform(0.6, 1.0))
        left = rng.randint(0, image.width - side)
        # Favour the lower part of the frame, where the road is.
        top = rng.randint((image.height - side) // 2, image.height - side)
        image = image.crop((left, top, left + side, top + side))
        boxes = crop_boxes(boxes, left, top, side)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes = boxes.copy()
        boxes[:, [0, 2]] = image.width - boxes[:, [2, 0]]
    for effect in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = effect(image).enhance(rng.uniform(0.7, 1.3))
    return image, boxes


class Images(torch.utils.data.Dataset):
    def __init__(self, records, folder: Path, training: bool):
        self.records, self.folder, self.training = records, Path(folder), training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        info, boxes = self.records[index]
        with Image.open(self.folder / info["file_name"]) as file:
            image = file.convert("RGB")
        if self.training:
            seed = int(torch.randint(2**31, (1,)))
            image, boxes = augment(image, boxes, random.Random(seed))
        width, height = image.size
        pixels = torch.from_numpy(np.array(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)))
        corners = torch.from_numpy(boxes / np.array([width, height, width, height], dtype=np.float32))
        target = {
            "class_labels": torch.zeros(len(boxes), dtype=torch.long),
            "boxes": torch.cat(((corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]), 1),
        }
        return pixels.permute(2, 0, 1), target, index


def collate(items):
    pixels, targets, indices = zip(*items)
    return torch.stack(pixels), list(targets), list(indices)


def to_input(pixels, device):
    """D-FINE expects RGB between 0 and 1, with no other normalisation."""
    return pixels.to(device, non_blocking=True).float() / 255


@torch.inference_mode()
def predict(model, records, folder, device, batch=32, workers=6) -> list:
    """Return (boxes, scores, truth) per image, in original pixels."""
    loader = torch.utils.data.DataLoader(
        Images(records, folder, training=False),
        batch_size=batch, num_workers=workers, collate_fn=collate, pin_memory=True,
    )
    model.eval()
    results = [None] * len(records)
    for pixels, _, indices in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = model(pixel_values=to_input(pixels, device))
        scores, order = output.logits.float().sigmoid().amax(-1).topk(MAX_DETECTIONS)
        centre, size = output.pred_boxes.float().split(2, -1)
        boxes = torch.cat((centre - size / 2, centre + size / 2), -1).clamp(0, 1)
        boxes = boxes.gather(1, order[..., None].expand(-1, -1, 4)).cpu().numpy()
        for i, b, s in zip(indices, boxes, scores.cpu().numpy()):
            info, truth = records[i]
            w, h = info["width"], info["height"]
            results[i] = (b * np.array([w, h, w, h]), s, truth)
    return results
