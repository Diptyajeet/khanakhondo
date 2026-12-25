import random

import numpy as np
import pytest
from detector import augment, crop_boxes
from metrics import ap50, at_threshold, choose_threshold, error_breakdown, match
from PIL import Image

A, B, FAR = [0, 0, 10, 10], [20, 20, 30, 30], [80, 80, 90, 90]


def test_each_label_is_matched_once_by_the_best_score():
    correct, found = match([A, A], [0.5, 0.9], [A])
    assert correct.tolist() == [False, True]
    assert found.tolist() == [True]


def test_counts_at_threshold():
    results = [([A, FAR], [0.9, 0.8], [A, B]), ([FAR], [0.3], [])]
    low, high = at_threshold(results, 0.2), at_threshold(results, 0.85)
    assert (low["correct_detections"], low["false_detections"], low["missed_potholes"]) == (1, 2, 1)
    assert low["pothole_free_images_with_false_detections"] == 1
    assert (high["precision"], high["recall"]) == (1.0, 0.5)


def test_threshold_gets_most_recall_at_the_required_precision():
    results = [([A, B, FAR], [0.9, 0.6, 0.4], [A, B])]
    assert choose_threshold(results, 0.7) == 0.6


def test_error_breakdown_names_each_cause():
    loose = [20, 20, 30, 24]
    report = error_breakdown([([A, A, loose, FAR], [0.9, 0.8, 0.7, 0.6], [A, B])], 0.5)
    assert report["false_detections"] == {
        "overlaps_a_pothole_loosely": 1, "duplicate": 1, "no_pothole_there": 1,
    }
    assert report["recall_by_width"]["under_50px"] == {"found": 1, "labelled": 2, "recall": 0.5}


def test_ap50_matches_pycocotools():
    coco_module = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)
    results, images, annotations, detections = [], [], [], []
    for image_id in range(1, 41):
        corner = rng.uniform(0, 500, (rng.integers(0, 5), 2))
        truth = np.hstack((corner, corner + rng.uniform(20, 100, corner.shape)))
        extra = rng.uniform(0, 500, (3, 2))
        boxes = np.vstack((truth + rng.normal(0, 8, truth.shape), np.hstack((extra, extra + 50))))
        scores = rng.random(len(boxes))
        results.append((boxes, scores, truth))
        images.append({"id": image_id})
        xywh = lambda b: [float(v) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1])]
        for b in truth:
            box = xywh(b)
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
        detections += [{"image_id": image_id, "category_id": 1, "bbox": xywh(b), "score": float(s)}
                       for b, s in zip(boxes, scores)]
    coco = coco_module.COCO()
    coco.dataset = {"images": images, "annotations": annotations, "categories": [{"id": 1}]}
    coco.createIndex()
    evaluation = COCOeval(coco, coco.loadRes(detections), "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    assert ap50(results) == pytest.approx(evaluation.stats[1], abs=1e-6)


def test_crop_drops_boxes_that_are_mostly_outside():
    boxes = np.array([[10, 10, 30, 30], [95, 95, 135, 135]], dtype=np.float32)
    assert crop_boxes(boxes, 5, 5, 100).tolist() == [[5, 5, 25, 25]]


def test_augmented_boxes_still_surround_the_object():
    image = Image.new("RGB", (200, 200))
    image.paste((255, 255, 255), (60, 120, 100, 150))
    truth = np.array([[60, 120, 100, 150]], dtype=np.float32)
    for seed in range(50):
        out, boxes = augment(image, truth, random.Random(seed))
        for box in boxes:
            bright = np.argwhere(np.array(out.convert("L")) > 100)
            (y1, x1), (y2, x2) = bright.min(0), bright.max(0) + 1
            assert np.abs(box - [x1, y1, x2, y2]).max() <= 1
