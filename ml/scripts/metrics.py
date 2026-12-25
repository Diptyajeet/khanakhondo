"""Detection metrics for one class at IoU 0.5."""
import numpy as np

IOU = 0.5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a with every box in b. Boxes are x1, y1, x2, y2."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return overlap / np.maximum(area_a[:, None] + area_b[None] - overlap, 1e-9)


def match(boxes, scores, truth) -> tuple:
    """Match detections to labels, best score first; each label is used once.

    Returns, per detection, whether it is correct, and per label, whether it
    was found.
    """
    correct = np.zeros(len(boxes), dtype=bool)
    found = np.zeros(len(truth), dtype=bool)
    if len(boxes) and len(truth):
        ious = iou_matrix(np.asarray(boxes, float), np.asarray(truth, float))
        for i in np.argsort(-np.asarray(scores), kind="stable"):
            free = np.where(found, -1.0, ious[i])
            best = int(free.argmax())
            if free[best] >= IOU:
                correct[i] = found[best] = True
    return correct, found


def curve(results) -> tuple:
    """Scores (high to low), precision and recall over all images.

    results: list of (boxes, scores, truth) per image.
    """
    correct = np.concatenate([match(*r)[0] for r in results])
    scores = np.concatenate([np.asarray(r[1], float) for r in results])
    labels = sum(len(r[2]) for r in results)
    order = np.argsort(-scores, kind="stable")
    hits = correct[order].cumsum()
    return scores[order], hits / np.arange(1, len(hits) + 1), hits / max(labels, 1)


def ap50(results) -> float:
    """Average precision, using COCO's 101 recall points."""
    _, precision, recall = curve(results)
    if not len(precision):
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(envelope, 0.0)[index].mean())


def at_threshold(results, threshold: float) -> dict:
    kept = [
        (np.asarray(b, float).reshape(-1, 4)[np.asarray(s) >= threshold], np.asarray(s)[np.asarray(s) >= threshold], t)
        for b, s, t in results
    ]
    hits = sum(int(match(*r)[0].sum()) for r in kept)
    detections = sum(len(r[1]) for r in kept)
    labels = sum(len(r[2]) for r in kept)
    empty = [r for r in kept if not len(r[2])]
    return {
        "threshold": round(threshold, 4),
        "precision": round(hits / detections, 4) if detections else None,
        "recall": round(hits / labels, 4) if labels else None,
        "correct_detections": hits,
        "false_detections": detections - hits,
        "missed_potholes": labels - hits,
        "pothole_free_images": len(empty),
        "pothole_free_images_with_false_detections": sum(len(r[1]) > 0 for r in empty),
    }


def choose_threshold(results, min_precision: float) -> float:
    """The threshold with most recall among those reaching min_precision.

    Falls back to the best F1 score when none reaches it.
    """
    scores, precision, recall = curve(results)
    last_of_score = np.append(scores[1:] != scores[:-1], True)
    allowed = last_of_score & (precision >= min_precision)
    value = recall if allowed.any() else 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    eligible = allowed if allowed.any() else last_of_score
    return float(scores[np.where(eligible, value, -1).argmax()])


def error_breakdown(results, threshold: float) -> dict:
    """Why detections were wrong, and how recall varies with pothole width."""
    causes = {"overlaps_a_pothole_loosely": 0, "duplicate": 0, "no_pothole_there": 0}
    widths = {"under_50px": [0, 0], "50_to_100px": [0, 0], "over_100px": [0, 0]}
    for boxes, scores, truth in results:
        keep = np.asarray(scores) >= threshold
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4)[keep], np.asarray(scores)[keep]
        truth = np.asarray(truth, float).reshape(-1, 4)
        correct, found = match(boxes, scores, truth)
        best = iou_matrix(boxes, truth).max(axis=1) if len(truth) else np.zeros(len(boxes))
        for overlap in best[~correct]:
            if overlap >= IOU:
                causes["duplicate"] += 1
            elif overlap >= 0.1:
                causes["overlaps_a_pothole_loosely"] += 1
            else:
                causes["no_pothole_there"] += 1
        for width, hit in zip(truth[:, 2] - truth[:, 0], found):
            group = "under_50px" if width < 50 else "50_to_100px" if width <= 100 else "over_100px"
            widths[group][0] += int(hit)
            widths[group][1] += 1
    return {
        "false_detections": causes,
        "recall_by_width": {
            k: {"found": hit, "labelled": n, "recall": round(hit / n, 4) if n else None}
            for k, (hit, n) in widths.items()
        },
    }
