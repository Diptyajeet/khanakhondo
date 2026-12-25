# Results

**Stage 1 is not passed.** The targets are for Kolkata footage, which has not been
filmed yet. These are RDD2022 India validation results only.

## Run `rdd-india` (2026-12-25)

D-FINE-S, starting from COCO weights, trained for 16 epochs in 59 minutes on an
RX 9070 XT. The weights from epoch 12 were kept. AP50 levelled off from there, so
longer training with these settings is unlikely to help.

| RDD2022 India validation | Result | Kolkata target |
|---|---|---|
| AP50 | 0.476 | none set |
| Precision | 0.708 | 0.70 or higher |
| Recall | **0.337** | 0.50 or higher |

1,156 images and 505 labelled potholes, at confidence threshold 0.548. A detection
counts as correct when it overlaps a label with IoU 0.5 or more.

**These scores are optimistic.** The kept epoch and the threshold were both chosen
on these same images, and some roads may appear in training too
([decision 3](decisions.md)).

### Precision against recall

| Threshold | Precision | Recall | Pothole-free images with a false detection (of 916) |
|---|---|---|---|
| 0.3 | 0.269 | 0.638 | 115 |
| 0.4 | 0.440 | 0.517 | 57 |
| 0.5 | 0.632 | 0.394 | 26 |
| **0.548 (chosen)** | **0.708** | **0.337** | **17** |
| 0.6 | 0.774 | 0.271 | 10 |
| 0.7 | 0.920 | 0.158 | 2 |

No threshold reaches both targets on this data.

### What goes wrong

Of the 70 false detections, 32 have no labelled pothole there, 33 overlap a
labelled pothole too loosely to count, and 5 are duplicates.

| Pothole width in the 720 px image | Found | Labelled | Recall |
|---|---|---|---|
| Under 50 px | 26 | 116 | 0.224 |
| 50 to 100 px | 62 | 170 | 0.365 |
| Over 100 px | 82 | 219 | 0.374 |

Recall is low even for large potholes, so size alone does not explain the misses.

## Examples

Red is the model, green is the human label.

### 10 good detections, drawn at random

![Ten correct detections](results/rdd-india-good.jpg)

### 10 failures

1 to 5 are the most confident false detections, one per image. 6 to 10 are missed
potholes drawn at random.

![Ten failures](results/rdd-india-failures.jpg)

| # | What happened | Likely reason |
|---|---|---|
| 1 | One box around three labelled potholes | Unclear where one damaged patch ends |
| 2 | Box covers part of a much wider label | The label is loose, in poor light |
| 3 | Boxes on separate broken patches inside one huge label | The labelling style is inconsistent |
| 4 | Box on a broken edge with no label | Looks like real damage, possibly a missed label |
| 5 | One box around two labelled holes, one of which was also found | Neighbouring holes merged |
| 6 | Missed a dark, patchy area | Low contrast; may be a repair |
| 7 | Missed a large worn area | Dark, with no clear edge |
| 8 | Missed a small, faint mark | Barely visible |
| 9 | Missed three small marks | Tiny and dark |
| 10 | Missed three dusty hollows | Same colour as the road around them |

The reasons are judgements from looking at the pictures, not measurements.

## What this means

- Several "failures" come from RDD2022's labels: loose boxes, merged areas and
  probable missed labels. That limits any score measured on this dataset.
- The next step is Kolkata footage labelled with one consistent rule, as in the
  [guide](filming-and-labelling-guide.md): test roads to measure, tune roads to
  fine-tune. Changing the model comes after that.
- The one-hole, one-box rule matters for the map too, since potholes per 100 m
  depends on counting them consistently.

Images: [RDD2022](https://github.com/sekilab/RoadDamageDetector), Arya et al.,
cropped with boxes added. The two example sheets are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Reproduce

```powershell
python ml/scripts/train.py --name rdd-india
python ml/scripts/evaluate.py --name rdd-india --choose-threshold
python ml/scripts/examples.py --name rdd-india
```

GPU training is not perfectly repeatable, so expect small differences. All numbers
are in `docs/results/rdd-india-rdd2022-india-val.json` and `rdd-india-training.json`.
