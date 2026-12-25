# Decisions

Newest last. Numbers come from the JSON files in `docs/results/`.

## 1. Train on Windows with AMD's ROCm build (2026-12-25)

**Decided.** PyTorch 2.15.0 with ROCm 10.2.0 sees the RX 9070 XT natively, so
Linux, Colab and Kaggle are not needed for now.

| Training workload | Images/s | Peak GPU memory |
|---|---|---|
| ResNet-50, 224 px, batch 64, GPU | 370.3 | 3.3 GB |
| ResNet-50, 224 px, batch 8, CPU | 17.0 | |
| D-FINE-S, 640 px, batch 8, bfloat16 | 38.9 | 3.5 GB |
| D-FINE-S, 640 px, batch 8, float32 | 23.6 | 4.8 GB |
| RT-DETRv2-S, 640 px, batch 8, bfloat16 | 12.0 | 3.6 GB |
| RT-DETRv2-S, 640 px, batch 8, float32 | 22.8 | 4.0 GB |

These are short runs on made-up images with random weights. They leave out image
loading and evaluation, and they vary: earlier runs that included first-time GPU
kernel compilation gave 30.6 for D-FINE-S and 5.9 for RT-DETRv2-S (bfloat16).

## 2. RDD2022 source, licence and counts (2026-12-25)

- **Source:** the authors' [Figshare record](https://doi.org/10.6084/m9.figshare.21431547.v1).
  The direct links in their GitHub README return 403. The script reads only
  India's 527 MB out of the 13.3 GB file.
- **Licence:** CC BY-SA 4.0, as stated in the
  [authors' README](https://github.com/sekilab/RoadDamageDetector#license).
  Figshare's own licence field is blank. Credit the authors, and share any
  published adapted images under the same licence.
- **Official test labels are not public**, so validation is held out from the
  labelled images.

| India | Images | With potholes | Without | Potholes |
|---|---|---|---|---|
| Train | 6,550 | 1,290 | 5,260 | 2,682 |
| Validation | 1,156 | 240 | 916 | 505 |
| Total labelled | 7,706 | 1,530 | 6,176 | 3,187 |

Another 1,959 test images have no public labels.

**Label quality:** in a look at 8 validation images, the boxes lined up with the
images, but some covered wide patches of rough surface and not a distinct hole.
The Kolkata labelling rules are stricter, so expect some mismatch until the model
is fine-tuned on local footage.

## 3. Split RDD2022 by visual similarity (2026-12-25)

**Decided.** The brief says to split by road, but RDD2022 has no road or GPS
fields, and its image numbers are shuffled: neighbouring numbers look no more
alike than random pairs. Images whose small grey thumbnails correlate above 0.96
are therefore grouped, and a group never spans both sides.

**Limit:** the same road can still appear on both sides in less similar frames.
A lower threshold is not usable, because at 0.95 one group swallows 1,088 images.
**Treat RDD2022 validation scores as optimistic. The Kolkata test set, split by
road, is the real measure.**

## 4. Detector: D-FINE-S (approved 2026-12-25)

| | D-FINE-S | RT-DETRv2-S | YOLOX-S | RF-DETR-S |
|---|---|---|---|---|
| Code licence | Apache-2.0 | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Weights licence | Apache-2.0 on model card | Apache-2.0 on model card | Repo licence; no separate statement found | Apache-2.0 |
| Parameters | 10 M | 20 M | 9 M | 32 M |
| Published COCO AP50:95 | 50.6 [a] | 48.1 | 40.5 | 53.0 |
| Training speed here (best precision) | 38.9 images/s | 22.8 images/s | not timed | not timed |

[a] From RF-DETR's comparison table, which does not say which D-FINE-S weights it
used. COCO scores are the projects' own claims, not results from this repo, and
do not predict pothole accuracy.

**Why D-FINE-S:** it has half the parameters of RT-DETRv2-S, trained fastest here,
and runs through the Transformers library, so there is no old training code to
maintain. At 38.9 images/s, one pass over the training split is about 3 minutes
plus image loading.

**Weights:** start from `ustc-community/dfine-small-coco`. A version also trained
on Objects365 exists, but that dataset's terms have not been checked.

**Fallback:** RT-DETRv2-S. It uses the same library, so switching is cheap.

Sources: [D-FINE](https://github.com/Peterande/D-FINE),
[D-FINE-S weights](https://huggingface.co/ustc-community/dfine-small-coco),
[RT-DETRv2](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch),
[RT-DETRv2-S weights](https://huggingface.co/PekingU/rtdetr_v2_r18vd),
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX),
[RF-DETR](https://github.com/roboflow/rf-detr).

## 5. Training settings that differ from the library defaults (2026-12-25)

- **Starting confidence 1%.** The default for one class is 50% on all 300 candidate
  boxes. That gave a loss near 1,000 and an AP50 of 0 in a short trial.
- **`use_kernels=False`.** By default the library looks online for optional GPU code
  whenever the model switches between training and evaluation. That stalled runs and
  would load remote code, so it is off.

## 6. Pilot area: Salt Lake, Sectors I to V (2026-12-25)

**Decided.** `PILOT_BBOX=88.395,22.558,88.441,22.602`, about 4.7 by 4.9 km. It was
drawn around Salt Lake's main roads in OpenStreetMap, because the official
Bidhannagar boundary covers a much larger area. Being a rectangle, it also takes
in small parts of neighbouring areas such as Ultadanga.
