# Khanakhondo

**খানাখন্দ** (*khanakhondo*): potholes and pits in a road.

Film a road from a phone, put its potholes on a map, and choose the smoother route
instead of only the fastest one. The pilot area is Salt Lake, Kolkata.

[![Website build](https://github.com/Diptyajeet/khanakhondo/actions/workflows/site.yml/badge.svg)](https://github.com/Diptyajeet/khanakhondo/actions/workflows/site.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

**Website: [diptyajeet.github.io/khanakhondo](https://diptyajeet.github.io/khanakhondo/)**

The website presents the project and lets you explore the detector's measured
results. It is not the pothole map or route planner, which come in later stages.

> **Status: early development.** The first pothole detector is trained and measured
> on public data. It is not accurate enough yet, and the map, app and routing are
> not built.

![Example detections on RDD2022 validation images](docs/results/rdd-india-good.jpg)

*Correct detections on RDD2022 India validation images. Red is the model, green is
the human label. [Failures are shown too](docs/results.md#10-failures).*

## Why

Most reporting apps depend on people filing complaints. Khanakhondo aims to find
damage in ordinary video and use it to choose a route.

## Progress

| Stage | Goal | Status |
|---|---|---|
| 1. Model | Detect potholes well enough to trust on a map | **In progress:** needs Kolkata footage |
| 2. Video to map | Turn a video and GPS track into mapped potholes | Not started |
| 3. App | Uploads, processing and a public map | Not started |
| 4. Routing | Compare the fastest and smoothest routes | Not started |
| 5. Water | Avoid roads reported as flooded | Not started |

Stage 1 is a gate: the app is not built until the model has been reviewed.

## Results so far

D-FINE-S, fine-tuned on 6,550 Indian road images and measured on 1,156 held-out
images containing 505 labelled potholes:

| | RDD2022 India validation | Target on Kolkata roads |
|---|---|---|
| Precision | 0.708 | 0.70 or higher |
| Recall | 0.337 | 0.50 or higher |
| AP50 | 0.476 | none set |

**Known limits**

- It misses about two in three labelled potholes at the chosen threshold.
- It has not been tested on Kolkata roads.
- The scores are optimistic. The threshold and the best epoch were chosen on the
  same images, and some roads may appear in both training and validation.
- Some RDD2022 labels are loose or inconsistent.

The [results page](docs/results.md) has the full numbers, error breakdown and examples.

## Planned architecture

None of this app exists yet. Today the repo holds the training and evaluation code in
`ml/` and the project website in `site/`.

```mermaid
flowchart TD
    phone["Phone browser<br/>Next.js"] -->|signed upload| s3[("AWS S3")]
    phone --> api["API<br/>NestJS"]
    api --> sqs["AWS SQS"]
    sqs --> worker["Video worker<br/>Python, PyTorch"]
    s3 --> worker
    worker -->|results| api
    api --> db[("MySQL")]
    db --> routing["Routing<br/>Java, GraphHopper"]
    db --> map["Public map<br/>Next.js"]
    routing --> map
```

## Getting started

Tested on Windows 11 with an AMD RX 9070 XT and Python 3.14. The PyTorch packages
below are specific to that GPU family, and training needs a supported GPU.

```powershell
py -3.14 -m venv $HOME\.cache\khanakhondo\venv
& $HOME\.cache\khanakhondo\venv\Scripts\Activate.ps1
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision[device-gfx1201]==0.29.2+rocm10.2.0"
python -m pip install -r ml/requirements.txt
```

Then, from the repo root:

```powershell
python -m pytest ml/tests
python ml/scripts/rdd2022_download.py --country India
python ml/scripts/rdd2022_convert.py --country India
python ml/scripts/train.py --name my-run
python ml/scripts/evaluate.py --name my-run --choose-threshold
```

The download is 527 MB and training took about an hour. See
[ml/README.md](ml/README.md) for every command.

## Website

The site is one static page with no framework. `site/build.sh` combines it with the
measured numbers and example images from `docs/results/`, so the slider always shows
the committed results. To preview it, run this in Git Bash, macOS or Linux:

```bash
bash site/build.sh
python -m http.server 8000 --directory _site
```

Then open <http://localhost:8000>. A push to `main` that changes the site or the results
[publishes it](.github/workflows/site.yml) to GitHub Pages.

## Repository

| Path | Contents |
|---|---|
| [`ml/`](ml/README.md) | Dataset, training and evaluation scripts, with tests |
| [`docs/results.md`](docs/results.md) | Measured results, good examples and failures |
| [`docs/decisions.md`](docs/decisions.md) | What was chosen, and why |
| [`docs/filming-and-labelling-guide.md`](docs/filming-and-labelling-guide.md) | How the Kolkata test set will be made |
| `site/` | The project website |
| `apps/`, `services/` | Placeholders for later stages |

Datasets, raw video and model weights are never committed.

## Privacy and safety

These rules apply to filming now and to the app as it is built:

- Film only as a passenger.
- Remove audio, and blur faces and number plates before sharing any image.
- Never describe a route as "safe", only as having fewer known potholes.

## Credits

- **[RDD2022](https://github.com/sekilab/RoadDamageDetector)** by Arya et al.,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example images
  in `docs/results/` are cropped from it with boxes added, under the same licence.
- **[D-FINE](https://github.com/Peterande/D-FINE)** by Peng et al., Apache-2.0.
- **[OpenStreetMap](https://www.openstreetmap.org/copyright)** contributors, ODbL, for
  road names and the pilot area.

## Licence

The code is under the [MIT licence](LICENSE). The example images in `docs/results/`
are not: they stay under CC BY-SA 4.0, as credited above.
