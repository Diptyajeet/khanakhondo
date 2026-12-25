# Model

Tested on Windows 11 with an RX 9070 XT and Python 3.14. Run from the repo root,
in PowerShell. Keep the environment on a short path: the ROCm packages are about
4.6 GB and have deeply nested files.

```powershell
py -3.14 -m venv $HOME\.cache\khanakhondo\venv
& $HOME\.cache\khanakhondo\venv\Scripts\Activate.ps1
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision[device-gfx1201]==0.29.2+rocm10.2.0"
python -m pip install -r ml/requirements.txt
```

| Command | What it does |
|---|---|
| `python ml/scripts/gpu_check.py` | Times ResNet-50 training on GPU and CPU |
| `python ml/scripts/gpu_check.py --detector ustc-community/dfine-small-coco` | Times a detector, using random weights |
| `python ml/scripts/rdd2022_download.py --country India` | Downloads 527 MB, resumes if interrupted, checks the checksum |
| `python ml/scripts/rdd2022_convert.py --country India` | Writes pothole-only COCO files and the counts report |
| `python ml/scripts/train.py --name my-run` | Trains D-FINE-S on RDD2022 India, about an hour |
| `python ml/scripts/evaluate.py --name my-run --choose-threshold` | Picks a threshold, then reports precision, recall and AP50 |
| `python ml/scripts/examples.py --name my-run` | Saves sheets of good detections and failures |
| `python -m pytest ml/tests` | Runs the tests |

Data goes to `~/.cache/khanakhondo/data`, or to `KHANAKHONDO_DATA` if that is
set as an environment variable. Trained models go to a `runs`
folder beside it. Reports go to `docs/results/`.

"MIOpen: Warning" lines about missing files appear during training. Training
still ran, with finite, falling losses.
