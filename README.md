# Khanakhondo

*খানাখন্দ: potholes and pits in a road.*

Film a road from a phone, get its potholes on a map, and choose the smoother
route instead of only the fastest one.

**Status:** Stage 1, the pothole model. A first model is trained on public Indian
road images: precision 0.71, recall 0.34, AP50 0.48 on held-out images from the same
dataset. It has not been tested on Kolkata roads. See [results](docs/results.md).

| Folder | Contents |
|---|---|
| `ml/` | Dataset scripts, GPU check, training and evaluation |
| `docs/` | [Decisions](docs/decisions.md), [filming and labelling guide](docs/filming-and-labelling-guide.md), measured results |
| `apps/`, `services/` | Placeholders for later stages |

Setup and commands are in [ml/README.md](ml/README.md).

## Credits

Road names and the pilot area: © [OpenStreetMap](https://www.openstreetmap.org/copyright)
contributors, ODbL.

Training data: [RDD2022](https://github.com/sekilab/RoadDamageDetector) by Arya
et al., [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
