#!/usr/bin/env bash
# Build the website into _site/. The numbers and pictures come from docs/results.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir _site
cp site/index.html site/icon.svg _site/
cp docs/results/rdd-india-rdd2022-india-val.json _site/results.json
cp docs/results/rdd-india-good.jpg _site/good.jpg
cp docs/results/rdd-india-failures.jpg _site/failures.jpg
