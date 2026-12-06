#!/usr/bin/env bash
# Download the raw ToS;DR policies dataset (21/07/2023 dump) from Zenodo record 15012282 (~290 MB).
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
for f in points.csv cases.csv topics.csv services.csv documents.csv; do
  [ -s "$f" ] || curl -L --fail -o "$f" "https://zenodo.org/records/15012282/files/$f?download=1"
done
ls -lh
