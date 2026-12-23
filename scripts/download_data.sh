#!/usr/bin/env bash
# Downloads the TurkVerdict data (about 28 MB, CC BY-NC-SA 4.0) from Zenodo.
# Files go to <repo>/data/TurkVerdict/ (not in git), where lawbert.data looks for them.
# Source: Erkan & Yozgatligil (2026), TurkishLegalBench, DOI 10.5281/zenodo.20680163
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data"
URL="https://zenodo.org/records/20680163/files/TurkVerdict.zip?download=1"

for d in "$DEST/TurkVerdict" "$ROOT/../TurkVerdict/TurkVerdict"; do
  if [ -f "$d/test.jsonl" ]; then
    echo "Data already present: $d"
    exit 0
  fi
done

mkdir -p "$DEST"
echo "Downloading: $URL"
curl -fL --retry 3 -o "$DEST/TurkVerdict.zip" "$URL"
unzip -q -o "$DEST/TurkVerdict.zip" -d "$DEST"
rm -rf "$DEST/TurkVerdict.zip" "$DEST/__MACOSX"
find "$DEST" -name .DS_Store -delete

for f in train.jsonl dev_masked.jsonl test.jsonl; do
  echo "$f: $(wc -l < "$DEST/TurkVerdict/$f" | tr -d ' ') decisions"
done
echo "Expected: train 18090, dev_masked 2262, test 2262"
