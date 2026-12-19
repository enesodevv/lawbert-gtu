#!/usr/bin/env bash
# TurkVerdict verisini (yaklasik 28 MB, CC BY-NC-SA 4.0) Zenodo'dan indirir.
# Dosyalar <depo>/data/TurkVerdict/ altina yazilir (git disi); lawbert.data veriyi orada arar.
# Kaynak: Erkan & Yozgatligil (2026), TurkishLegalBench, DOI 10.5281/zenodo.20680163
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data"
URL="https://zenodo.org/records/20680163/files/TurkVerdict.zip?download=1"

for d in "$DEST/TurkVerdict" "$ROOT/../TurkVerdict/TurkVerdict"; do
  if [ -f "$d/test.jsonl" ]; then
    echo "Veri zaten var: $d"
    exit 0
  fi
done

mkdir -p "$DEST"
echo "Indiriliyor: $URL"
curl -fL --retry 3 -o "$DEST/TurkVerdict.zip" "$URL"
unzip -q -o "$DEST/TurkVerdict.zip" -d "$DEST"
rm -rf "$DEST/TurkVerdict.zip" "$DEST/__MACOSX"
find "$DEST" -name .DS_Store -delete

for f in train.jsonl dev_masked.jsonl test.jsonl; do
  echo "$f: $(wc -l < "$DEST/TurkVerdict/$f" | tr -d ' ') karar"
done
echo "Beklenen: train 18090, dev_masked 2262, test 2262"
