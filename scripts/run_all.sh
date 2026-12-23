#!/usr/bin/env bash
# Retrains everything from scratch (3 models x 2 reading windows x 3 seeds = 18 runs + baselines)
# and prints the main results table. Needs a GPU: about 8 GPU hours on a Colab T4.
#
#   bash scripts/run_all.sh [output folder]      default: preds_rerun/ (the saved preds/ are not touched)
#
# Finished runs are skipped, so the command can be restarted after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-preds_rerun}"

bash scripts/download_data.sh
python -m lawbert.baselines --out "$OUT"
for model in berturk bert128k legal; do
  for seed in 42 43 44; do
    for strategy in head tail; do
      # the dev file is written last, so it marks a finished run
      if [ -f "$OUT/dev/${model}_${strategy}_s${seed}.jsonl" ]; then
        echo "skipped (already done): $model $strategy $seed"
        continue
      fi
      python -m lawbert.train --model "$model" --strategy "$strategy" --seed "$seed" \
        --out "$OUT" --log-file "$OUT/run_log.jsonl"
    done
  done
done
python -m lawbert.score --aggregate "$OUT" --out "$OUT/results.json"
