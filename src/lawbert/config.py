"""Project constants: folders, labels, models, and the authors' training settings."""
from pathlib import Path

# Repository root (two levels above src/lawbert/config.py)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"          # download_data.sh puts the data here (not in git)
PREDS_DIR = ROOT / "preds"        # test predictions; dev predictions in preds/dev/
RESULTS_DIR = ROOT / "results"    # score tables, run_log.jsonl, analyses
CKPT_DIR = ROOT / "ckpt"          # model weights (not in git)

# Same label order as the authors (train_classification.py).
LABELS = ["ONAMA", "BOZMA", "GÖNDERME", "RED", "DÜZELTME", "DÜŞME"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
# The 5 classes that occur (DÜŞME has no examples)
EVAL_LABELS = ["ONAMA", "BOZMA", "GÖNDERME", "RED", "DÜZELTME"]

MODELS = {
    "berturk": "dbmdz/bert-base-turkish-cased",
    "bert128k": "dbmdz/bert-base-turkish-128k-uncased",
    "legal": "KocLab-Bilkent/BERTurk-Legal",
}
STRATEGIES = ["head", "tail", "ht"]
SEEDS = [42, 43, 44]

# Training settings, same as the authors
MAX_LENGTH = 512
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 3
EFFECTIVE_BATCH = 16   # batch_size x grad_accum
