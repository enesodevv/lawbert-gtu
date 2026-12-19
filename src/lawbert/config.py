"""Projenin sabitleri: klasorler, etiketler, modeller ve yazarlarla ayni egitim ayarlari."""
from pathlib import Path

# Deponun kok klasoru (src/lawbert/config.py -> iki ust)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"          # download_data.sh veriyi buraya indirir (git disi)
PREDS_DIR = ROOT / "preds"        # test tahminleri; dev tahminleri preds/dev/
RESULTS_DIR = ROOT / "results"    # skor tablolari, run_log.jsonl, analizler
CKPT_DIR = ROOT / "ckpt"          # model agirliklari (git disi)

# Yazarlarin etiket sirasi (train_classification.py) birebir korunur.
LABELS = ["ONAMA", "BOZMA", "GÖNDERME", "RED", "DÜZELTME", "DÜŞME"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
# Testte destegi olan 5 sinif (DÜŞME'nin hic ornegi yok)
EVAL_LABELS = ["ONAMA", "BOZMA", "GÖNDERME", "RED", "DÜZELTME"]

MODELS = {
    "berturk": "dbmdz/bert-base-turkish-cased",
    "bert128k": "dbmdz/bert-base-turkish-128k-uncased",
    "legal": "KocLab-Bilkent/BERTurk-Legal",
}
STRATEGIES = ["head", "tail", "ht"]
SEEDS = [42, 43, 44]

# Yazarlarla ayni egitim ayarlari
MAX_LENGTH = 512
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 3
EFFECTIVE_BATCH = 16   # batch_size x grad_accum
