"""Data loading. Each row: {"doc_id", "text", "outcome"}."""
import json
import os
from pathlib import Path

from .config import DATA_DIR, ROOT

SPLIT_FILES = {"train": "train.jsonl", "dev": "dev_masked.jsonl", "test": "test.jsonl"}


def find_data_dir():
    """Returns the folder that contains train.jsonl. Looks, in order, in:
    1) the LAWBERT_DATA environment variable
    2) <repo>/data/TurkVerdict            (where download_data.sh puts it)
    3) <repo>/../TurkVerdict/TurkVerdict  (Drive/Colab layout: NLP/lawbert + NLP/TurkVerdict)
    4) <repo>/../TurkVerdict
    """
    candidates = [Path(os.environ["LAWBERT_DATA"])] if os.environ.get("LAWBERT_DATA") else []
    candidates += [DATA_DIR / "TurkVerdict", ROOT.parent / "TurkVerdict" / "TurkVerdict", ROOT.parent / "TurkVerdict"]
    for p in candidates:
        if (p / "train.jsonl").exists():
            return p
    raise FileNotFoundError(
        "train.jsonl not found. Download it with 'bash scripts/download_data.sh' or point to the folder with LAWBERT_DATA. "
        f"Looked in: {[str(p) for p in candidates]}")


def load_split(split, data_dir=None):
    """split: train | dev | test. dev -> dev_masked.jsonl"""
    path = Path(data_dir or find_data_dir()) / SPLIT_FILES[split]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
