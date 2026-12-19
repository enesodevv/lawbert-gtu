"""Veri yukleme. Her satir: {"doc_id", "text", "outcome"}."""
import json
import os
from pathlib import Path

from .config import DATA_DIR, ROOT

SPLIT_FILES = {"train": "train.jsonl", "dev": "dev_masked.jsonl", "test": "test.jsonl"}


def find_data_dir():
    """train.jsonl'in bulundugu klasoru dondurur. Sirasiyla bakar:
    1) LAWBERT_DATA ortam degiskeni
    2) <depo>/data/TurkVerdict            (download_data.sh'in indirdigi yer)
    3) <depo>/../TurkVerdict/TurkVerdict  (Drive/Colab duzeni: NLP/lawbert + NLP/TurkVerdict)
    4) <depo>/../TurkVerdict
    """
    candidates = [Path(os.environ["LAWBERT_DATA"])] if os.environ.get("LAWBERT_DATA") else []
    candidates += [DATA_DIR / "TurkVerdict", ROOT.parent / "TurkVerdict" / "TurkVerdict", ROOT.parent / "TurkVerdict"]
    for p in candidates:
        if (p / "train.jsonl").exists():
            return p
    raise FileNotFoundError(
        "train.jsonl bulunamadi. 'bash scripts/download_data.sh' ile indir ya da LAWBERT_DATA ile klasoru goster. "
        f"Bakilan yerler: {[str(p) for p in candidates]}")


def load_split(split, data_dir=None):
    """split: train | dev | test. dev -> dev_masked.jsonl"""
    path = Path(data_dir or find_data_dir()) / SPLIT_FILES[split]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
