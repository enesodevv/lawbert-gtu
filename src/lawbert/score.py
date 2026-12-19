"""Skor komutu.

  python -m lawbert.score preds/berturk_head_s42.jsonl
  python -m lawbert.score --aggregate preds/     # model/strateji basina seed ozeti + results/results.json
"""
import argparse

from .config import RESULTS_DIR
from .metrics import aggregate, print_report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="tahmin dosyasi, ya da --aggregate ile tahmin klasoru")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "results.json"), help="--aggregate ozetinin yazilacagi dosya")
    a = ap.parse_args(argv)
    if a.aggregate:
        aggregate(a.path, a.out)
    else:
        print_report(a.path)


if __name__ == "__main__":
    main()
