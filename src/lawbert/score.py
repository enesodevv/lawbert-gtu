"""Scoring command.

  python -m lawbert.score preds/berturk_head_s42.jsonl
  python -m lawbert.score --aggregate preds/     # seed summary per model/strategy + results/results.json
"""
import argparse

from .config import RESULTS_DIR
from .metrics import aggregate, print_report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="prediction file, or the prediction folder with --aggregate")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "results.json"), help="file the --aggregate summary is written to")
    a = ap.parse_args(argv)
    if a.aggregate:
        aggregate(a.path, a.out)
    else:
        print_report(a.path)


if __name__ == "__main__":
    main()
