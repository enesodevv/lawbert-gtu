"""Scoring. Prediction file (jsonl), one per line: {"doc_id", "gold", "pred"}.

Main metric: macro-F1 over 5 classes (DÜŞME does not occur in test and is left out).
Secondary metric: 'authors' = as in the authors' utils.py (sklearn average='macro',
  only over classes that occur in gold or pred).
"""
import glob
import json
import os
import re
import statistics
from collections import defaultdict

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .config import EVAL_LABELS

RUN_NAME = re.compile(r"(.+)_(head|tail|ht)_s(\d+)\.jsonl$")


def read_preds(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r["gold"] for r in rows], [r["pred"] for r in rows]


def score(gold, pred):
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=EVAL_LABELS, average=None, zero_division=0)
    return {
        "macro_f1": 100 * f1_score(gold, pred, labels=EVAL_LABELS, average="macro", zero_division=0),
        "macro_f1_authors": 100 * f1_score(gold, pred, average="macro", zero_division=0),
        "accuracy": 100 * accuracy_score(gold, pred),
        "per_class": {l: {"p": 100 * p[i], "r": 100 * r[i], "f1": 100 * f[i], "support": int(s[i])}
                      for i, l in enumerate(EVAL_LABELS)},
    }


def print_report(path):
    """Prints and returns the scores of one prediction file."""
    res = score(*read_preds(path))
    print(f"macro-F1 (5 classes): {res['macro_f1']:.2f}   authors-style: {res['macro_f1_authors']:.2f}   acc: {res['accuracy']:.2f}")
    for l, d in res["per_class"].items():
        print(f"  {l:9s} P={d['p']:5.1f} R={d['r']:5.1f} F1={d['f1']:5.1f}  n={d['support']}")
    return res


def print_main_table(summary):
    """Main results table: test macro-F1, mean ± sample standard deviation over seeds."""
    def cell(v):
        if not v:
            return "-"
        xs = list(v["seeds"].values())
        return f"{v['mean']:.2f}" + (f" ± {statistics.stdev(xs):.2f}" if len(xs) > 1 else "")

    print(f"\nMain results (test macro-F1, mean ± SD over seeds)\n{'model':20s} {'head-512':>14s} {'tail-512':>14s}")
    for model in sorted(summary, key=lambda m: (m.startswith("baseline"), m)):
        print(f"{model:20s} {cell(summary[model].get('head')):>14s} {cell(summary[model].get('tail')):>14s}")


def aggregate(pred_dir, out=None):
    """Summarises the <model>_<strategy>_s<seed>.jsonl files of a folder and prints the main results table."""
    runs = defaultdict(list)   # (model, strategy) -> [(seed, macro_f1)]
    for path in sorted(glob.glob(os.path.join(pred_dir, "*.jsonl"))):
        m = RUN_NAME.match(os.path.basename(path))
        if not m:
            continue
        g, p = read_preds(path)
        runs[(m[1], m[2])].append((int(m[3]), score(g, p)["macro_f1"]))
    summary = {}
    print(f"{'model':10s} {'strategy':8s} seeds  mean   min    max")
    for (model, strat), v in sorted(runs.items()):
        xs = [x for _, x in sorted(v)]
        summary.setdefault(model, {})[strat] = {"seeds": dict(sorted(v)), "mean": sum(xs) / len(xs),
                                                "min": min(xs), "max": max(xs)}
        print(f"{model:10s} {strat:8s} {len(xs):<5d} {sum(xs)/len(xs):6.2f} {min(xs):6.2f} {max(xs):6.2f}")
    print_main_table(summary)
    if out:
        os.makedirs(os.path.dirname(str(out)), exist_ok=True)
        json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return summary
