"""Skorlama. Tahmin dosyasi (jsonl): her satirda {"doc_id", "gold", "pred"}.

Ana metrik: macro-F1, 5 sinif (DÜŞME testte yok, haric).
Ikincil metrik: 'authors' = yazarlarin utils.py'si gibi (sklearn average='macro',
  sadece gold veya pred'de gecen siniflar uzerinden).
"""
import glob
import json
import os
import re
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
    """Tek bir tahmin dosyasinin skorunu yazdirir ve dondurur."""
    res = score(*read_preds(path))
    print(f"macro-F1 (5 sinif): {res['macro_f1']:.2f}   authors-style: {res['macro_f1_authors']:.2f}   acc: {res['accuracy']:.2f}")
    for l, d in res["per_class"].items():
        print(f"  {l:9s} P={d['p']:5.1f} R={d['r']:5.1f} F1={d['f1']:5.1f}  n={d['support']}")
    return res


def aggregate(pred_dir, out=None):
    """Klasordeki <model>_<strateji>_s<seed>.jsonl dosyalarini model/strateji basina ozetler."""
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
    if out:
        os.makedirs(os.path.dirname(str(out)), exist_ok=True)
        json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return summary
