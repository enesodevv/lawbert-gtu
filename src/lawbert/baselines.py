"""Baselines (no training of encoders, no GPU). Output: preds/baseline-*_s0.jsonl + scores.
  majority : the most frequent class for every decision (ONAMA in train)
  tfidf    : TF-IDF + logistic regression on the first or last K words of the text
             (a cheap, tokenizer-free test of "start or end?")

  python -m lawbert.baselines
"""
import argparse
import json
import os
from collections import Counter

from .config import PREDS_DIR
from .data import load_split
from .metrics import score


def dump(out_dir, name, rows, preds):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}_s0.jsonl"), "w", encoding="utf-8") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"doc_id": r["doc_id"], "gold": r["outcome"], "pred": p}, ensure_ascii=False) + "\n")


def window(text, k, side):
    w = text.split()
    return " ".join(w[:k] if side == "head" else w[-k:])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=300, help="word window (stands in for ~512 tokens)")
    ap.add_argument("--out", default=str(PREDS_DIR), help="folder the predictions are written to")
    a = ap.parse_args(argv)
    train, test = load_split("train"), load_split("test")
    gold = [r["outcome"] for r in test]

    maj = Counter(r["outcome"] for r in train).most_common(1)[0][0]
    dump(a.out, "baseline-majority_head", test, [maj] * len(test))
    print(f"majority ({maj}): macro-F1 = {score(gold, [maj]*len(gold))['macro_f1']:.2f}")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    for side in ("head", "tail"):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True)
        X = vec.fit_transform([window(r["text"], a.k, side) for r in train])
        clf = LogisticRegression(max_iter=300, C=10, class_weight="balanced").fit(X, [r["outcome"] for r in train])
        pred = list(clf.predict(vec.transform([window(r["text"], a.k, side) for r in test])))
        dump(a.out, f"baseline-tfidf{a.k}_{side}", test, pred)
        s = score(gold, pred)
        print(f"tfidf-LR {side}-{a.k} words: macro-F1 = {s['macro_f1']:.2f}  acc = {s['accuracy']:.1f}")


if __name__ == "__main__":
    main()
