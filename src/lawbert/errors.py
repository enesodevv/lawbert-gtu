"""Error analysis: confusion matrices, dev macro-F1 summary and a sample of errors.

  python -m lawbert.errors                    # default: berturk, seed 42, 30 errors
  python -m lawbert.errors --seed 43 --n 50

Outputs (results/):
  confusion_<model>_s<seed>.md      5x5 matrices for head and tail (row = true, column = predicted)
  dev_scores.md                     dev macro-F1 of every run (from preds/dev/)
  errors_<model>_tail_s<seed>.csv   N random tail errors + the last 45 words before the mask
                                    (the 'category' column is filled in by hand)
"""
import argparse
import csv
import glob
import json
import math
import os
import random

from sklearn.metrics import confusion_matrix

from .config import EVAL_LABELS, LABELS, PREDS_DIR, RESULTS_DIR
from .data import load_split
from .metrics import RUN_NAME, read_preds, score


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def confusion_report(model, seed, preds_dir):
    lines = [f"# Confusion matrices: {model}, seed {seed} (test, n=2262)\n",
             "Rows are the true class, columns the predicted class.\n"]
    for strat in ("head", "tail"):
        gold, pred = read_preds(os.path.join(preds_dir, f"{model}_{strat}_s{seed}.jsonl"))
        cm = confusion_matrix(gold, pred, labels=EVAL_LABELS)
        s = score(gold, pred)
        lines += [f"\n## {strat}-512 (macro-F1 {s['macro_f1']:.2f}, accuracy {s['accuracy']:.2f})\n",
                  "| true \\ predicted | " + " | ".join(EVAL_LABELS) + " | total |",
                  "|---|" + "---:|" * (len(EVAL_LABELS) + 1)]
        for lab, row in zip(EVAL_LABELS, cm):
            lines.append(f"| {lab} | " + " | ".join(str(x) for x in row) + f" | {row.sum()} |")
    return "\n".join(lines) + "\n"


def dev_report(preds_dir):
    dev = {}
    for path in sorted(glob.glob(os.path.join(preds_dir, "dev", "*.jsonl"))):
        m = RUN_NAME.match(os.path.basename(path))
        if m:
            dev.setdefault((m[1], m[2]), {})[int(m[3])] = score(*read_preds(path))["macro_f1"]
    out = ["# Dev macro-F1 (5 classes)\n", "| model | strategy | seed 42 | seed 43 | seed 44 | mean | range |",
           "|---|---|---:|---:|---:|---:|---|"]
    for (model, strat), d in sorted(dev.items()):
        xs = list(d.values())
        cells = " | ".join(f"{d[s]:.2f}" if s in d else "–" for s in (42, 43, 44))
        out.append(f"| {model} | {strat} | {cells} | {sum(xs)/len(xs):.2f} | {min(xs):.2f}–{max(xs):.2f} |")
    return "\n".join(out) + "\n"


def error_sample(model, seed, n, preds_dir, path):
    test = {r["doc_id"]: r for r in load_split("test")}
    tail = rows(os.path.join(preds_dir, f"{model}_tail_s{seed}.jsonl"))
    head = {r["doc_id"]: r["pred"] for r in rows(os.path.join(preds_dir, f"{model}_head_s{seed}.jsonl"))}
    errors = [r for r in tail if r["gold"] != r["pred"]]
    random.seed(seed)
    sample = random.sample(errors, min(n, len(errors)))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "doc_id", "gold", "pred", "p_pred", "p_gold", "head_pred",
                    "words", "mask_count", "last_45_words_before_mask", "category"])
        for i, r in enumerate(sample, 1):
            t = test[r["doc_id"]]["text"]
            z = r["logits"]; mx = max(z); e = [math.exp(x - mx) for x in z]; tot = sum(e)
            p = {LABELS[k]: e[k] / tot for k in range(len(LABELS))}
            before = t[: t.rstrip().rfind("[MASK]")].split()[-45:]
            w.writerow([i, r["doc_id"], r["gold"], r["pred"], round(p[r["pred"]], 2), round(p[r["gold"]], 2),
                        head[r["doc_id"]], len(t.split()), t.count("[MASK]"), " ".join(before), ""])
    return len(errors), len(sample)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="berturk")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=30, help="number of errors to sample")
    ap.add_argument("--preds", default=str(PREDS_DIR))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    cm = confusion_report(a.model, a.seed, a.preds)
    open(os.path.join(a.out, f"confusion_{a.model}_s{a.seed}.md"), "w", encoding="utf-8").write(cm)
    print(cm)
    dev = dev_report(a.preds)
    open(os.path.join(a.out, "dev_scores.md"), "w", encoding="utf-8").write(dev)
    print(dev)
    path = os.path.join(a.out, f"errors_{a.model}_tail_s{a.seed}.csv")
    n_err, n = error_sample(a.model, a.seed, a.n, a.preds, path)
    print(f"tail errors: {n_err}; {n} sampled -> {path}")


if __name__ == "__main__":
    main()
