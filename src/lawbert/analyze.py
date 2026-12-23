"""Data analysis, on the test set:
  1) how many decisions exceed 512 tokens (with a tokenizer)
  2) position of the last [MASK] in the text
  3) how the phrase before the last [MASK] relates to the class (train)

  python -m lawbert.analyze [--model dbmdz/bert-base-turkish-cased] [--no-tokens]
Output: results/data_analysis.json
"""
import argparse
import collections
import json
import os

from .config import MODELS, RESULTS_DIR
from .data import load_split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODELS["berturk"])
    ap.add_argument("--no-tokens", action="store_true", help="run without downloading a tokenizer")
    ap.add_argument("--out", default=str(RESULTS_DIR / "data_analysis.json"))
    a = ap.parse_args(argv)
    train, test = load_split("train"), load_split("test")
    out = {}

    # 2) mask position
    ends = sorted(len(r["text"]) - r["text"].rfind("[MASK]") for r in test)
    out["last_mask_chars_from_end"] = {"median": ends[len(ends) // 2], "max": ends[-1]}
    out["docs_with_mask"] = sum("[MASK]" in r["text"] for r in test)
    out["masks_per_doc_mean"] = sum(r["text"].count("[MASK]") for r in test) / len(test)

    # 3) last 2 words before the mask -> class (train)
    pre = collections.defaultdict(collections.Counter)
    for r in train:
        t = r["text"]; i = t.rfind("[MASK]")
        pre[" ".join(t[:i].split()[-2:])][r["outcome"]] += 1
    # table learned on train, applied to test: 2 words before the mask -> most frequent class (ONAMA if unseen)
    table = {k: c.most_common(1)[0][0] for k, c in pre.items()}
    hits = covered = 0
    for r in test:
        t = r["text"]; k = " ".join(t[:t.rfind("[MASK]")].split()[-2:])
        covered += k in table
        hits += table.get(k, "ONAMA") == r["outcome"]
    out["pre_mask_2words"] = {"distinct_train": len(pre), "test_coverage": covered / len(test), "test_accuracy": hits / len(test)}
    print("Table of the 2 words before the mask (train->test): coverage %.1f%%, accuracy %.1f%%" % (100*covered/len(test), 100*hits/len(test)))

    # 1) token counts
    if not a.no_tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        lens = [len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in test]
        s = sorted(lens)
        q = lambda p: s[int(p * (len(s) - 1))]
        out["tokens"] = {"model": a.model, "median": q(.5), "p90": q(.9), "max": s[-1],
                         "over_510": sum(l > 510 for l in lens) / len(lens),
                         "over_1024": sum(l > 1024 for l in lens) / len(lens),
                         "over_2048": sum(l > 2048 for l in lens) / len(lens)}
        byclass = collections.defaultdict(list)
        for r, l in zip(test, lens):
            byclass[r["outcome"]].append(l > 510)
        out["tokens"]["over_510_by_class"] = {c: sum(v) / len(v) for c, v in byclass.items()}
        print("Tokens:", json.dumps(out["tokens"], ensure_ascii=False, indent=1))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
