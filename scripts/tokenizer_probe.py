"""Which preprocessing did an uncased model see in pretraining? Compares MLM accuracy under two tokenizations.
python scripts/tokenizer_probe.py data/TurkVerdict/test.jsonl [model ...]   (CPU, ~5 min)
"""
import json, random, sys
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


def turkish_lower(t):
    return t.replace("I", "ı").replace("İ", "i").lower()


data, models = sys.argv[1], sys.argv[2:] or ["KocLab-Bilkent/BERTurk-Legal", "dbmdz/bert-base-turkish-128k-uncased"]
rows = [json.loads(l) for l in open(data, encoding="utf-8")]
random.Random(0).shuffle(rows)
texts = [" ".join(r["text"].replace("[MASK]", " ").split()[:200]) for r in rows[:60]]

for name in models:
    mlm = AutoModelForMaskedLM.from_pretrained(name).eval()
    for label, kw, norm in [("hf-default", {}, lambda t: t), ("tr", {"strip_accents": False}, turkish_lower)]:
        tok = AutoTokenizer.from_pretrained(name, **kw)
        rng = random.Random(1)
        hit = tot = unk = ntok = 0
        for t in texts:
            enc = tok(norm(t), truncation=True, max_length=256, return_tensors="pt")
            ids = enc["input_ids"][0]
            unk += int((ids == tok.unk_token_id).sum()); ntok += len(ids)
            pos = [i for i in range(1, len(ids) - 1) if rng.random() < 0.15]
            if not pos:
                continue
            gold = ids[pos].clone()
            inp = ids.clone(); inp[pos] = tok.mask_token_id
            with torch.no_grad():
                logits = mlm(input_ids=inp[None], attention_mask=enc["attention_mask"]).logits[0]
            hit += int((logits[pos].argmax(-1) == gold).sum()); tot += len(pos)
        print(f"{name:45s} {label:14s} MLM top-1 {100*hit/tot:5.1f}%  (n={tot}, tokens/text {ntok/len(texts):.0f}, UNK {unk})", flush=True)
