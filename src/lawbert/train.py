"""Adapted from the authors' train_classification.py (SAME hyperparameters:
lr 2e-5, effective batch 16, 3 epochs, weight decay 0.01, best model by dev macro-F1).
Added: --strategy head|tail|ht, --seed, dev_masked.jsonl, saved predictions, grad-accum.

Examples:
  python -m lawbert.train --model berturk --strategy head --seed 42
  python -m lawbert.train --model berturk --strategy tail --seed 42 --batch-size 4 --grad-accum 4   # 4 GB GPU
  python -m lawbert.train --model berturk --strategy tail --seed 42 --max-train 500 --epochs 1 --out preds_smoke  # smoke test
"""
import argparse
import datetime
import json
import os
import time
from pathlib import Path

from . import config
from .config import ID2LABEL, LABEL2ID, LABELS, MODELS, STRATEGIES
from .data import find_data_dir, load_split
from .metrics import print_report, read_preds, score
from .reading import encode


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="berturk", help=f"{list(MODELS)} or a HF model name")
    ap.add_argument("--strategy", choices=STRATEGIES, default="head")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=config.EFFECTIVE_BATCH)
    ap.add_argument("--grad-accum", type=int, default=1, help="batch-size x grad-accum should be 16")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--max-length", type=int, default=config.MAX_LENGTH)
    ap.add_argument("--data-dir", default=None, help="default: data.find_data_dir()")
    ap.add_argument("--out", default=str(config.PREDS_DIR), help="prediction folder")
    ap.add_argument("--ckpt-dir", default=str(config.CKPT_DIR))
    ap.add_argument("--log-file", default=str(config.RESULTS_DIR / "run_log.jsonl"))
    ap.add_argument("--max-train", type=int, default=0, help="first N examples only, for a smoke test")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    import numpy as np
    import torch
    import transformers
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    data_dir = a.data_dir or find_data_dir()
    hf_name = MODELS.get(a.model, a.model)
    tag = a.model if a.model in MODELS else a.model.replace("/", "-")
    run = f"{tag}_{a.strategy}_s{a.seed}"
    if a.batch_size * a.grad_accum != config.EFFECTIVE_BATCH:
        print(f"WARNING: effective batch = {a.batch_size*a.grad_accum} (authors use {config.EFFECTIVE_BATCH})")
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(hf_name)
    print("tokenizer:", hf_name, "| lower-case sample:", tok.tokenize("Yargıtay İSTANBUL"))

    def build(split):
        rows = load_split(split, data_dir)
        if split == "train" and a.max_train:
            rows = rows[: a.max_train]
        feats = []
        for r in rows:
            ids = encode(tok, r["text"], a.strategy, a.max_length)
            feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": LABEL2ID[r["outcome"]]})
        return rows, feats

    tr_rows, tr = build("train")
    dv_rows, dv = build("dev")
    te_rows, te = build("test")
    if a.max_train:
        dv, te, dv_rows, te_rows = dv[:200], te[:200], dv_rows[:200], te_rows[:200]

    class DS(torch.utils.data.Dataset):
        def __init__(self, f): self.f = f
        def __len__(self): return len(self.f)
        def __getitem__(self, i): return self.f[i]

    def compute_metrics(p):  # same logic as the authors' utils.py (sklearn macro)
        pred = np.argmax(p.predictions, axis=1)
        return {"accuracy": accuracy_score(p.label_ids, pred),
                "f1_macro": f1_score(p.label_ids, pred, average="macro"),
                "f1_weighted": f1_score(p.label_ids, pred, average="weighted")}

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    args = TrainingArguments(
        output_dir=str(Path(a.ckpt_dir) / run), learning_rate=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
        num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="f1_macro",
        fp16=torch.cuda.is_available(), seed=a.seed, data_seed=a.seed, logging_steps=100, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=DS(tr), eval_dataset=DS(dv),
                      processing_class=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    t0 = time.time()
    trainer.train()
    train_min = (time.time() - t0) / 60

    out = Path(a.out)
    (out / "dev").mkdir(parents=True, exist_ok=True)
    test_path = out / f"{run}.jsonl"
    for rows, feats, path in [(te_rows, te, test_path), (dv_rows, dv, out / "dev" / f"{run}.jsonl")]:
        logits = trainer.predict(DS(feats)).predictions
        pred = logits.argmax(1)
        with open(path, "w", encoding="utf-8") as f:
            for r, p, l in zip(rows, pred, logits):
                f.write(json.dumps({"doc_id": r["doc_id"], "gold": r["outcome"], "pred": ID2LABEL[int(p)],
                                    "logits": [round(float(x), 4) for x in l]}, ensure_ascii=False) + "\n")
    print("saved:", test_path)
    print_report(test_path)

    # ---- experiment record: every run is appended to run_log.jsonl ----
    res = score(*read_preds(test_path))
    dev_f1 = [h["eval_f1_macro"] for h in trainer.state.log_history if "eval_f1_macro" in h]
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"), "run": run, "model": hf_name,
        "strategy": a.strategy, "seed": a.seed, "max_length": a.max_length, "epochs": a.epochs,
        "lr": config.LEARNING_RATE, "weight_decay": config.WEIGHT_DECAY, "batch_size": a.batch_size, "grad_accum": a.grad_accum,
        "max_train": a.max_train or None, "n_train": len(tr), "n_test": len(te),
        "dev_macro_f1_per_epoch": [round(x, 4) for x in dev_f1], "train_minutes": round(train_min, 1),
        "test_macro_f1": round(res["macro_f1"], 2), "test_accuracy": round(res["accuracy"], 2),
        "test_per_class_f1": {k: round(v["f1"], 1) for k, v in res["per_class"].items()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    os.makedirs(os.path.dirname(a.log_file), exist_ok=True)
    with open(a.log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
