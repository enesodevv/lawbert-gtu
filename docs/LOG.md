# LawBERT experiment log

Every `train.py` run automatically appends one line to `results/run_log.jsonl`
(parameters, dev scores, test macro-F1, per-class F1, time, GPU, library versions).
This file is for what is written by hand: decisions and observations.

## 2026-11-10 — Start
**Data (TurkVerdict)**: train 18,090 / dev 2,262 (`dev_masked.jsonl`) / test 2,262. DÜŞME has no examples → macro-F1 over 5 classes.
**Finding**: The outcome phrases are `[MASK]` everywhere; the last word of every decision is `[MASK]`. The phrase before the mask largely gives the class away
(lookup table on the 2 words before the last [MASK]: test accuracy 76.1%, coverage 92.1%).
**Fixed settings (same as the authors)**: lr 2e-5, effective batch 16, 3 epochs, weight decay 0.01, best model by dev macro-F1, max 512 tokens.
**Seeds**: 42, 43, 44.
**Metric**: macro-F1, 5 classes (`score.py`). Secondary: authors' style (only the classes that occur).

### Baselines (test, macro-F1) — `baselines.py`
| Method | macro-F1 |
|---|---|
| Majority (ONAMA) | 10.11 |
| TF-IDF + LR, first 300 words | 75.14 |
| TF-IDF + LR, last 300 words | 82.92 |
(300 words stand in for 512 tokens; the real token ratio is to be checked with `analyze_data.py`.)
Ali's keyword rule (31.3 / 42.8) was not reproduced on this data; we do not know the rule.

### Open questions
- How many decisions really exceed 512 tokens? (`analyze_data.py`, token part not run yet)
- Does BERTurk + head-512 match the published 75.3?
- Casing check: 3 tokenizers (train.py prints a sample of tokens at the start).

## Runs
(Automatic record: results/run_log.jsonl. Add comments here.)

## 2026-12-19 — Casing check: uncased models (bert128k, legal)
**Question**: The `KocLab-Bilkent/BERTurk-Legal` repository only has `vocab.txt` (no tokenizer_config); according to `config.json` its base is `dbmdz/bert-base-turkish-128k-uncased`.
The HF default (`do_lower_case=True`, `strip_accents=None`) strips accents and turns `I` into `i`: `düzeltilerek → duzelt ##ilerek`, `BOZULMASINA → bozulmasina`.
57 thousand vocabulary entries contain ş/ç/ğ/ö/ü/ı, so "fixing" this (Turkish lower-casing + `strip_accents=False`) looks tempting.
**Test** (`scripts/tokenizer_probe.py`): 60 test decisions, 15% masked, MLM top-1 accuracy:

| Model | HF default | Turkish lower-casing, accents kept |
|---|---:|---:|
| BERTurk-Legal | **73.3** | 54.5 |
| BERT-TR-128k | **72.6** | 50.6 |

**Decision**: Both models saw accent-stripped text during pretraining; **the HF default is correct** and `train.py` is used unchanged.
Side note: Turkish lower-casing also turns `[MASK]` into `[mask]`, which is split into `[`, `mask`, `]`; watch out for this if anyone tries it later.
Side note 2: Legal pretraining improves MLM on this data by only 0.7 points (73.3 vs 72.6); do not expect a big difference in classification.

## 2026-12-19 — BERTurk-Legal, head and tail, 3 seeds
Runs: Colab T4, 26–29 min per run, `--ckpt-dir /content/ckpt` (weights were not written to Drive). Same settings as the other models; tokenizer is the HF default (see the casing check above).
BERTurk-Legal is BERT-TR-128k-uncased with continued pretraining on legal text; **128k is the main comparison for the effect of legal pretraining**, and BERTurk is secondary because it has a different vocabulary and casing.

| Model | head-512 | tail-512 | tail − head | dev head | dev tail |
|---|---:|---:|---:|---:|---:|
| BERTurk | 74.68 ± 0.44 | 82.56 ± 0.15 | +7.88 | 75.21 | 83.34 |
| BERT-TR-128k | 75.61 ± 0.92 | 82.59 ± 0.37 | +6.98 | 76.58 | **84.75** |
| BERTurk-Legal | **76.43 ± 0.35** | **84.39 ± 0.54** | +7.96 | **77.28** | 83.51 |

Test macro-F1, mean of 3 seeds ± standard deviation; dev columns are 3-seed means.

**Are the differences real?** Bootstrap with 2,000 resamples, paired by seed (test decisions are resampled and the difference is averaged over 3 seeds):

| Comparison | head | tail |
|---|---|---|
| Legal − 128k (legal pretraining) | +0.81, 95% CI [−0.79, +2.39] | **+1.80, [+0.54, +3.14]** |
| Legal − BERTurk | +1.75, [+0.06, +3.46] | +1.83, [+0.36, +3.32] |
| 128k − BERTurk (vocabulary/casing) | +0.93, [−0.81, +2.76] | +0.03, [−1.39, +1.45] |

Decisions with tail that "only 128k gets right / only Legal gets right": s42 26/45, s43 32/51, s44 31/38; in favour of Legal for all three seeds.
**Caveat**: On the dev set, 128k is ahead of Legal with tail (84.75 vs 83.51). The test difference is significant but contradicts dev; the report should say "legal pretraining adds ~1.8 points on test with tail, unclear with head", not claim a definite advantage.

**Where does the difference come from?** Per-class F1 (mean of 3 seeds):

| | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME |
|---|---:|---:|---:|---:|---:|
| tail BERTurk | 91.1 | 87.1 | 97.9 | 91.0 | 45.7 |
| tail 128k | 91.6 | 87.5 | 97.9 | 90.7 | 45.2 |
| tail Legal | 91.9 | 88.9 | 98.2 | 91.2 | **51.8** |
| head BERTurk | 85.0 | 77.1 | 97.9 | 90.3 | 23.3 |
| head 128k | 85.5 | 78.0 | 97.7 | 90.3 | 26.7 |
| head Legal | 85.9 | 78.8 | 98.0 | 90.6 | **28.9** |

Most of the gain comes from DÜZELTME (tail +6.6 points over 128k) and BOZMA (+1.4). Confusion matrix (s42, tail, compared with BERTurk): BOZMA → ONAMA errors 54 → 45; DÜZELTME correct 13 → 17 (of 43 decisions).

**What does not change**: On the 186 header-only test decisions, tail accuracy is ~83% for all three models (BERTurk 83.3, 128k 83.7, Legal 83.2); when the text holds no information, legal pretraining does not help either. On the other decisions: 91.6 / 91.8 / 92.5.
In the sample of 30 BERTurk tail errors (`error_analysis.md`), Legal (3 seeds) fixes 27 of 90 predictions; fewest in K4 (masked fixed phrase, 4/21), most in K5–K6 (7/15).

**For the title claim**: The effect of the window position (7–8 points) is almost the same for all three models and four times the largest model difference (~1.8). Legal tail is the only model above the TF-IDF last-300-words baseline (82.92).
Files: `preds/legal_*`, `results/confusion_legal_s42.md`, `results/errors_legal_tail_s42.csv` (category column empty, not read yet).
