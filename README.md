# LawBERT

**Does it matter which 512 tokens of a long court decision a Turkish encoder reads, or do you need a legal-domain model?**

GTU CSE 657 Natural Language Processing · Team 5 · Verdict classification on TurkVerdict (TurkishLegalBench): ONAMA, BOZMA, GÖNDERME, RED, DÜZELTME.

## Results (test, 2,262 decisions, macro-F1, 3 seeds)

| Model | head-512 | tail-512 |
|---|---|---|
| BERTurk | 74.68 ± 0.44 (published: 75.3) | 82.56 ± 0.15 |
| BERT-TR-128k | 75.61 ± 0.92 (published: 79.4) | 82.59 ± 0.37 |
| BERTurk-Legal | **76.43 ± 0.35** | **84.39 ± 0.54** |

± is the standard deviation across seeds. The effect of the reading window (tail − head, 7–8 points) is almost the same for all three models and much larger than any difference between models. BERTurk-Legal beats its base model BERT-TR-128k by +1.80 with tail (paired bootstrap 95% CI [+0.54, +3.14]) and by +0.81 with head ([−0.79, +2.39], not significant). On the dev set, 128k is ahead with tail (84.75 vs 83.51).

Baselines: majority class 10.11 · TF-IDF + LR on the first 300 words 75.14 · on the last 300 words 82.92.

The outcome phrases in the data are replaced by `[MASK]`, so tail-512 reads the reasoning before the ruling, not the ruling itself. Details: [docs/LOG.md](docs/LOG.md), [docs/error_analysis.md](docs/error_analysis.md).

## Repository layout

```text
lawbert/
├── src/lawbert/            Python package
│   ├── config.py           paths, labels, models, training settings
│   ├── data.py             finding and loading the data
│   ├── reading.py          reading strategies: head / tail / ht
│   ├── metrics.py          macro-F1, per-class scores, seed summary
│   ├── train.py            training               python -m lawbert.train
│   ├── score.py            scoring                python -m lawbert.score
│   ├── baselines.py        majority + TF-IDF      python -m lawbert.baselines
│   ├── analyze.py          data analysis          python -m lawbert.analyze
│   └── errors.py           error analysis         python -m lawbert.errors
├── scripts/
│   ├── download_data.sh    downloads the data from Zenodo
│   ├── run_all.sh          retrains all 18 runs and prints the results table
│   ├── make_results_pdf.py builds the results report (LaTeX) from preds/
│   └── tokenizer_probe.py  checks the tokenizer setting of the uncased models with MLM
├── reports/                LawBERT_Results.pdf and its LaTeX source (reports/latex/)
├── notebooks/LawBERT_Colab.ipynb   the runs, in order, on Colab
├── preds/                  test predictions (dev predictions in preds/dev/), one file per run
├── results/                score summary, run log, confusion matrices, error samples
├── docs/                   experiment log and error analysis
├── tests/                  unit tests
└── data/                   data (not in git, fetched by download_data.sh)
```

## Reproduce the main results table

After the setup below, one command rebuilds the table above from the saved predictions (no GPU or data needed, a few seconds):

```bash
python -m lawbert.score --aggregate preds/
```

It prints mean ± SD for every model and both windows, plus the baselines, and rewrites `results/results.json`.

To retrain all 18 runs from scratch and print the same table (GPU needed, about 8 hours on a Colab T4):

```bash
bash scripts/run_all.sh
```

This writes to `preds_rerun/` and leaves the saved predictions alone. Retrained scores can differ slightly from the table, because GPU training is not fully deterministic even with fixed seeds.

## Seeds

- **Training:** 42, 43 and 44 for every model and reading window. The seed sets both the initialisation and the data order (`seed`, `data_seed`).
- **Error sample:** 42 (`python -m lawbert.errors`).
- **Bootstrap in the PDF report:** 0, with 2,000 resamples. The intervals quoted under the results table come from a separate bootstrap run, so they differ slightly from the PDF.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/enesodevv/lawbert-gtu.git lawbert && cd lawbert
pip install -r requirements.txt
pip install -e .
bash scripts/download_data.sh
```

`download_data.sh` puts the data in `data/TurkVerdict/`. If your data is elsewhere, point to it with `LAWBERT_DATA=/path/to/data`. The Drive layout (`NLP/lawbert` next to `NLP/TurkVerdict/TurkVerdict`) is found automatically.

### Library versions

| Library | Version | Used for |
|---|---|---|
| torch | 2.14.1+cu130 | all 18 training runs (Tesla T4) |
| transformers | 5.22.1 | BERTurk runs |
| transformers | 5.24.1 | BERT-TR-128k and BERTurk-Legal runs |
| scikit-learn | 1.10.0 | scoring and report |
| numpy | 2.5.3 | scoring and report |
| matplotlib | 3.10.9 | report figures only (not in `requirements.txt`) |

The torch and transformers versions are recorded per run in `results/run_log.jsonl`. `requirements.txt` does not pin versions; to match the later runs, use `pip install torch==2.14.1 transformers==5.24.1`.

## Usage

```bash
python -m lawbert.baselines                      # baselines in one command (no GPU, ~1 min)
python -m lawbert.score --aggregate preds/       # results table from saved predictions -> results/results.json
python -m lawbert.errors                         # confusion matrices, dev scores, sample of 30 errors
python -m lawbert.analyze                        # token lengths, [MASK] position
python scripts/make_results_pdf.py               # results report -> reports/LawBERT_Results.pdf (needs tectonic)

# training (GPU machine or Colab T4; ~25-30 min per run)
python -m lawbert.train --model berturk --strategy tail --seed 42
python -m lawbert.train --model berturk --strategy tail --seed 42 --batch-size 4 --grad-accum 4   # 4 GB GPU
python -m lawbert.train --model berturk --strategy tail --seed 42 --max-train 500 --epochs 1 --out preds_smoke   # smoke test
python -m pytest                                 # tests
```

Each training run writes `preds/<model>_<strategy>_s<seed>.jsonl` (test) and `preds/dev/…` (dev), and appends one line to `results/run_log.jsonl`. Models: `berturk`, `bert128k`, `legal`, or any Hugging Face name. Strategies: `head`, `tail`, `ht` (first 255 + last 255 tokens).

On Colab: open `notebooks/LawBERT_Colab.ipynb` and run the cells in order. Finished runs are skipped.

## Notes

- **Same settings as the dataset authors:** lr 2e-5, effective batch 16, 3 epochs, weight decay 0.01, best model chosen by dev macro-F1.
- **Metric:** macro-F1 over 5 classes (DÜŞME has no examples). The `authors-style` value uses the authors' calculation.
- **The TF-IDF baseline depends on the scikit-learn version:** our reported numbers come from the original run. scikit-learn 1.10 gives 82.88 (tail) and 75.27 (head); the majority class does not change.
- **Not in the repository:** the data (licence and size) and the model weights (`ckpt/`, ~1.3 GB per run; `lawbert.train` recreates them).
- **Old file names:** `train.py` → `python -m lawbert.train`, `score.py` → `lawbert.score`, `baselines.py` → `lawbert.baselines`, `analyze_data.py` → `lawbert.analyze`, `error_analysis.py` → `lawbert.errors`, `common.py` → `config.py` + `data.py` + `reading.py`.

## Sources

- Data: Erkan & Yozgatlıgil (2026), TurkishLegalBench, Zenodo, DOI [10.5281/zenodo.20680163](https://doi.org/10.5281/zenodo.20680163), CC BY-NC-SA 4.0.
- Authors' code: <https://github.com/mrkn7/TurkishLegalBench>
