# Error analysis (first version): BERTurk tail-512, seed 42

Source: `preds/berturk_tail_s42.jsonl`. The model makes 199 errors on the test set; 30 of them were drawn at random (`random.seed(42)`, `python -m lawbert.errors`). For each one, the 45 words before the final `[MASK]` were read and one category was assigned. Details: `results/errors_berturk_tail_s42.csv`.

> The categories were assigned in a single pass by an AI assistant (Claude). A team member should check the `category` column of the CSV before they are used in the report.

| Code | Category | Count (30) | Example doc_id | Description |
|---|---|---:|---|---|
| K4 | Deciding word masked inside a fixed phrase | 7 | `JUD-f6b17436bf85` | “Temyiz isteminin [MASK] gerektiği düşünülmektedir” (Council of State) or “esastan [MASK] ilişkin” (regional appeal). The sentence frame is the same for ONAMA, RED and BOZMA; the word that separates them is gone. |
| K1 | Header only, no reasoning left | 6 | `JUD-576fcbb91aca` | About 70 tokens: chamber, case number, court and a single `[MASK]`. Reasoning and ruling are both gone; the model falls back to the majority class (ONAMA). |
| K2 | DÜZELTME not recognised | 6 | `JUD-956024b35017` | True class DÜZELTME, predicted ONAMA or BOZMA (here ONAMA with probability 0.99). Only 339 training examples. |
| K3 | No verdict cue in the window | 6 | `JUD-d195ec01de7d` | The whole ruling paragraph became one `[MASK]`; the last part the model reads is a quoted law or long reasoning. Mostly long decisions (about 3,300 tokens in this example). |
| K5 | Procedural history of earlier rulings | 3 | `JUD-1dc15a7e9abd` | The text ends with a summary of earlier rulings (resistance, compliance, competent chamber). GÖNDERME and RED get confused with BOZMA. |
| K6 | Other: a cue is present but missed | 2 | `JUD-0d7cd870c6f0` | The reasoning clearly points to reversal (“karar düzeltme itirazlarının kabulüyle…”) but the prediction is ONAMA. |

## Supporting numbers on the full test set

- **K1 (header only):** **186 of the 2,262** test decisions (8.2%) have fewer than 60 words and a single `[MASK]`. tail-512 accuracy is 83.9% on them and 91.9% on the rest; 30 of the 199 errors come from this group. In the older unmasked release (Zenodo v1) the same decisions have their full text.
- **Most frequent confusion:** true BOZMA → predicted ONAMA, 54 decisions (91 with head). Second is ONAMA → BOZMA, 27 (80 with head).
- **DÜZELTME:** only 13 of 43 decisions are correct (6 with head). F1 is 44.1 with tail and 22.6 with head.
