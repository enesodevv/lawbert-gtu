import json

import pytest

from lawbert.config import PREDS_DIR, RESULTS_DIR
from lawbert.metrics import aggregate, score


def test_perfect_and_majority():
    gold = ["ONAMA", "BOZMA", "RED", "GÖNDERME", "DÜZELTME"]
    assert score(gold, gold)["macro_f1"] == pytest.approx(100.0)
    s = score(gold, ["ONAMA"] * 5)
    # ONAMA: P=0.2, R=1 -> F1=1/3; the others 0 -> macro = (1/3)/5
    assert s["macro_f1"] == pytest.approx(100 * (1 / 3) / 5)
    assert s["per_class"]["ONAMA"]["support"] == 1


def test_dusme_prediction_counts_only_in_authors_metric():
    gold = ["ONAMA", "BOZMA"]
    pred = ["ONAMA", "DÜŞME"]
    s = score(gold, pred)
    # 5 classes: ONAMA 1, the others 0 -> 20. Authors' style: ONAMA, BOZMA, DÜŞME -> 1/3
    assert s["macro_f1"] == pytest.approx(20.0)
    assert s["macro_f1_authors"] == pytest.approx(100 / 3)


@pytest.mark.skipif(not (PREDS_DIR / "berturk_tail_s42.jsonl").exists(), reason="tahmin dosyalari yok")
def test_saved_predictions_reproduce_results_json(tmp_path):
    """The summary computed from the saved predictions must equal results/results.json."""
    out = tmp_path / "results.json"
    aggregate(str(PREDS_DIR), str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))
