import json

import pytest

from lawbert import data


def test_env_var_wins(tmp_path, monkeypatch):
    for name in data.SPLIT_FILES.values():
        (tmp_path / name).write_text(json.dumps({"doc_id": "JUD-x", "text": "a [MASK]", "outcome": "ONAMA"}) + "\n",
                                     encoding="utf-8")
    monkeypatch.setenv("LAWBERT_DATA", str(tmp_path))
    assert data.find_data_dir() == tmp_path
    assert data.load_split("dev")[0]["outcome"] == "ONAMA"


def test_missing_data_message(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWBERT_DATA", str(tmp_path / "yok"))
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "yok2")
    monkeypatch.setattr(data, "ROOT", tmp_path / "a" / "b")
    with pytest.raises(FileNotFoundError, match="download_data.sh"):
        data.find_data_dir()
