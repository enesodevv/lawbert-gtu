import pytest

from lawbert.reading import encode


class FakeTokenizer:
    """Fake BERT tokenizer that treats every word as one token: 'w7' -> 7."""
    cls_token_id, sep_token_id = 101, 102

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(w[1:]) for w in text.split()]}


TOK = FakeTokenizer()
TEXT = " ".join(f"w{i}" for i in range(1, 11))   # 10 tokens: 1..10


def test_short_text_is_kept_whole():
    for s in ("head", "tail", "ht"):
        assert encode(TOK, TEXT, s, max_length=20) == [101] + list(range(1, 11)) + [102]


def test_head_tail_ht():
    # max_length 6 -> 4 content tokens
    assert encode(TOK, TEXT, "head", max_length=6) == [101, 1, 2, 3, 4, 102]
    assert encode(TOK, TEXT, "tail", max_length=6) == [101, 7, 8, 9, 10, 102]
    assert encode(TOK, TEXT, "ht", max_length=6) == [101, 1, 2, 9, 10, 102]


def test_ht_odd_budget():
    # max_length 7 -> 5 content tokens: first 2 + last 3
    assert encode(TOK, TEXT, "ht", max_length=7) == [101, 1, 2, 8, 9, 10, 102]


def test_unknown_strategy():
    with pytest.raises(ValueError):
        encode(TOK, TEXT, "middle", max_length=6)
