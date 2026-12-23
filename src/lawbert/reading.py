"""Reading strategies: which max_length tokens of a long decision the model sees."""


def encode(tokenizer, text, strategy, max_length=512):
    """Cuts the text to max_length tokens and adds [CLS] ... [SEP] (all 3 models are BERT).
    head: first max_length-2 tokens (same result as the authors' truncation=True)
    tail: last max_length-2 tokens (same result as truncation_side='left')
    ht:   first half + last half of the budget
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    assert cls_id is not None and sep_id is not None, "expected a BERT-style tokenizer"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    budget = max_length - 2
    if len(ids) > budget:
        if strategy == "head":
            ids = ids[:budget]
        elif strategy == "tail":
            ids = ids[-budget:]
        elif strategy == "ht":
            h = budget // 2
            ids = ids[:h] + ids[-(budget - h):]
        else:
            raise ValueError(strategy)
    return [cls_id] + ids + [sep_id]
