"""Okuma stratejileri: uzun bir kararin hangi max_length token'inin modele girecegi."""


def encode(tokenizer, text, strategy, max_length=512):
    """Metni stratejiye gore max_length token'a indirger, [CLS] ... [SEP] ekler (3 model de BERT).
    head: ilk max_length-2 token  (yazarlarin truncation=True ayariyla ayni sonuc)
    tail: son  max_length-2 token (truncation_side='left' ile ayni sonuc)
    ht:   ilk yarisi + son yarisi
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    assert cls_id is not None and sep_id is not None, "BERT tipi tokenizer bekleniyor"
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
