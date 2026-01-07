def tokenize_messages(messages, tokenizer):
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        add_special_tokens=False,
        # trust_remote_code=True,
        # enable_thinking=True,
    )
    return ids


def recover_text(ids, tokenizer):
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return text


def inspect_chat(ids, tokenizer):
    tokens = []
    decoded_text = recover_text(ids, tokenizer)
    bos_token = getattr(tokenizer, "bos_token", None)
    eos_token = getattr(tokenizer, "eos_token", None)

    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    bos = tokenizer.special_tokens_map.get("bos_token")
    eos = tokenizer.special_tokens_map.get("eos_token")

    assert bos == bos_token, "Inconsistent bos token"
    assert eos == eos_token, "Inconsistent eos token"

    decoded_tokens = tokenizer.batch_decode(
        [[token_id] for token_id in ids],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    for idx, (token_id, token_text) in enumerate(zip(ids, decoded_tokens)):
        is_bos = bos_token_id is not None and token_id == bos_token_id
        is_eos = eos_token_id is not None and token_id == eos_token_id
        tokens.append(
            {
                "id": token_id,
                "text": token_text,
                "is_bos": is_bos,
                "is_eos": is_eos,
                "idx": idx,
            }
        )

    reconstructed = "".join(token["text"] for token in tokens)

    return {
        "decoded_text": decoded_text,
        "reconstructed": reconstructed,
        "is_match": decoded_text == reconstructed,
        "tokens": tokens,
        "bos_token": bos_token,
        "eos_token": eos_token,
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
    }


def show_text(ids, tokenizer):
    result = inspect_chat(ids, tokenizer)
    print("----Decoded Text----")
    print(repr(result["decoded_text"]))
    if not result["is_match"]:
        print(
            "----Mismatch between decoded text and reconstructed text from tokens----"
        )
        print(repr(result["reconstructed"]))
