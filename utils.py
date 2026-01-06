def tokenize_messages(messages, tokenizer):
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        add_special_tokens=False,
    )
    return ids


def recover_tokens(ids, tokenizer):
    tokens = []
    for idx in ids:
        token = tokenizer.decode([idx])
        tokens.append(token)
    return tokens


def recover_text(ids, tokenizer):
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return text


def inspect_chat(ids, tokenizer):
    tokens = []
    decoded_text = recover_text(ids, tokenizer)
    reconstructed_tokens = []
    bos_token = getattr(tokenizer, "bos_token", None)
    eos_token = getattr(tokenizer, "eos_token", None)

    for idx, token_id in enumerate(ids):
        token_text = tokenizer.decode([token_id])
        is_bos = bos_token is not None and token_text == bos_token
        is_eos = eos_token is not None and token_text == eos_token
        tokens.append(
            {
                "id": token_id,
                "text": token_text,
                "is_bos": is_bos,
                "is_eos": is_eos,
                "idx": idx,
            }
        )
        reconstructed_tokens.append(token_text)

    reconstructed = "".join(reconstructed_tokens)

    return {
        "decoded_text": decoded_text,
        "reconstructed": reconstructed,
        "is_match": decoded_text == reconstructed,
        "tokens": tokens,
        "bos_token": bos_token,
        "eos_token": eos_token,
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
