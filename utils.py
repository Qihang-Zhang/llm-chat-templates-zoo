def tokenize_messages(messages, tokenizer, add_generation_prompt=True):
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        add_special_tokens=False,
    )
    return ids


def recover_text(ids, tokenizer):
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return text


def inspect_chat(ids, tokenizer, messages=None, add_generation_prompt=True):
    tokens = []
    decoded_text = recover_text(ids, tokenizer)
    bos_token = getattr(tokenizer, "bos_token", None)
    eos_token = getattr(tokenizer, "eos_token", None)
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    role_map = []

    if messages:
        prev_len = 0
        for idx, message in enumerate(messages):
            is_last = idx == len(messages) - 1
            try:
                partial_ids = tokenizer.apply_chat_template(
                    messages[: idx + 1],
                    tokenize=True,
                    add_generation_prompt=add_generation_prompt if is_last else False,
                    add_special_tokens=False,
                )
            except ValueError:  # pragma: no cover - chat templates may not be available or supported in some tokenizers
                role_map = []
                break
            current_len = len(partial_ids)
            role_map.extend([message.get("role")] * (current_len - prev_len))
            prev_len = current_len
        if add_generation_prompt and prev_len < len(ids):
            role_map.extend(["assistant"] * (len(ids) - prev_len))
        role_map = role_map[: len(ids)]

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
                "role": role_map[idx] if idx < len(role_map) else None,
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
