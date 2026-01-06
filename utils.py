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


def show_text(ids, tokenizer):
    text_tokens = "".join(recover_tokens(ids, tokenizer))
    text = recover_text(ids, tokenizer)
    print("----Decoded Text----")
    print(repr(text))
    if text == text_tokens:
        pass
    else:
        print(
            "----Mismatch between decoded text and reconstructed text from tokens----"
        )
        print(repr(text_tokens))

