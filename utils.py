import html
import json
from pathlib import Path

import json
from typing import List, Mapping

import streamlit as st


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


def inject_styles(config_path):
    html_styles = Path(config_path).read_text(encoding="utf-8")
    st.markdown(html_styles, unsafe_allow_html=True)


def format_messages(messages: List[Mapping[str, str]]) -> str:
    return json.dumps(messages, ensure_ascii=False, indent=2)


def parse_messages(raw: str) -> List[Mapping[str, str]]:
    messages = json.loads(raw)
    if not isinstance(messages, list):
        raise ValueError("Messages should be a list of objects with role/content.")
    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("Each message must be an object with role/content.")
        if "role" not in message or "content" not in message:
            raise ValueError("Each message needs 'role' and 'content' fields.")
    return messages  # type: ignore[return-value]


def escape_for_repr(text: str, quote_char: str) -> str:
    escaped = text.encode("unicode_escape").decode("ascii")
    return escaped.replace(quote_char, f"\\{quote_char}")


def render_repr_html(
    tokens: List[Mapping], full_text: str, role_list: List[str]
) -> str:
    full_repr = repr(full_text)
    quote_char = full_repr[0]
    parts = [html.escape(quote_char)]
    for token in tokens:
        classes = []
        if token.get("is_bos"):
            classes.append("bos")
        if token.get("is_eos"):
            classes.append("eos")

        # Check if token text is a role keyword
        token_text = str(token.get("text", ""))
        if token_text in role_list:
            classes.append(f"role-chip {token_text}")

        class_attr = f' class="{" ".join(classes)}"' if classes else ""
        escaped_token = escape_for_repr(token_text, quote_char)
        parts.append(f"<span{class_attr}>{html.escape(escaped_token)}</span>")
    parts.append(html.escape(quote_char))
    return "".join(parts)


def render_messages_preview(messages: List[Mapping[str, str]], role_list: List[str]):
    st.markdown("**Messages Preview**")
    for message in messages:
        role = message.get("role", "unknown")
        role_class = role if role in role_list else "assistant"
        content = html.escape(str(message.get("content", "")))
        st.markdown(
            f"<div class='message-row'><span class='role-chip {role_class}'>{role}</span> "
            f"<span class='message-content'>{content}</span></div>",
            unsafe_allow_html=True,
        )


def render_tokens_table(tokens: List[Mapping], role_list: List[str]):
    header = "<tr><th>Idx</th><th>ID</th><th>Text</th></tr>"
    rows = []
    for token in tokens:
        classes = []
        if token.get("is_bos"):
            classes.append("bos")
        if token.get("is_eos"):
            classes.append("eos")
        token_text = str(token.get("text", ""))
        if token_text in role_list:
            classes.append("role")

        class_attr = f" class=\"{' '.join(classes)}\"" if classes else ""
        text_repr = html.escape(repr(token.get("text", "")))
        chip_class = " ".join(filter(None, ["token-chip"] + classes))
        rows.append(
            f"<tr{class_attr}>"
            f"<td>{token.get('idx')}</td>"
            f"<td>{token.get('id')}</td>"
            f"<td><span class='{chip_class}'>{text_repr}</span></td>"
            f"</tr>"
        )
    table = f"<table class='token-table'>{header}{''.join(rows)}</table>"
    st.markdown(table, unsafe_allow_html=True)
