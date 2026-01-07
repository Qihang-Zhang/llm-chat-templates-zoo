import html
import json
from pathlib import Path
from typing import List, Mapping

import streamlit as st
from transformers import AutoTokenizer

from utils import *

HTML_STYLES = Path("configs/html_config.md").read_text(encoding="utf-8")


def inject_styles():
    st.markdown(HTML_STYLES, unsafe_allow_html=True)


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


def build_repr_html(
        tokens: List[Mapping], 
        full_text: str,
        role_list: List[str] = ["system", "user", "assistant"]) -> str:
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


def render_messages_preview(
        messages: List[Mapping[str, str]],
        role_list: List[str] = ["system", "user", "assistant"]):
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


def render_tokens_table(
        tokens: List[Mapping],
        role_list: List[str] = ["system", "user", "assistant"]):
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


def main(
        model_name: str,
        messages: List[Mapping[str, str]]):
    
    st.set_page_config(page_title="Chat Template Inspector", layout="wide")
    inject_styles()
    st.title("Tokenizer Chat Template Inspector")
    st.write("Visualize `tokenizer.apply_chat_template` outputs with BOS/EOS highlighting.")

    with st.sidebar:
        st.header("Model Settings")
        model_name = st.text_input("Model name", value=model_name)
        st.caption(
            "add_special_tokens is fixed to False to avoid inserting extra tokens during inspection."
        )
        st.markdown("---")
        st.header("Messages")
        messages_text = st.text_area(
            "Messages (JSON list)",
            value=format_messages(messages),
            height=220,
        )
        run_button = st.button("Inspect", type="primary")

    if not run_button:
        return

    try:
        messages = parse_messages(messages_text)
    except (json.JSONDecodeError, ValueError) as exc:
        st.error(f"Invalid messages input: {exc}")
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        ids = tokenize_messages(messages, tokenizer)
        chat_info = inspect_chat(ids, tokenizer)
    except (
        ValueError,
        OSError,
        RuntimeError,
        ConnectionError,
    ) as exc:
        st.error(f"Failed to inspect chat template: {exc}")
        return

    meta_col, messages_col = st.columns([1, 1])

    with meta_col:
        st.subheader("Metadata")
        st.write(
            {
                "model": model_name,
                "bos_token": chat_info.get("bos_token"),
                "bos_token_id": chat_info.get("bos_token_id"),
                "eos_token": chat_info.get("eos_token"),
                "eos_token_id": chat_info.get("eos_token_id"),
                "ids_length": len(ids),
            }
        )
        st.code(ids, language="json")
    with messages_col:
        render_messages_preview(messages)

    st.subheader("Decoded Text (repr)")
    st.markdown(
        build_repr_html(chat_info["tokens"], chat_info["decoded_text"]),
        unsafe_allow_html=True,
    )

    with st.expander("Reconstructed from tokens (repr)", expanded=False):
        st.markdown(
            build_repr_html(chat_info["tokens"], chat_info["reconstructed"]),
            unsafe_allow_html=True,
        )

    if not chat_info.get("is_match"):
        st.warning("Decoded text and reconstructed text from tokens do not match.")

    st.subheader("Tokens")
    render_tokens_table(chat_info["tokens"])


if __name__ == "__main__":
    from jsonargparse import CLI
    CLI(
        main,
        default_config_files=[
            "configs/default_model.yaml",
            "configs/default_messages.yaml",
        ],
    )
