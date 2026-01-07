import json
from typing import List, Mapping

import streamlit as st
from transformers import AutoTokenizer

from utils import *


def main(
    model_name: str,
    messages: List[Mapping[str, str]],
    config_path: str,
    role_list: List[str],
):

    st.set_page_config(page_title="Chat Template Inspector", layout="wide")
    inject_styles(config_path)
    st.title("Tokenizer Chat Template Inspector")
    st.write(
        "Visualize `tokenizer.apply_chat_template` outputs with BOS/EOS highlighting."
    )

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
        render_messages_preview(messages, role_list)

    st.subheader("Decoded Text (repr)")
    st.markdown(
        render_repr_html(chat_info["tokens"], chat_info["decoded_text"], role_list),
        unsafe_allow_html=True,
    )
    if not chat_info.get("is_match"):
        with st.expander("Reconstructed from tokens (repr)", expanded=False):
            st.markdown(
                render_repr_html(
                    chat_info["tokens"], chat_info["reconstructed"], role_list
                ),
                unsafe_allow_html=True,
            )

    st.subheader("Tokens")
    render_tokens_table(chat_info["tokens"], role_list)


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(
        main,
        default_config_files=[
            "configs/default.yaml",
        ],
    )
