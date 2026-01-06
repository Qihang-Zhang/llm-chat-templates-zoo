import html
import json
from typing import List, Mapping

import streamlit as st
from transformers import AutoTokenizer
try:  # pragma: no cover - optional for environments without transformers installed yet
    from transformers.tokenization_utils_base import TokenizerError
except ImportError:  # pragma: no cover
    class TokenizerError(Exception):
        pass
try:  # pragma: no cover
    from transformers.utils.hub import HFValidationError
except ImportError:  # pragma: no cover
    class HFValidationError(Exception):
        pass

from utils import inspect_chat


DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_MESSAGES: List[Mapping[str, str]] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": "Give me a short introduction to large language models.",
    },
    {
        "role": "assistant",
        "content": "Large language models (LLMs) are advanced AI systems designed to understand and generate human-like text based on vast amounts of data. They are used in various applications, including chatbots, content creation, and language translation.",
    },
    {"role": "user", "content": "Can you explain it in one sentence?"},
]


def inject_styles():
    st.markdown(
        """
<style>
.bos { background-color: #fff7d6; }
.eos { background-color: #ffe3e0; }
.token-chip {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 6px;
    background: #f3f4f6;
    font-family: monospace;
    font-size: 0.9rem;
}
.role-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    margin-right: 8px;
    font-size: 0.8rem;
    text-transform: capitalize;
}
.role-chip.system { background: #dbeafe; color: #1e3a8a; }
.role-chip.user { background: #dcfce7; color: #166534; }
.role-chip.assistant { background: #ffe4e6; color: #9f1239; }
.message-row { margin-bottom: 6px; }
.message-content { font-size: 0.95rem; }
.token-table { width: 100%; border-collapse: collapse; }
.token-table th, .token-table td { padding: 6px 8px; border-bottom: 1px solid #e5e7eb; font-family: monospace; }
.token-table tr.bos { background-color: #fffaf0; }
.token-table tr.eos { background-color: #fff0ed; }
</style>
        """,
        unsafe_allow_html=True,
    )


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


def build_repr_html(tokens: List[Mapping], full_text: str) -> str:
    full_repr = repr(full_text)
    quote_char = full_repr[0]
    parts = [html.escape(quote_char)]
    for token in tokens:
        classes = []
        if token.get("is_bos"):
            classes.append("bos")
        if token.get("is_eos"):
            classes.append("eos")
        class_attr = f' class="{" ".join(classes)}"' if classes else ""
        escaped_token = escape_for_repr(str(token.get("text", "")), quote_char)
        parts.append(f"<span{class_attr}>{html.escape(escaped_token)}</span>")
    parts.append(html.escape(quote_char))
    return "".join(parts)


def render_messages_preview(messages: List[Mapping[str, str]]):
    st.markdown("**Messages Preview**")
    for message in messages:
        role = message.get("role", "unknown")
        role_class = role if role in {"system", "user", "assistant"} else "assistant"
        content = html.escape(str(message.get("content", "")))
        st.markdown(
            f"<div class='message-row'><span class='role-chip {role_class}'>{role}</span>"
            f"<span class='message-content'>{content}</span></div>",
            unsafe_allow_html=True,
        )


def render_tokens_table(tokens: List[Mapping]):
    header = "<tr><th>Idx</th><th>ID</th><th>Text</th></tr>"
    rows = []
    for token in tokens:
        classes = []
        if token.get("is_bos"):
            classes.append("bos")
        if token.get("is_eos"):
            classes.append("eos")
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


def main():
    st.set_page_config(page_title="Chat Template Inspector", layout="wide")
    inject_styles()
    st.title("Tokenizer Chat Template Inspector")
    st.write("Visualize `tokenizer.apply_chat_template` outputs with BOS/EOS highlighting.")

    with st.sidebar:
        st.header("Model Settings")
        model_name = st.text_input("Model name", value=DEFAULT_MODEL)
        add_generation_prompt = st.checkbox("add_generation_prompt", value=True)
        st.caption(
            "add_special_tokens is fixed to False to avoid inserting extra tokens during inspection."
        )
        trust_remote_code = st.checkbox("trust_remote_code", value=False)
        use_fast = st.checkbox("use_fast", value=True)
        st.markdown("---")
        st.header("Messages")
        messages_text = st.text_area(
            "Messages (JSON list)",
            value=format_messages(DEFAULT_MESSAGES),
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
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, use_fast=use_fast
        )
        # Keep add_special_tokens disabled to inspect the raw chat template output.
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            add_special_tokens=False,
        )
        chat_info = inspect_chat(ids, tokenizer)
    except (
        ValueError,
        OSError,
        RuntimeError,
        ConnectionError,
        TokenizerError,
        HFValidationError,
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
                "eos_token": chat_info.get("eos_token"),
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
    main()
