import html
import json
from pathlib import Path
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

from utils import *


DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
COMMON_MODELS_PATH = Path(__file__).parent / "configs" / "common_models.json"
COMMON_MODELS_MAX_SIZE = 100 * 1024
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
.role-shade { padding: 1px 4px; border-radius: 4px; margin: 0 1px; }
.role-shade.system { background: #dbeafe; color: #1e3a8a; }
.role-shade.user { background: #dcfce7; color: #166534; }
.role-shade.assistant { background: #ffe4e6; color: #9f1239; }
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
        role = token.get("role")
        if token.get("is_bos"):
            classes.append("bos")
        if token.get("is_eos"):
            classes.append("eos")
        if role in {"system", "user", "assistant"}:
            classes.extend(["role-shade", role])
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
    header = "<tr><th>Idx</th><th>ID</th><th>Role</th><th>Text</th></tr>"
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
        role = token.get("role")
        role_chip = (
            f"<span class='role-chip {role}'>{html.escape(role)}</span>"
            if role
            else "-"
        )
        rows.append(
            f"<tr{class_attr}>"
            f"<td>{token.get('idx')}</td>"
            f"<td>{token.get('id')}</td>"
            f"<td>{role_chip}</td>"
            f"<td><span class='{chip_class}'>{text_repr}</span></td>"
            f"</tr>"
        )
    table = f"<table class='token-table'>{header}{''.join(rows)}</table>"
    st.markdown(table, unsafe_allow_html=True)


def load_common_models() -> List[str]:
    try:
        size = COMMON_MODELS_PATH.stat().st_size
        if size > COMMON_MODELS_MAX_SIZE:
            raise ValueError(
                f"common_models.json exceeds {COMMON_MODELS_MAX_SIZE} bytes; "
                "please reduce its size"
            )
        raw_models = COMMON_MODELS_PATH.read_text(encoding="utf-8")
        data = json.loads(raw_models)
        if isinstance(data, list):
            models = [str(item) for item in data if isinstance(item, str)]
            if not models:
                raise ValueError("common_models.json does not contain any model names")
            return models
        raise ValueError("common_models.json must be a JSON array of strings")
    except OSError:
        st.warning("Unable to read common_models.json; falling back to defaults.")
    except json.JSONDecodeError:
        st.warning("common_models.json is not valid JSON; falling back to defaults.")
    except ValueError as exc:
        st.warning(str(exc))
    return [DEFAULT_MODEL]


def main():
    st.set_page_config(page_title="Chat Template Inspector", layout="wide")
    inject_styles()
    st.title("Tokenizer Chat Template Inspector")
    st.write("Visualize `tokenizer.apply_chat_template` outputs with BOS/EOS highlighting.")

    common_models = load_common_models()
    default_index = common_models.index(DEFAULT_MODEL) if DEFAULT_MODEL in common_models else 0

    with st.sidebar:
        st.header("Model Settings")
        selected_common_model = st.selectbox(
            "Common models",
            options=common_models,
            index=default_index,
        )
        model_name = st.text_input("Model name", value=selected_common_model)
        add_generation_prompt = st.checkbox("add_generation_prompt", value=True)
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
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, use_fast=use_fast
        )
        ids = tokenize_messages(
            messages, tokenizer, add_generation_prompt=add_generation_prompt
        )
        chat_info = inspect_chat(
            ids,
            tokenizer,
            messages=messages,
            add_generation_prompt=add_generation_prompt,
        )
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
    with st.expander(f"Show {len(chat_info['tokens'])} tokens", expanded=False):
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