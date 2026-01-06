from typing import Dict, List

from jsonargparse import CLI
from transformers import AutoTokenizer
from utils import *


def main(model_name: str, messages: List[Dict[str, str]]):

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    ids = tokenize_messages(messages, tokenizer)

    show_text(ids, tokenizer)


if __name__ == "__main__":

    CLI(
        main,
        default_config_files=[
            "configs/default_model.yaml",
            "configs/default_messages.yaml",
        ],
    )
