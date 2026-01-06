from transformers import AutoTokenizer
from utils import *

model_name = "meta-llama/Meta-Llama-3-8B-Instruct"


# prepare the model input
prompt = "Give me a short introduction to large language model."
response = "Large language models (LLMs) are advanced AI systems designed to understand and generate human-like text based on vast amounts of data. They are used in various applications, including chatbots, content creation, and language translation."

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": response},
    {"role": "user", "content": "Can you explain it in one sentence?"}
]

tokenizer = AutoTokenizer.from_pretrained(model_name)

ids = tokenize_messages(messages, tokenizer)

show_text(ids, tokenizer)