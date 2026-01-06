from transformers import AutoTokenizer

model_name = "Qwen/Qwen3-235B-A22B-Thinking-2507-FP8"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)

# prepare the model input
prompt = "Give me a short introduction to large language model."
response = "Large language models (LLMs) are advanced AI systems designed to understand and generate human-like text based on vast amounts of data. They are used in various applications, including chatbots, content creation, and language translation."

messages = [
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": response},
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

print(text)
model_inputs = tokenizer([text], return_tensors="pt")
