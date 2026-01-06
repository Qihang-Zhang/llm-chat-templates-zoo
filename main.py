from transformers import AutoTokenizer

model_name = "meta-llama/Meta-Llama-3-8B"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)

# prepare the model input
prompt = "Give me a short introduction to large language model."
response = "Large language models (LLMs) are advanced AI systems designed to understand and generate human-like text based on vast amounts of data. They are used in various applications, including chatbots, content creation, and language translation."

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": response},
    {"role": "user", "content": "Can you explain it in one sentence?"}
]

tokens = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    add_special_tokens=False,
)

print(tokens)
text = tokenizer.decode(tokens)
print(text)
# model_inputs = tokenizer([text], return_tensors="pt")
