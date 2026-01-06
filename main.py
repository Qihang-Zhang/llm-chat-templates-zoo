from transformers import AutoTokenizer

model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
eos_token = tokenizer.eos_token
bos_token = tokenizer.bos_token
print(f"eos_token: {eos_token}, bos_token: {bos_token}")

# prepare the model input
prompt = "Give me a short introduction to large language model."
response = "Large language models (LLMs) are advanced AI systems designed to understand and generate human-like text based on vast amounts of data. They are used in various applications, including chatbots, content creation, and language translation."

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": response},
    {"role": "user", "content": "Can you explain it in one sentence?"}
]

ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    add_special_tokens=False,
)

tokens = []
for idx in ids:
    token = tokenizer.decode([idx])
    tokens.append(token)

text_tokens = "".join(tokens)

text = tokenizer.decode(
    ids,
    skip_special_tokens=False,
    clean_up_tokenization_spaces=False)

print(repr(text))

if text == text_tokens:
    pass
else:
    print("----Mismatch between decoded text and reconstructed text from tokens----")
    print(text_tokens)
