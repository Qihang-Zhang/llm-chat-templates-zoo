# LLM Chat Templates Zoo

A visual inspection tool for exploring and debugging chat templates in Large Language Model (LLM) tokenizers. This project provides both a web-based Streamlit interface and a command-line tool to help you understand how different tokenizers format chat conversations.

## Features

- 🔍 **Visual Token Inspection**: See exactly how your messages are tokenized with BOS/EOS token highlighting
- 🎨 **Role-based Highlighting**: Different colors for system, user, and assistant messages
- 📊 **Detailed Metadata**: View token IDs, special tokens, and sequence lengths
- 🔄 **Interactive Testing**: Easily modify messages and model configurations
- 🖥️ **Dual Interfaces**: Choose between a web UI or command-line interface

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management. If you don't have `uv` installed:

```bash
# Install uv (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install uv (Windows)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then clone and set up the project:

```bash
git clone https://github.com/Qihang-Zhang/llm-chat-templates-zoo.git
cd llm-chat-templates-zoo
```

Dependencies will be automatically installed when you run the application.

## Usage

### Web Interface (Streamlit)

Launch the interactive web application:

```bash
uv run streamlit run app.py
```

This will open a browser window where you can:
1. Enter a model name (e.g., `meta-llama/Meta-Llama-3-8B-Instruct`)
2. Configure your chat messages in JSON format
3. Click "Inspect" to visualize the tokenization

### Command-Line Interface

For quick inspections without the web UI:

```bash
uv run python main.py --model_name meta-llama/Meta-Llama-3-8B-Instruct
```

Or with custom messages:

```bash
uv run python main.py \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --messages '[{"role": "user", "content": "Hello!"}]'
```

## Configuration

Default configurations are stored in the `configs/` directory:

- `configs/default.yaml`: Default model and message settings
- `configs/html_config.md`: Styling configuration for the web UI

You can modify these files or provide your own configuration files.

## Example

Here's an example of the messages format:

```json
[
  {
    "role": "system",
    "content": "You are a helpful assistant."
  },
  {
    "role": "user",
    "content": "Give me a short introduction to large language model."
  },
  {
    "role": "assistant",
    "content": "Large language models (LLMs) are advanced AI systems..."
  },
  {
    "role": "user",
    "content": "Can you explain it in one sentence?"
  }
]
```

## Preview

![Screenshot of the Chat Template Inspector](./assets/fig1.png)

## Requirements

- Python >= 3.13
- Dependencies (automatically managed by `uv`):
  - transformers
  - streamlit
  - torch
  - jsonargparse
  - jinja2

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## Author

Qihang Zhang