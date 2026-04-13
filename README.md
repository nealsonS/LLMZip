# LLM Text Compressor
(CSCI 566) LLM Text Compressor CLI tool using Predictions as an encoding

Implementation and evaluation of paper <a ref="https://arxiv.org/abs/2306.04050">LLMZip paper</a>

Project completed with two people:
- Divyajyoti Panda
- Darsh Shah

There is both:
- a Final Presentation comparing different LLMs performance
- a Final Paper in the form of a research paper comparing different LLMs performance

# Setup
- Install `uv` from <a href="https://docs.astral.sh/uv/getting-started/installation/">uv installation page</a>
  - `curl -LsSf https://astral.sh/uv/install.sh | sh` for linux/macOs
- Run `uv pip install -r pyproject.toml`
- Then run `source .venv/bin/activate` 

## Environment Variables
- HF_TOKEN: Put your Huggingface Token optionally for downloading larger models

# Usage
- Run `python -m llmzip` with flags

## Flags and Options
```
-h | --help: show options

-x | --extract: flag/boolean to extract file
-c | --compress: flag/boolean to compress file

-f | --file: path of file to compress (usually .txt files)
-l | --llm: name of llm to perform compression with
  > note that this pulls from `Huggingface`, so input a llm name that matches a HF LLM
-o | --output: path of output file (usually .bin file)

-r | --results: flag/boolean to show compression ratios (TODO)
-t | --time: flag/boolean to show compression/decompression times (TODO)
```
## Example Command
- Compress: `python -m llmzip -c --file ./test.txt --llm gpt2 -o compressed.bin`
- Extract: `python -m llmzip -x --file ./compressed.bin --llm gpt2 -o decompressed.txt`

# Files in the Repository
- `src`: the source code
- `public`: screenshots and images
- `Paper.pdf`: research paper on methodology, results, and conclusions
- `Presentation.pdf`: final presentation for the class

# Workflow Design
![Workflow Design](./public/workflow_diagram.png)