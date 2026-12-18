# AI Agent

A from-scratch AI project in Python: a **local language model trained from
scratch** (numpy only — no ML frameworks, no external model APIs) plus an
agent layer with text, image, and video generation tools.

## The from-scratch model

`src/ai_agent/local_model/` is a character-level transformer written from raw
math: own tokenizer, own attention/LayerNorm/GELU forward and backward passes
(numerically gradient-checked), own Adam optimizer and training loop. It was
trained in this repository on `corpus/corpus.txt` (~2100 steps, final loss
~0.55); the trained weights live in `checkpoints/` as split files
(`model.part000` + `model.json`, well under GitHub's 100 MB file limit) and
run comfortably in 8 GB of RAM (actual use: a few hundred MB).

Generate text with the trained model:

```bash
PYTHONPATH=src python -m ai_agent.local_model.generate \
    --prompt "The morning" --chars 300 --temperature 0.7
```

Retrain it yourself (resumable):

```bash
PYTHONPATH=src python -m ai_agent.local_model.train \
    --corpus corpus/corpus.txt --out checkpoints/model --steps 900
# continue training with --init-from checkpoints/model
```

Scale up with `--d-model`, `--layers`, `--heads`, `--context` — the same code
trains bigger models on your own machine. It is a toy-scale model: it
produces English-like text, not GPT-class output.

## The agent layer

## How it works

1. The agent sends the conversation (plus a list of tool schemas) to an
   OpenAI-compatible `/chat/completions` endpoint.
2. When the model asks for a tool, the agent dispatches it, appends the result
   as a `tool` message, and calls the model again.
3. The loop repeats until the model produces a final answer (bounded by
   `max_iterations`).

## Built-in tools

| Tool             | What it does                                                          |
| ---------------- | --------------------------------------------------------------------- |
| `generate_text`  | Standalone text generation with a dedicated model call                |
| `generate_image` | Text-to-image via `/images/generations`, returns a URL                |
| `generate_video` | Text-to-video via an async job (`POST` + `GET` polling), returns a URL |

## Requirements

- Python 3.10+
- An OpenAI-compatible API endpoint and key (e.g. Mistral AI)

## Setup

1. Get an API key from your provider (e.g. [Mistral AI](https://console.mistral.ai/api-keys))
2. Create your config file — it is loaded automatically, no exports needed:

```bash
pip install -e .
cp .env.example .env   # then paste your key into AGENT_API_KEY
```

Configuration is read from a `.env` file in the project root (or the working
directory), falling back to real environment variables. `.env` is gitignored
and must never be committed:

| Variable             | Default                          | Purpose            |
| -------------------- | -------------------------------- | ------------------ |
| `AGENT_BASE_URL`     | `https://api.mistral.ai/v1`      | API base URL       |
| `AGENT_API_KEY`      | (required)                       | API key            |
| `AGENT_MODEL`        | `mistral-large-latest`           | Chat model         |
| `AGENT_IMAGE_MODEL`  | `mistral-image-latest`           | Image model        |
| `AGENT_VIDEO_MODEL`  | `mistral-video-latest`           | Video model        |

## Usage

```bash
ai-agent
```

Or from Python:

```python
from ai_agent import build_agent_from_env

agent = build_agent_from_env()
print(agent.run("Write a haiku about the sea, then make an image of it"))
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
src/ai_agent/
  core.py     agent loop (tool calling + history)
  llm.py      OpenAI-compatible chat client
  media.py    image and video generation clients
  tools.py    tool registry and built-in tools
  factory.py  wiring from environment variables
  cli.py      interactive REPL
```
