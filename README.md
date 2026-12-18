# AI Agent

A from-scratch AI project in Python: a **local language model trained from
scratch** (numpy only — no ML frameworks, no external model APIs) plus an
agent layer with text, image, and video generation tools.

## The from-scratch model

`src/ai_agent/local_model/` is a character-level transformer written from raw
math: own tokenizer, own attention/LayerNorm/GELU forward and backward passes
(numerically gradient-checked), own Adam optimizer and training loop.

**The shipped model** (`checkpoints/model_v2.*`, 3.4 MB, 856K parameters,
float32, runs in well under 8 GB of RAM) was trained from scratch in three
stages, exactly as configured in the repo:

1. **Stage 1 — self corpus** (`corpus/corpus.txt`, original prose)
2. **Stage 2 — web corpus** (`corpus/web_corpus.txt`, ~840 KB fetched from
   Wikipedia during training)
3. **Stage 3 — both combined** (`corpus/combined_corpus.txt`), lower
   learning rate
4. **Stage 4 — the big mix** (`corpus/stage4_corpus.txt`, ~25 MB: an English
   dictionary word list, a bulk Wikipedia pull across 20 topic areas, the
   Simple Wikipedia dump, and the normal training corpus). Resumable with
   one command — 25k steps at 1 KB of text per step ≈ one pass over the
   corpus:

```bash
./scripts/train_stage4.sh 300 25000
```

Each stage resumed the previous stage's weights. Checkpoints are saved as
split files (`model_v2.part000` + `model_v2.json`), each far below GitHub's
100 MB file limit.

Generate text with the trained model:

```bash
PYTHONPATH=src python -m ai_agent.local_model.generate \
    --checkpoint checkpoints/model_v2 --prompt "The Solar System" \
    --chars 300 --temperature 0.65
```

Continue training it on your own machine (it keeps improving with more
steps — the shipped model has ~2,700 steps and is still learning):

```bash
PYTHONPATH=src python -m ai_agent.local_model.train \
    --corpus corpus/combined_corpus.txt --out checkpoints/model_v2 \
    --steps 1000 --d-model 128 --layers 4 --heads 4 --context 64 \
    --batch-size 16 --lr 4e-4 --init-from checkpoints/model_v2
```

It is a small model: it produces English-like text with the flavor of its
corpora — it does not reason or answer factual questions reliably.

## The agent layer

The agent (see below) has `web_search` and `fetch_url` tools built on
key-free DuckDuckGo: when you run the agent on your computer, it searches
the web and reads pages **through your machine's network connection**.## How it works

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

## Add your API key

Put your key in the `.env` file — it is gitignored, so it stays on your
machine and never enters the repository.

1. Get a key: Groq → https://console.groq.com/keys
2. Create your config and paste the key after `AGENT_API_KEY=`:

```bash
cp .env.example .env
nano .env        # or any editor — set this line:
#   AGENT_PROVIDER=groq
#   AGENT_MODEL=openai/gpt-oss-20b
#   AGENT_API_KEY=gsk_...your key here...
```

Or as a one-liner (replaces `<PASTE_YOUR_KEY_HERE>` with your key):

```bash
cp .env.example .env
sed -i 's/AGENT_API_KEY=.*/AGENT_API_KEY=<PASTE_YOUR_KEY_HERE>/' .env
```

Never commit `.env` or paste your key into chat, issues, or pull requests.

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
| `AGENT_PROVIDER`     | `mistral` (`groq`, `openai`)     | Provider preset    |
| `AGENT_BASE_URL`     | per provider                     | API base URL       |
| `AGENT_API_KEY`      | (required)                       | API key            |
| `AGENT_MODEL`        | `mistral-large-latest`           | Chat model         |
| `AGENT_IMAGE_MODEL`  | `mistral-image-latest`           | Image model        |
| `AGENT_VIDEO_MODEL`  | `mistral-video-latest`           | Video model        |

Groq example (`openai/gpt-oss-20b`): set `AGENT_PROVIDER=groq`,
`AGENT_MODEL=openai/gpt-oss-20b` — the tool-calling agent loop and web search
work out of the box with any OpenAI-compatible provider.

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
