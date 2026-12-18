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
    --steps 1000 --d-model 128 --layers 4 --heads 4 --context 512 \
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

## Setup

1. Get an API key from your provider (e.g. [Mistral AI](https://console.mistral.ai/api-keys))
2. Create your config file — it is loaded automatically, no exports needed:

```bash
pip install -e .
cp .env.example .env   # then paste your key into AGENT_API_KEY
```

Configuration is read from a `.env` file in the project root (or the working
directory), falling back to real environment variables — used only by the
optional hosted-API extras. `.env` is gitignored and must never be committed:

| Variable             | Default                          | Purpose            |
| -------------------- | -------------------------------- | ------------------ |
| `AGENT_BASE_URL`     | `https://api.mistral.ai/v1`      | API base URL       |
| `AGENT_API_KEY`      | (empty)                          | API key            |
| `AGENT_MODEL`        | `mistral-large-latest`           | Chat model         |
| `AGENT_IMAGE_MODEL`  | `mistral-image-latest`           | Image model        |
| `AGENT_VIDEO_MODEL`  | `mistral-video-latest`           | Video model |

## Usage

No API key, no accounts, no configuration:

```bash
ai-agent
```

The agent answers from its own trained knowledge and searches the web by
itself when it needs current facts (via the `[SEARCH:]` mechanism, running
through your machine's network).

The hosted-API agent (`build_agent_from_env()`) and the image/video tools
remain available as optional extras — see `.env.example` if you want them;
they are not needed for the CLI.

## Chat with the agent over an API (with its own API key)

Give other apps access to your agent through an authenticated local API:

```bash
ai-api keygen   # one-time: creates a key in .api_key (git-ignored)
ai-api start    # activates the API until you press Ctrl-C
ai-api key      # shows the current key
ai-api keygen   # rotate: invalidates the old key
```

While `ai-api start` is running, anything with the key can chat with your
model:

```bash
curl -X POST http://127.0.0.1:8000/chat \
     -H "X-API-Key: <your key>" \
     -d '{"message": "what is 12 times 12?"}'
```

The server binds to `127.0.0.1` only. In GitHub Codespaces, forward port
8000 from the Ports panel and keep it **Private** so only you can reach it.
You can also set the key via the `AGENT_API_KEY` environment variable or a
Codespaces secret instead of the `.api_key` file.

While the server runs, one command sends it a message (uses the same key):

```bash
agent-ask "what is 12 times 12?"
agent-ask "who wrote Hamlet?" --url http://127.0.0.1:8000/chat
```

Any AI assistant or script with terminal access can therefore talk to your
model by running `agent-ask "<question>"` — the answer is printed to stdout.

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
