# AI Agent

A from-scratch AI project in Python: a **local language model trained from
scratch** (pure numpy — no ML frameworks, no external model APIs for its core)
plus an agent layer that answers questions, computes arithmetic, searches the
web, and can be queried by other apps through an authenticated API.

## The from-scratch model

`src/ai_agent/local_model/` is a character-level transformer written from raw
math: own tokenizer, own attention/LayerNorm/GELU forward and backward passes
(numerically gradient-checked), own Adam optimizer and training loop.

**The shipped model** (`checkpoints/model_v2.*`, 3.4 MB, 856K parameters,
float32, 512-token context window, runs in well under 8 GB of RAM) was trained
from scratch in four stages, exactly as configured in the repo:

1. **Stage 1 — self corpus** (`corpus/corpus.txt`, original prose)
2. **Stage 2 — web corpus** (`corpus/web_corpus.txt`, ~840 KB fetched from
   Wikipedia during training)
3. **Stage 3 — both combined** (`corpus/combined_corpus.txt`), lower
   learning rate
4. **Stage 4 — the big mix** (`corpus/stage4_corpus.txt`, ~25 MB: an English
   dictionary word list, a bulk Wikipedia pull across 20 topic areas, the
   Simple Wikipedia dump, and the normal training corpus), then a 512-token
   context adaptation pass

Each stage resumed the previous stage's weights (~5,000 training steps so
far). Checkpoints are saved as split files (`model_v2.part000` +
`model_v2.json`), each far below GitHub's 100 MB file limit.

Generate text with the trained model:

```bash
PYTHONPATH=src python -m ai_agent.local_model.generate \
    --checkpoint checkpoints/model_v2 --prompt "The Solar System" \
    --chars 64 --temperature 0.65
```

Continue training it on your own machine (it keeps improving with more
steps — the shipped model has ~5,000 steps and is still learning):

```bash
./scripts/train_stage4.sh 1000 25000
```

or directly:

```bash
PYTHONPATH=src python -m ai_agent.local_model.train \
    --corpus corpus/stage4_corpus.txt --out checkpoints/model_v2 \
    --steps 1000 --d-model 128 --layers 4 --heads 4 --context 512 \
    --batch-size 16 --lr 4e-4 --init-from checkpoints/model_v2
```

It is a small model: its own generated text is English-flavored but still
rough. The agent layer (below) is what makes its answers useful: the model is
consulted, but facts come from retrieval and the web.

## The agent layer

When you ask the agent a question, it works like this:

1. **Arithmetic is computed exactly** (`calculator.py`): `12 times 12`,
   `90x90`, `2+2`, `15 / 4` — symbol or word operators, chained expressions,
   safe AST evaluation.
2. **Questions search the web** (`web.py`, key-free DuckDuckGo): results are
   fetched, cleaned of navigation/ads/boilerplate, and the sentences most
   relevant to your question are returned.
3. **Offline fallback to its own knowledge** (`knowledge.py`): if the web is
   unreachable, the agent retrieves relevant sentences from its 31 MB of
   training corpora.
4. **Coherence gate**: model-generated text is checked against a 370k-word
   dictionary; incoherent output never reaches you.

Replies are capped at 64 tokens (characters — the tokenizer is
character-level) per message.

## Run it

Requirements: Python 3.10+ (numpy is installed automatically). No API key, no
accounts, no configuration.

```bash
pip install -e .
ai-agent
```

Type questions; `exit` quits. The agent searches the web **through your
machine's network connection** when a question needs current facts.

## Chat with the agent over an API (with its own API key)

Give other apps — or other AI assistants with terminal access — access to
your agent through an authenticated local API:

```bash
ai-api keygen   # one-time: creates a key in .api_key (git-ignored, owner-only permissions)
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

Or with the bundled client (reads the key for you):

```bash
agent-ask "what is 12 times 12?"
agent-ask "who wrote Hamlet?" --url http://127.0.0.1:8000/chat
```

Any AI assistant or script with terminal access can therefore talk to your
model by running `agent-ask "<question>"` — the answer is printed to stdout.

The server binds to `127.0.0.1` only. In GitHub Codespaces, forward port
8000 from the Ports panel and keep it **Private** so only you can reach it.
You can also set the key via the `AGENT_API_KEY` environment variable or a
Codespaces secret instead of the `.api_key` file.

## Optional hosted-API extras

The core (local model + web search + API server) needs no external services.
A hosted-API agent (`build_agent_from_env()`) with text, image, and video
generation tools remains available as an optional extra for an
OpenAI-compatible endpoint. It reads a `.env` file (git-ignored — see
`.env.example`) with `AGENT_BASE_URL`, `AGENT_API_KEY`, `AGENT_MODEL`,
`AGENT_IMAGE_MODEL`, and `AGENT_VIDEO_MODEL`. It is not needed for the CLI.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
src/ai_agent/
  cli.py            interactive REPL (ai-agent)
  local_agent.py    answer pipeline: calculator -> web -> corpora -> model
  calculator.py     safe arithmetic evaluation
  knowledge.py      local corpus retrieval + coherence checks
  web.py            key-free DuckDuckGo search and page extraction
  api.py            authenticated HTTP API server (ai-api)
  client.py         one-shot API client (agent-ask)
  core.py           generic tool-calling agent loop
  llm.py            OpenAI-compatible chat client
  media.py          image and video generation clients
  tools.py          tool registry and built-in tools
  factory.py        wiring from environment variables
  local_model/      the from-scratch transformer, tokenizer, trainer
```
