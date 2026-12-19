# AI Agent

A small AI agent built from scratch: a language model I trained myself in
pure numpy (no ML libraries, no model APIs), wrapped in an agent that answers
questions, does the maths and does a web search when it needs to.

The model is tiny (3.4 MB, 856K parameters, runs on 8 GB of RAM) and its own
writing is still rough — so the agent leans on its toolbox: exact arithmetic,
key-free web search and lookups in its own training corpus. No API keys, no
accounts, no config. It runs with an 8000-token context window and replies are
capped at 100 tokens per message.

## Quick start

```bash
pip install -e .
ai-agent
```

Type a question, get an answer. `exit` quits.

- `what is 12 times 12?` → `12 * 12 = 144`
- `who won the most recent super bowl?` → searches the web, returns the facts

## How it answers

1. Math is computed exactly (safe AST evaluation, word operators too)
2. Questions trigger a web search; results are cleaned and the most
   relevant sentences are returned
3. If the web is down, it falls back to sentences from its 31 MB training
   corpus
4. Anything the tiny model writes itself is checked against a dictionary —
   gibberish never reaches you

## Let other apps (or AIs) chat with it

```bash
ai-api keygen   # creates the agent's own API key
ai-api start    # API runs until Ctrl-C
agent-ask "who wrote Hamlet?"   # send it one message
```

Any AI with terminal access can simply issue a command of the form `agent-ask "<question>"` to the model.
The key lives in `.api_key` (git-ignored, owner-only permissions) — rotate
at any time with `ai-api keygen`. The server is localhost only.

## The model

`src/ai_agent/local_model/` is a character-level transformer written from raw
maths: own tokeniser, attention, LayerNorm, GELU, backward passes
(gradient-checked), Adam optimiser, training loop. Trained in four stages on
a 25 MB corpus (dictionary, Wikipedia, Simple Wikipedia, web text), ~5,000
steps so far. Still learning — to continue on your machine:

```bash
./scripts/train_stage4.sh 1000 25000
```

Checkpoints are split files under `checkpoints/`, all far below GitHub's
100 MB limit.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Layout

```
src/ai_agent/
  cli.py          the chat REPL
  local_agent.py  the answer pipeline
  calculator.py   exact arithmetic
  knowledge.py    corpus lookups + coherence checks
  web.py          key-free DuckDuckGo search
  api.py          authenticated API server
  client.py       one-shot API client
  local_model/    the from-scratch transformer, tokeniser, trainer
```
