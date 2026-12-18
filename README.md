# AI Agent

A from-scratch LLM agent in pure Python (standard library only, zero dependencies).
It runs a tool-calling agent loop and ships with tools for generating **text**,
**images**, and **videos**.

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
