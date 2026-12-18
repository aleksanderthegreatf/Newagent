import os
from pathlib import Path

from .core import Agent
from .llm import LLMClient
from .media import ImageClient, VideoClient
from .tools import build_default_tools


def _load_env_file():
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value
        break


PROVIDERS = {
    "mistral": "https://api.mistral.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
}


def build_agent_from_env():
    _load_env_file()
    provider = os.environ.get("AGENT_PROVIDER", "").lower()
    base_url = os.environ.get(
        "AGENT_BASE_URL", PROVIDERS.get(provider, "https://api.mistral.ai/v1"))
    api_key = os.environ.get("AGENT_API_KEY", "")
    model = os.environ.get("AGENT_MODEL", "mistral-large-latest")
    image_model = os.environ.get("AGENT_IMAGE_MODEL", "mistral-image-latest")
    video_model = os.environ.get("AGENT_VIDEO_MODEL", "mistral-video-latest")

    llm = LLMClient(base_url, api_key, model)
    image_client = ImageClient(base_url, api_key, image_model)
    video_client = VideoClient(base_url, api_key, video_model)
    registry = build_default_tools(llm, image_client, video_client)
    return Agent(llm, registry)
