import os

from .core import Agent
from .llm import LLMClient
from .media import ImageClient, VideoClient
from .tools import build_default_tools


def build_agent_from_env():
    base_url = os.environ.get("AGENT_BASE_URL", "https://api.mistral.ai/v1")
    api_key = os.environ.get("AGENT_API_KEY", "")
    model = os.environ.get("AGENT_MODEL", "mistral-large-latest")
    image_model = os.environ.get("AGENT_IMAGE_MODEL", "mistral-image-latest")
    video_model = os.environ.get("AGENT_VIDEO_MODEL", "mistral-video-latest")

    llm = LLMClient(base_url, api_key, model)
    image_client = ImageClient(base_url, api_key, image_model)
    video_client = VideoClient(base_url, api_key, video_model)
    registry = build_default_tools(llm, image_client, video_client)
    return Agent(llm, registry)
