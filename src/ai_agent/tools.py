import json


class Tool:
    def __init__(self, name, description, parameters, fn):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.fn = fn

    def schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, tool):
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self):
        return [tool.schema() for tool in self._tools.values()]

    def dispatch(self, name, arguments_json):
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps({"error": f"unknown tool: {name}"})
        try:
            arguments = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"invalid arguments for {name}: {exc}"})
        try:
            result = tool.fn(**arguments)
        except Exception as exc:
            return json.dumps({"error": f"{name} failed: {exc}"})
        if not isinstance(result, str):
            result = json.dumps(result)
        return result


def build_default_tools(llm, image_client=None, video_client=None):
    registry = ToolRegistry()

    registry.register(Tool(
        name="generate_text",
        description=(
            "Generate a standalone piece of text (story, article, email, poem, "
            "translation, summary) with a dedicated model call, independent of the "
            "conversation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "What the text should contain."},
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum length of the generated text.",
                },
            },
            "required": ["prompt"],
        },
        fn=_make_generate_text(llm),
    ))

    if image_client is not None:
        registry.register(Tool(
            name="generate_image",
            description="Generate an image from a text prompt. Returns a URL to the image.",
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of the image."},
                    "size": {
                        "type": "string",
                        "description": "Image size, e.g. 1024x1024.",
                    },
                },
                "required": ["prompt"],
            },
            fn=lambda prompt, size="1024x1024": image_client.generate(prompt, size=size),
        ))

    if video_client is not None:
        registry.register(Tool(
            name="generate_video",
            description=(
                "Generate a short video from a text prompt. This is slow (minutes): "
                "it submits a job and polls until it completes. Returns a video URL."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of the video."},
                    "duration_seconds": {
                        "type": "integer",
                        "description": "Length of the clip in seconds.",
                    },
                },
                "required": ["prompt"],
            },
            fn=lambda prompt, duration_seconds=5: video_client.generate(
                prompt, duration_seconds=duration_seconds
            ),
        ))

    return registry


def _make_generate_text(llm):
    def generate_text(prompt, max_tokens=1024):
        message = llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return message.get("content") or ""

    return generate_text
