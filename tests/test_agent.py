import json
import unittest
from unittest.mock import patch

from ai_agent.core import Agent
from ai_agent.llm import LLMClient, LLMError
from ai_agent.media import ImageClient, MediaError, VideoClient
from ai_agent.tools import Tool, ToolRegistry, build_default_tools


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, temperature=0.7):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.replies.pop(0)


def _tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ToolRegistryTest(unittest.TestCase):
    def test_dispatch_returns_result(self):
        registry = ToolRegistry()
        registry.register(Tool(
            name="echo",
            description="echo",
            parameters={"type": "object", "properties": {}},
            fn=lambda: "hello",
        ))
        self.assertEqual(registry.dispatch("echo", "{}"), "hello")

    def test_dispatch_serializes_non_string_results(self):
        registry = ToolRegistry()
        registry.register(Tool(
            name="nums",
            description="nums",
            parameters={"type": "object", "properties": {}},
            fn=lambda: [1, 2, 3],
        ))
        self.assertEqual(registry.dispatch("nums", ""), json.dumps([1, 2, 3]))

    def test_dispatch_unknown_tool_reports_error(self):
        registry = ToolRegistry()
        self.assertIn("unknown tool", registry.dispatch("nope", "{}"))

    def test_dispatch_catches_exceptions(self):
        registry = ToolRegistry()
        registry.register(Tool(
            name="boom",
            description="boom",
            parameters={"type": "object", "properties": {}},
            fn=lambda: 1 / 0,
        ))
        self.assertIn("boom failed", registry.dispatch("boom", "{}"))

    def test_dispatch_rejects_bad_arguments(self):
        registry = ToolRegistry()
        registry.register(Tool(
            name="echo",
            description="echo",
            parameters={"type": "object", "properties": {}},
            fn=lambda: "ok",
        ))
        self.assertIn("invalid arguments", registry.dispatch("echo", "{not json"))

    def test_duplicate_registration_rejected(self):
        registry = ToolRegistry()
        tool = Tool("t", "t", {"type": "object", "properties": {}}, lambda: "x")
        registry.register(tool)
        with self.assertRaises(ValueError):
            registry.register(tool)

    def test_schemas_match_openai_shape(self):
        registry = ToolRegistry()
        registry.register(Tool(
            name="t",
            description="d",
            parameters={"type": "object", "properties": {}},
            fn=lambda: "x",
        ))
        schema = registry.schemas()[0]
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "t")


class AgentTest(unittest.TestCase):
    def test_plain_reply_without_tools(self):
        llm = FakeLLM([{"role": "assistant", "content": "hi there"}])
        agent = Agent(llm, ToolRegistry())
        self.assertEqual(agent.run("hello"), "hi there")

    def test_tool_loop_completes_and_records_history(self):
        llm = FakeLLM([
            {"role": "assistant", "content": None, "tool_calls": [
                _tool_call("1", "shout", {"text": "go"}),
            ]},
            {"role": "assistant", "content": "done: GO"},
        ])
        registry = ToolRegistry()
        registry.register(Tool(
            name="shout",
            description="shout",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
            fn=lambda text: text.upper(),
        ))
        agent = Agent(llm, registry)
        self.assertEqual(agent.run("shout go"), "done: GO")
        self.assertEqual(len(agent.history), 2)
        tool_message = llm.calls[0]["messages"]
        self.assertEqual(tool_message[-1]["role"], "user")

    def test_max_iterations_exceeded(self):
        looping = {"role": "assistant", "content": None, "tool_calls": [
            _tool_call("1", "noop", {}),
        ]}
        llm = FakeLLM([looping] * 3)
        registry = ToolRegistry()
        registry.register(Tool(
            name="noop",
            description="noop",
            parameters={"type": "object", "properties": {}},
            fn=lambda: "ok",
        ))
        agent = Agent(llm, registry, max_iterations=3)
        with self.assertRaises(RuntimeError):
            agent.run("loop")

    def test_default_tools_registered(self):
        llm = FakeLLM([])
        registry = build_default_tools(llm)
        names = {schema["function"]["name"] for schema in registry.schemas()}
        self.assertEqual(names, {"generate_text", "web_search", "fetch_url"})

    def test_media_tools_registered_when_clients_given(self):
        llm = FakeLLM([])
        registry = build_default_tools(llm, ImageClient("http://x", "k", "m"),
                                       VideoClient("http://x", "k", "m"))
        names = {schema["function"]["name"] for schema in registry.schemas()}
        self.assertEqual(names, {"generate_text", "generate_image",
                                 "generate_video", "web_search", "fetch_url"})


class WebToolsTest(unittest.TestCase):
    def _fake_urlopen(self, body):
        import contextlib

        @contextlib.contextmanager
        def fake(request, timeout=None):
            yield _FakeResponse(body)

        return fake

    def test_web_search_parses_results(self):
        from ai_agent.web import web_search
        page = ('<a class="result-link" href="//duckduckgo.com/l/?uddg='
                'https%3A%2F%2Fexample.com%2Fa&amp;rut=xyz">Result One</a>'
                '<a class="result-link" href="https://example.com/b">Two</a>')
        with patch("ai_agent.web.urllib.request.urlopen",
                   self._fake_urlopen(page)):
            out = json.loads(web_search("test"))
        self.assertEqual(len(out["results"]), 2)
        self.assertEqual(out["results"][0]["url"], "https://example.com/a")
        self.assertEqual(out["results"][0]["title"], "Result One")

    def test_web_search_rejects_empty_query(self):
        from ai_agent.web import web_search
        self.assertIn("error", json.loads(web_search("  ")))

    def test_web_search_falls_back_to_wikipedia_when_ddg_empty(self):
        from ai_agent.web import web_search
        with patch("ai_agent.web.urllib.request.urlopen",
                   self._fake_urlopen("<html><body>no links</body></html>")):
            with patch("ai_agent.web.wiki_search",
                       return_value=json.dumps({"results": [
                           {"title": "Everest",
                            "url": "https://en.wikipedia.org/wiki/Everest"}]})):
                out = json.loads(web_search("tallest mountain"))
        self.assertEqual(out["results"][0]["title"], "Everest")

    def test_wiki_search_parses_opensearch(self):
        from ai_agent.web import wiki_search
        api_page = ('["mount", ["Mount Everest"], ["", ""], '
                    '["https://en.wikipedia.org/wiki/Mount_Everest"]]')
        with patch("ai_agent.web.urllib.request.urlopen",
                   self._fake_urlopen(api_page)):
            out = json.loads(wiki_search("mount"))
        self.assertEqual(out["results"][0]["url"],
                         "https://en.wikipedia.org/wiki/Mount_Everest")

    def test_wikidata_search_renders_structured_facts(self):
        from ai_agent.web import wikidata_search
        search_response = {"search": [
            {"id": "Q513", "label": "Mount Everest",
             "description": "Earth's highest mountain"}]}
        elevation_claim = {"mainsnak": {
            "snaktype": "value",
            "datavalue": {"value": {
                "amount": "+8848.86",
                "unit": "http://www.wikidata.org/entity/Q11573"}}}}
        country_claim = {"mainsnak": {
            "snaktype": "value",
            "datavalue": {"value": {
                "entityType": "item", "id": "Q837"}}}}
        claims_response = {"entities": {"Q513": {"claims": {
            "P2044": [elevation_claim],
            "P17": [country_claim]}}}}
        labels_response = {"entities": {"Q837": {"labels": {
            "en": {"value": "Nepal"}}}}}
        with patch("ai_agent.web._wd_api", side_effect=[
                search_response, claims_response, labels_response]):
            out = json.loads(wikidata_search("Mount Everest"))
        result = out["results"][0]
        self.assertEqual(result["title"], "Mount Everest")
        self.assertIn("8848.86 metre", result["text"])
        self.assertIn("Nepal", result["text"])
        self.assertNotIn("(value", result["text"])

    def test_wikidata_search_rejects_empty_query(self):
        from ai_agent.web import wikidata_search
        self.assertEqual(json.loads(wikidata_search("  "))["results"], [])

    def test_fetch_url_extracts_text(self):
        from ai_agent.web import fetch_url
        page = "<html><body><h1>Hi</h1><script>bad()</script><p>Hello world</p></body></html>"
        with patch("ai_agent.web.urllib.request.urlopen",
                   self._fake_urlopen(page)):
            out = json.loads(fetch_url("https://example.com"))
        self.assertEqual(out["text"], "Hi Hello world")

    def test_fetch_url_rejects_bad_scheme(self):
        from ai_agent.web import fetch_url
        self.assertIn("error", json.loads(fetch_url("ftp://example.com")))


class _FakeResponse:
    def __init__(self, body):
        self._body = body.encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class LLMClientTest(unittest.TestCase):
    def _client(self):
        return LLMClient("http://llm.test/v1", "secret", "test-model")

    def test_chat_parses_response(self):
        response = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        with patch("ai_agent.llm.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = \
                json.dumps(response).encode()
            message = self._client().chat([{"role": "user", "content": "hi"}])
        self.assertEqual(message["content"], "ok")

    def test_chat_wraps_http_errors(self):
        import urllib.error
        with patch("ai_agent.llm.urllib.request.urlopen") as urlopen:
            urlopen.side_effect = urllib.error.HTTPError(
                "url", 500, "boom", None, None
            )
            with self.assertRaises(LLMError):
                self._client().chat([{"role": "user", "content": "hi"}])

    def test_chat_wraps_url_errors(self):
        import urllib.error
        with patch("ai_agent.llm.urllib.request.urlopen") as urlopen:
            urlopen.side_effect = urllib.error.URLError("refused")
            with self.assertRaises(LLMError):
                self._client().chat([{"role": "user", "content": "hi"}])


class MediaClientTest(unittest.TestCase):
    def test_image_generate_returns_url(self):
        client = ImageClient("http://media.test/v1", "secret", "img-model")
        response = {"data": [{"url": "http://cdn.test/img.png"}]}
        with patch("ai_agent.media.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = \
                json.dumps(response).encode()
            self.assertEqual(client.generate("a cat"), "http://cdn.test/img.png")

    def test_image_generate_prefers_b64_when_no_url(self):
        client = ImageClient("http://media.test/v1", "secret", "img-model")
        response = {"data": [{"b64_json": "AAAA"}]}
        with patch("ai_agent.media.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = \
                json.dumps(response).encode()
            self.assertEqual(client.generate("a cat"), "AAAA")

    def test_video_generate_polls_until_complete(self):
        client = VideoClient(
            "http://media.test/v1", "secret", "vid-model",
            poll_interval=0.0, max_wait=1.0,
        )
        responses = [
            {"id": "job1", "status": "queued"},
            {"status": "completed", "url": "http://cdn.test/clip.mp4"},
        ]

        def fake_urlopen(request, timeout=None):
            payload = responses.pop(0)

            class Ctx:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return json.dumps(payload).encode()

            return Ctx()

        with patch("ai_agent.media.urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertEqual(client.generate("a sunset"), "http://cdn.test/clip.mp4")

    def test_video_generate_raises_on_failure(self):
        client = VideoClient(
            "http://media.test/v1", "secret", "vid-model",
            poll_interval=0.0, max_wait=1.0,
        )
        responses = [
            {"id": "job1", "status": "queued"},
            {"status": "failed", "error": "bad prompt"},
        ]

        def fake_urlopen(request, timeout=None):
            payload = responses.pop(0)

            class Ctx:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return json.dumps(payload).encode()

            return Ctx()

        with patch("ai_agent.media.urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(MediaError):
                client.generate("a sunset")


if __name__ == "__main__":
    unittest.main()
