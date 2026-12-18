import json
import unittest
from unittest.mock import patch

from ai_agent.local_agent import LocalSearchAgent, SEARCH_RE


class FakeModel:
    config = type("C", (), {"context": 256})()
    params = {"emb": None}


class FakeTokenizer:
    def encode(self, text):
        return [0] * 10

    def decode(self, ids):
        return "text"


class LocalSearchAgentTest(unittest.TestCase):
    def test_regex_finds_queries(self):
        self.assertEqual(
            SEARCH_RE.search("let me check [SEARCH: paris population]").group(1),
            "paris population")

    def test_direct_answer_without_search(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_generate", return_value="42"):
            self.assertEqual(agent.run("what is 6x7"), "42")

    def test_search_round_flow(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        replies = iter(["[SEARCH: france population]", "France has 68 million people."])
        with patch.object(agent, "_generate", side_effect=lambda c: next(replies)), \
             patch("ai_agent.local_agent.web_search",
                   return_value=json.dumps({"results": [
                       {"title": "France", "url": "https://x.test/f"}]})), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps({"text": "68 million", "url": "u"})):
            out = agent.run("france population")
        self.assertIn("68 million", out)

    def test_search_failure_returns_gracefully(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer(), max_rounds=1)
        with patch.object(agent, "_generate", return_value="[SEARCH: x]"), \
             patch("ai_agent.local_agent.web_search",
                   side_effect=RuntimeError("down")):
            out = agent.run("anything")
        self.assertIn("search failed", out)


if __name__ == "__main__":
    unittest.main()
