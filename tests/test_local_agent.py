import json
import unittest
from contextlib import ExitStack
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


def patch_web(results=None, error=None):
    """Stub every external source the agent consults."""
    stack = ExitStack()
    if error is not None:
        stack.enter_context(patch("ai_agent.local_agent.web_search",
                                  side_effect=RuntimeError(error)))
    else:
        stack.enter_context(patch(
            "ai_agent.local_agent.web_search",
            return_value=json.dumps({"results": [
                {"title": "France", "url": "https://x.test/f"}]})))
    stack.enter_context(patch(
        "ai_agent.local_agent.wiki_text_search",
        return_value=json.dumps({"results": []})))
    stack.enter_context(patch(
        "ai_agent.local_agent.wikidata_search",
        return_value=json.dumps({"results": []})))
    stack.enter_context(patch(
        "ai_agent.local_agent.youtube_search",
        return_value=json.dumps({"results": []})))
    stack.enter_context(patch(
        "ai_agent.local_agent.weather_search",
        return_value=json.dumps({"results": []})))
    stack.enter_context(patch(
        "ai_agent.local_agent.sports_search",
        return_value=json.dumps({"results": []})))
    return stack


class LocalSearchAgentTest(unittest.TestCase):
    def test_regex_finds_queries(self):
        self.assertEqual(
            SEARCH_RE.search("let me check [SEARCH: paris population]").group(1),
            "paris population")

    def test_symbol_arithmetic_answered_locally(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertEqual(agent.run("what is 6x7"), "6x7 = 42")

    def test_word_arithmetic_answered_locally(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertEqual(agent.run("what is 12 times 12?"), "12 * 12 = 144")

    def test_division_and_decimals(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertEqual(agent.run("15 / 4"), "15 / 4 = 3.75")

    def test_search_round_flow(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_generate",
                          return_value="[SEARCH: france population]"), \
             patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.lookup", return_value=""), \
             patch_web(), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "France has 68 million people.", "url": "u"})):
            out = agent.run("france population")
        self.assertIn("68 million", out)

    def test_question_searches_web_and_returns_facts(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.web_search",
                   return_value=json.dumps({"results": [
                       {"title": "Hamlet", "url": "https://x.test/h"}]})), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps({"text": "Hamlet was written by "
                                                    "William Shakespeare.",
                                            "url": "u"})):
            out = agent.run("who wrote Hamlet?")
        self.assertIn("William Shakespeare", out)

    def test_search_failure_falls_back_to_local_knowledge(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch_web(error="down"), \
             patch("ai_agent.local_agent.lookup",
                   return_value="Paris is the capital of France."):
            out = agent.run("what is the capital of France?")
        self.assertIn("Paris is the capital of France", out)

    def test_search_failure_without_knowledge_is_graceful(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch_web(error="down"), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("what is quantum chromodynamics?")
        self.assertNotIn("search failed", out)
        self.assertIn("don't have a reliable answer", out)

    def test_mixed_question_and_arithmetic(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.web_search",
                   return_value=json.dumps({"results": [
                       {"title": "Eiffel Tower", "url": "https://x.test/e"}]})), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "The Eiffel Tower is in Paris, France.",
                        "url": "u"})):
            out = agent.run("tell me about the Eiffel Tower and what is 9x9?")
        self.assertIn("Eiffel Tower", out)
        self.assertIn("9x9 = 81", out)

    def test_incoherent_generation_never_reaches_user(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_generate",
                          return_value="c Thind wn t t then ivorere"), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("tell me a story")
        self.assertNotIn("Thind", out)
        self.assertIn("don't have a reliable answer", out)

    def test_coherent_generation_is_kept(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_generate",
                          return_value="The sun rises in the east."), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("give me a fact about the sun")
        self.assertEqual(out, "The sun rises in the east.")

    def test_greeting(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertIn("Hi!", agent.run("hello"))

    def test_reply_cap_is_100_chars(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertEqual(agent.max_chars, 100)

    def test_weather_question_answered(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with ExitStack() as stack:
            patch_web(results=[])
            stack.enter_context(patch(
                "ai_agent.local_agent.weather_search",
                return_value=json.dumps({"results": [{
                    "title": "Weather in London, United Kingdom",
                    "text": "Weather in London, United Kingdom: "
                            "11.2\u00b0C, light rain, wind 13 km/h"}]})))
            answer = agent.run("What is the weather in London today?")
        self.assertIn("Weather in London", answer)
        self.assertIn("11.2", answer)

    def test_sports_question_answered(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with ExitStack() as stack:
            patch_web(results=[])
            stack.enter_context(patch(
                "ai_agent.local_agent.sports_search",
                return_value=json.dumps({"results": [{
                    "title": "Arsenal",
                    "text": "Arsenal: last result: Arsenal vs Chelsea "
                            "3-1 (2025-12-14)"}]})))
            answer = agent.run("What was the last score for Arsenal?")
        self.assertIn("Arsenal", answer)
        self.assertIn("3-1", answer)

    def test_sports_and_weather_gates_skip_other_topics(self):
        from ai_agent.web import sports_search, weather_search
        self.assertEqual(
            json.loads(sports_search("What is photosynthesis?"))["results"],
            [])
        self.assertEqual(
            json.loads(weather_search("Who wrote Hamlet?"))["results"],
            [])

    def test_failed_search_not_cached(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with ExitStack() as stack:
            patch_web(results=[])
            stack.enter_context(patch(
                "ai_agent.local_agent.wiki_text_search",
                return_value=json.dumps({"results": []})))
            first = agent._search("obscure nonsense query xyzzy")
            self.assertNotIn("obscure nonsense query xyzzy",
                             agent._search_cache)

    def test_greeting_variants(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertIn("Hi!", agent.run("hi how are you"))
        self.assertIn("Hi!", agent.run("hey what's up"))


if __name__ == "__main__":
    unittest.main()


class ClaimAndCodeRequestTest(unittest.TestCase):
    def test_code_request_gets_honest_reply(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_search") as mock_search, \
             patch("ai_agent.local_agent.lookup") as mock_lookup:
            out = agent.run("Can you search the web to make me a small code")
        mock_search.assert_not_called()
        mock_lookup.assert_not_called()
        self.assertIn("can't write code", out)

    def test_declarative_claim_is_fact_checked_on_web(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        claim = ("South Asia is the region where women make up the smallest "
                 "proportion of researchers: 17%.")
        with patch("ai_agent.local_agent.web_search",
                   return_value=json.dumps({"results": [
                       {"title": "Women in science",
                        "url": "https://x.test/w"}]})), \
             patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "South Asia had the smallest share of women "
                                "researchers at 17 percent.", "url": "u"})):
            out = agent.run(claim)
        self.assertIn("17", out)

    def test_corpus_echo_of_the_claim_itself_is_rejected(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        claim = ("South Asia is the region where women make up the smallest "
                 "proportion of researchers: 17%.")
        with patch_web(error="down"), \
             patch("ai_agent.local_agent.lookup",
                   return_value=claim + " Southeast Asia is different."):
            out = agent.run(claim)
        self.assertNotIn("smallest proportion of researchers", out.split(
            "I don't")[0])
        self.assertIn("don't have a reliable answer", out)

    def test_short_imperative_still_uses_generation(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch.object(agent, "_generate",
                          return_value="The sun rises in the east."), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("tell me a fact about the sun")
        self.assertEqual(out, "The sun rises in the east.")

    def test_measure_question_returns_numeric_web_answer(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.lookup", return_value=""), \
             patch_web(), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "Denali has an elevation of 6,190 metres "
                                "above sea level.", "url": "u"})):
            out = agent.run("how tall is the tallest mountain")
        self.assertIn("6,190", out)

    def test_measure_question_rejects_numberless_answers(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch_web(), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "Grossglockner is the tallest mountain in "
                                "Austria.", "url": "u"})), \
             patch("ai_agent.local_agent.lookup",
                   return_value="The tallest mountain in Afghanistan is "
                                "Mount Nowshak."):
            out = agent.run("how tall is the tallest mountain")
        self.assertNotIn("Grossglockner", out)
        self.assertNotIn("Nowshak", out)
        self.assertIn("don't have a reliable answer", out)

    def test_search_retries_with_keyword_query_before_local(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        calls = []

        def flaky_search(query, max_results=5):
            calls.append(query)
            if len(calls) == 1:
                return json.dumps({"results": []})
            return json.dumps({"results": [
                {"title": "Everest", "url": "https://x.test/e"}]})

        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wiki_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.lookup", return_value=""), \
             patch("ai_agent.local_agent.web_search",
                   side_effect=flaky_search), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "Mount Everest is 8,849 metres tall.",
                        "url": "u"})):
            out = agent.run("how tall is mount everest?")
        self.assertEqual(len(calls), 2)
        self.assertIn("8,849", out)

    def test_wikidata_empty_never_answers_when_local_knows(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.web_search",
                   side_effect=RuntimeError("down")), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.lookup",
                   return_value="There are eight planets in our Solar "
                                "System. It formed 4.6 billion years ago."):
            out = agent.run("What is the Solar System?")
        self.assertNotIn("Wikidata", out)
        self.assertIn("Solar System", out)

    def test_recent_question_prefers_youtube_titles(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.web_search",
                   side_effect=RuntimeError("down")), \
             patch("ai_agent.local_agent.wikidata_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": [
                       {"title": "Mars mission latest update 2026",
                        "url": "https://youtube.test/v", "text": ""}]})), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("What is the latest news about the Mars mission?")
        self.assertIn("Latest on YouTube", out)

    def test_non_recent_question_prefers_facts_over_youtube_titles(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with patch("ai_agent.local_agent.wiki_text_search",
                   return_value=json.dumps({"results": []})), \
             patch("ai_agent.local_agent.youtube_search",
                   return_value=json.dumps({"results": [
                       {"title": "Solar System 101 | National Geographic",
                        "url": "https://youtube.test/v", "text": ""}]})), \
             patch("ai_agent.local_agent.web_search",
                   return_value=json.dumps({"results": [
                       {"title": "Solar System",
                        "url": "https://en.wikipedia.test/wiki/Solar"}]})), \
             patch("ai_agent.local_agent.fetch_url",
                   return_value=json.dumps(
                       {"text": "The Solar System is the Sun and everything "
                                "that orbits around it.", "url": "u"})), \
             patch("ai_agent.local_agent.lookup", return_value=""):
            out = agent.run("What is the Solar System?")
        self.assertNotIn("Latest on YouTube", out)
        self.assertIn("orbits", out)

    def test_failed_search_not_cached(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        with ExitStack() as stack:
            patch_web(results=[])
            stack.enter_context(patch(
                "ai_agent.local_agent.wiki_text_search",
                return_value=json.dumps({"results": []})))
            first = agent._search("obscure nonsense query xyzzy")
            self.assertNotIn("obscure nonsense query xyzzy",
                             agent._search_cache)

    def test_greeting_variants(self):
        agent = LocalSearchAgent(FakeModel(), FakeTokenizer())
        self.assertIn("Hi!", agent.run("hi how are you"))
        self.assertIn("Hi!", agent.run("hey what's up"))


if __name__ == "__main__":
    unittest.main()
