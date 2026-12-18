import json
import re

import numpy as np

from .web import fetch_url, web_search

INSTRUCTION = (
    "You are a helpful assistant. To look something up on the internet, "
    "write [SEARCH: your query] and stop. You will be given search results, "
    "then you continue your answer. If you already know the answer, just "
    "answer directly.\n\n"
    "Example:\nUser: Who wrote Hamlet?\nAssistant: William Shakespeare wrote "
    "Hamlet around 1600.\n\nExample:\nUser: What is the population of France?\n"
    "Assistant: [SEARCH: population of France]\n\n"
)

SEARCH_RE = re.compile(r"\[SEARCH:\s*([^\]]+)\]")
ARITH_RE = re.compile(r"\d\s*[x×*+\-/]\s*\d", re.IGNORECASE)
QUESTION_RE = re.compile(
    r"^(what|who|when|where|why|how|is|are|was|does|do|did|can|could|"
    r"tell me about|explain)\b", re.IGNORECASE)


class LocalSearchAgent:
    def __init__(self, model, tokenizer, max_rounds=3, max_chars=300):
        self.model = model
        self.tokenizer = tokenizer
        self.max_rounds = max_rounds
        self.max_chars = max_chars
        self._search_cache = {}

    def run(self, user_input):
        context = INSTRUCTION + f"User: {user_input}\nAssistant:"
        for _ in range(self.max_rounds):
            draft = self._generate(context)
            match = SEARCH_RE.search(draft)
            if not match:
                text = self._clean(draft).strip()
                if (self._looks_like_question(user_input)
                        and not ARITH_RE.search(user_input)):
                    results = self._search(user_input.strip())
                    if not results.startswith("search failed"):
                        context = (context + f" {text} [RESULTS: {results}] Assistant:")
                        continue
                return text
            query = match.group(1).strip()
            results = self._search(query)
            if results.startswith("search failed"):
                partial = SEARCH_RE.sub("", self._clean(draft)).strip()
                return f"{partial} (web search unavailable: {results})".strip()
            context = (context + f" {draft[:match.start()]}"
                       f" [SEARCH: {query}] [RESULTS: {results}] Assistant:")
        return SEARCH_RE.sub("", self._clean(self._generate(context))).strip()

    @staticmethod
    def _clean(text):
        if "Assistant:" in text:
            text = text.rsplit("Assistant:", 1)[1]
        return SEARCH_RE.sub("", text)

    @staticmethod
    def _looks_like_question(user_input):
        return user_input.rstrip().endswith("?") or bool(
            QUESTION_RE.match(user_input.strip()))

    def _generate(self, context):
        from .local_model.generate import generate
        return generate(self.model, self.tokenizer,
                        context[-self.model.config.context + 20:],
                        n_chars=self.max_chars, temperature=0.7, top_k=10,
                        rng=np.random.default_rng(0))

    def _search(self, query):
        if query in self._search_cache:
            return self._search_cache[query]
        try:
            out = json.loads(web_search(query, max_results=3))
            items = out.get("results", [])
            if not items:
                result = "no results found."
            else:
                first = json.loads(fetch_url(items[0]["url"], 800))
                title = items[0]["title"]
                result = f"{title}: {first.get('text', '')[:800]}"
        except Exception as exc:
            result = f"search failed: {exc}"
        self._search_cache[query] = result
        return result
