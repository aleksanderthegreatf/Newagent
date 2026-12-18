import re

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


class LocalSearchAgent:
    def __init__(self, model, tokenizer, max_rounds=3, max_chars=300):
        self.model = model
        self.tokenizer = tokenizer
        self.max_rounds = max_rounds
        self.max_chars = max_chars

    def run(self, user_input):
        context = INSTRUCTION + f"User: {user_input}\nAssistant:"
        for _ in range(self.max_rounds):
            draft = self._generate(context)
            match = SEARCH_RE.search(draft)
            if not match:
                return draft.strip()
            query = match.group(1).strip()
            results = self._search(query)
            if results.startswith("search failed"):
                partial = SEARCH_RE.sub("", draft).strip()
                return f"{partial} (web search unavailable: {results})".strip()
            context = (context + f" {draft[:match.start()]}"
                       f" [SEARCH: {query}] [RESULTS: {results}] Assistant:")
        return SEARCH_RE.sub("", self._generate(context)).strip()

    def _generate(self, context):
        from .generate import generate
        return generate(self.model, self.tokenizer, context[-self.model.config.context + 20:],
                        n_chars=self.max_chars, temperature=0.7, top_k=10,
                        rng=__import__("numpy").random.default_rng(0))

    def _search(self, query):
        import json
        try:
            out = json.loads(web_search(query, max_results=3))
            items = out.get("results", [])
            if not items:
                return "no results found."
            first = json.loads(fetch_url(items[0]["url"], 800))
            title = items[0]["title"]
            return f"{title}: {first.get('text', '')[:800]}"
        except Exception as exc:
            return f"search failed: {exc}"
