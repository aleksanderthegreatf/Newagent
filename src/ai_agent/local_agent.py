import json
import re

import numpy as np

from .calculator import evaluate, normalize
from .knowledge import coherent, keywords, lookup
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
QUESTION_RE = re.compile(
    r"^(what|who|when|where|why|how|is|are|was|does|do|did|can|could|"
    r"tell me about|explain)\b", re.IGNORECASE)
ARITH_FILLER = frozenset(
    "what is are calculate compute how much equals equal please the of a an "
    "does do answer solve result".split())
GREETING_RE = re.compile(
    r"^(hi|hello|hey|yo|good (morning|afternoon|evening))[\s!,.?]*$",
    re.IGNORECASE)
GREETING = ("Hi! I'm a small local AI. Ask me a question and I will answer "
            "from what I know or search the web.")
FALLBACK = ("I don't have a reliable answer for that yet. Rephrase it as a "
            "question (for example: 'what is ...') and I will look it up.")
CODE_REQUEST_RE = re.compile(
    r"\b(write|make|generate|create|build|give)\b[^.?!]{0,40}"
    r"\b(code|program|script|software|app|website|game)\b", re.IGNORECASE)
CODE_REPLY = ("I can't write code - I'm a tiny 856K-parameter retrieval agent. "
              "I can look up facts and do arithmetic, but for writing code "
              "you'll want a coding assistant (GitHub Copilot, ChatGPT, ...).")


FILLER_PHRASES = re.compile(
    r"\b(tell me about|tell me|what is|what are|who is|who was|where is|"
    r"when did|when was|why is|why are|how does|how do|explain|please|and)\b",
    re.IGNORECASE)
NO_RESULTS = ("search failed", "no results found")
RECENT_RE = re.compile(
    r"\b(latest|recent|today|tonight|now|current|news|weather|score|won|"
    r"winner|record|2025|2026)\b", re.IGNORECASE)


SUBSENTENCE_RE = re.compile(
    r"([A-Z][A-Za-z'’\-, ]{5,80}?\b(?:is|was|are|were|has|have)\b"
    r"[^.!?]{20,600}?[.!?])")
PRONOUN_START_RE = re.compile(
    r"\b(The|A|An|It|They|This|These|Those|He|She|There)\s+")


def _digit_ratio(fragment):
    tokens = fragment.split()
    if not tokens:
        return 1.0
    numeric = sum(1 for t in tokens if any(c.isdigit() for c in t))
    return numeric / len(tokens)


def _refine(fragment):
    """Pull the clean sentence out of a fragment polluted by infobox text."""
    match = SUBSENTENCE_RE.search(fragment)
    if not match:
        return fragment
    candidate = match.group(1).strip()
    verb = re.search(r"\b(?:is|was|are|were|has|have)\b", candidate)
    starts = [m for m in PRONOUN_START_RE.finditer(candidate)
              if verb and m.start() < verb.start()]
    if starts:
        candidate = candidate[starts[-1].start():]
    return candidate


class LocalSearchAgent:
    def __init__(self, model, tokenizer, max_rounds=2, max_chars=64):
        self.model = model
        self.tokenizer = tokenizer
        self.max_rounds = max_rounds
        self.max_chars = max_chars
        self.rng = np.random.default_rng()
        self._search_cache = {}

    def run(self, user_input):
        text = user_input.strip()
        if GREETING_RE.match(text):
            return GREETING
        if CODE_REQUEST_RE.search(text):
            return CODE_REPLY
        arithmetic = evaluate(text)
        if arithmetic and self._is_mostly_arithmetic(text, arithmetic):
            return self._format_arithmetic(arithmetic)
        return self._answer(text, arithmetic)

    def _answer(self, text, arithmetic):
        draft = ""
        if self._looks_like_question(text) or self._looks_like_claim(text):
            results = self._search(self._clean_query(text, arithmetic))
            if not results.startswith(NO_RESULTS):
                return self._compose(results, arithmetic, text)
        else:
            draft = self._generate(INSTRUCTION + f"\nUser: {text}\nAssistant:")
            marker = SEARCH_RE.search(draft)
            if marker:
                results = self._search(marker.group(1).strip())
                if not results.startswith(NO_RESULTS):
                    return self._compose(results, arithmetic,
                                         marker.group(1))
        if not RECENT_RE.search(text):
            local = lookup(text)
            if local and not self._is_echo(text, local):
                return self._compose(local, arithmetic, text)
        body = ""
        if draft:
            cleaned = SEARCH_RE.sub("", self._clean(draft)).strip()
            if coherent(cleaned):
                body = cleaned
        parts = [p for p in (body, self._format_arithmetic(arithmetic)) if p]
        if parts:
            return " ".join(parts)
        return FALLBACK

    @staticmethod
    def _looks_like_claim(text):
        words = text.split()
        return len(words) >= 8 and text.rstrip().endswith(".")

    @staticmethod
    def _is_echo(query, text):
        query_words = re.findall(r"[a-z']+", normalize(query).lower())
        hay = " ".join(re.findall(r"[a-z']+", text.lower()))
        for start in range(max(len(query_words) - 7, 0)):
            window = " ".join(query_words[start:start + 8])
            if window in hay:
                return True
        return False

    @staticmethod
    def _clean_query(text, arithmetic):
        query = normalize(text)
        for expr, _ in arithmetic:
            query = query.replace(expr, " ")
        query = FILLER_PHRASES.sub(" ", query)
        query = re.sub(r"[^\w\s'-]", " ", query)
        query = " ".join(query.split())
        return query or text

    def _compose(self, facts, arithmetic, query=""):
        facts = " ".join(facts.split())
        fragments = [_refine(f) for f in re.split(r"(?<=[.!?])\s+", facts)]
        wanted = keywords(query) if query else set()
        explanatory = [f for f in fragments
                       if len(f.split()) >= 6
                       and re.search(r"\b(is|was|are|were|has|have)\b", f)
                       and ":" not in f]
        if wanted:
            explanatory.sort(key=lambda f: (
                -sum(1 for w in wanted if w in f.lower()),
                _digit_ratio(f)))
        chosen = explanatory[:2] if explanatory else fragments[:2]
        trimmed = " ".join(chosen)[:420].strip()
        if arithmetic:
            trimmed = f"{trimmed} {self._format_arithmetic(arithmetic)}".strip()
        return trimmed

    def _is_mostly_arithmetic(self, text, arithmetic):
        leftover = normalize(text).lower()
        for expr, _ in arithmetic:
            leftover = leftover.replace(expr.lower(), " ")
        words = [w for w in re.findall(r"[a-z]+", leftover)
                 if w not in ARITH_FILLER]
        return not words

    @staticmethod
    def _format_arithmetic(arithmetic):
        return ", ".join(f"{expr} = {value}" for expr, value in arithmetic)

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
                        rng=self.rng)

    def _search(self, query):
        if query in self._search_cache:
            return self._search_cache[query]
        try:
            out = json.loads(web_search(query, max_results=3))
            items = out.get("results", [])
            if not items:
                result = "no results found."
            else:
                preferred = [it for it in items
                             if "wikipedia.org" in it.get("url", "")]
                first = preferred[0] if preferred else items[0]
                page = json.loads(fetch_url(first["url"], 4000))
                title = first["title"]
                result = f"{title}: {page.get('text', '')}"
        except Exception as exc:
            result = f"search failed: {exc}"
        self._search_cache[query] = result
        return result
