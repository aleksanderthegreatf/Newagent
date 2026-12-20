import html
import json
import re
import time

import numpy as np

from .calculator import evaluate, normalize
from .knowledge import STOPWORDS, coherent, keywords, lookup
from .web import (LIST_JUNK_RE, SPORTS_RE, WEATHER_RE, fetch_url,
                  sports_search,
                  split_sentences, web_search, weather_search, wiki_search,
                  wiki_text_search, wikidata_search, youtube_search)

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
    r"^(hi|hello|hey|yo|good (morning|afternoon|evening))( there)?"
    r"(\s*(how are you|how r u|how's it going|whats up|what's up|wassup|sup))?"
    r"[\s!,.?]*$", re.IGNORECASE)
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
MEASURE_RE = re.compile(
    r"\bhow\s+(tall|high|long|deep|far|wide|big|large|heavy|much|many|old|"
    r"fast|hot|cold)\b", re.IGNORECASE)
WHO_RE = re.compile(r"\s*who\b", re.IGNORECASE)
WRITE_BY_RE = re.compile(
    r"\b(wrote|written|authored|created|painted|invented|composed|directed|"
    r"discovered)\b[^.]{0,40}?\bby\b", re.IGNORECASE)
MEASURE_HINTS = {    "tall": ("height", "elevation", "tall", "high", "rises", "sea level",
             "metres", "meters", "feet"),
    "high": ("height", "elevation", "high", "rises", "sea level",
             "metres", "meters", "feet"),
    "long": ("length", "long", "extends", "kilometres", "kilometers",
             "miles"),
    "deep": ("depth", "deep", "below", "metres", "meters"),
    "far": ("distance", "away", "kilometres", "kilometers", "miles"),
    "wide": ("width", "wide", "kilometres", "kilometers"),
    "big": ("area", "square", "kilometres", "kilometers"),
    "large": ("area", "square", "kilometres", "kilometers"),
    "heavy": ("weight", "weighs", "tonnes", "kilograms"),
    "old": ("years old", "aged", "founded", "bc", "bce"),
    "fast": ("speed", "mph", "per hour"),
    "hot": ("temperature",),
    "cold": ("temperature",),
    "much": (), "many": (),
}


def _overlap(a, b):
    wa = set(re.findall(r"[a-z']{3,}", a.lower()))
    wb = set(re.findall(r"[a-z']{3,}", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def _dedupe(fragments):
    kept = []
    for f in fragments:
        if all(_overlap(f, k) < 0.85 for k in kept):
            kept.append(f)
    return kept


_CLAIM_RE = re.compile(r"\bclaim(ed|s)?\b|\balleged", re.IGNORECASE)
SUBSENTENCE_RE = re.compile(
    r"([A-Z][A-Za-z'’\-, ]{5,80}?\b(?:is|was|are|were|has|have)\b"
    r"[^!?]{20,600}?(?<!\d)[.!?])")
PRONOUN_START_RE = re.compile(
    r"\b(The|A|An|It|They|This|These|Those|He|She|There)\s+")


def _digit_ratio(fragment):
    tokens = fragment.split()
    if not tokens:
        return 1.0
    numeric = sum(1 for t in tokens if any(c.isdigit() for c in t))
    return numeric / len(tokens)


def _has_number(text):
    return any(ch.isdigit() for ch in text)


def _refine(fragment):
    """Pull the clean sentence out of a fragment polluted by infobox text."""
    fragment = html.unescape(fragment)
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
    def __init__(self, model, tokenizer, max_rounds=2, max_chars=100):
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

    def _pick_sources(self, text):
        """Adapt the search to the question: everything for news, weather
        and sports; three sources for ordinary facts; own knowledge for
        small talk, arithmetic and statements."""
        if WEATHER_RE.search(text):
            return ("wiki", "wikidata", "youtube", "weather", "sports",
                    "local")
        if SPORTS_RE.search(text):
            return ("wiki", "youtube", "sports", "local")
        if RECENT_RE.search(text):
            return ("wiki", "wikidata", "youtube", "weather", "sports",
                    "local")
        if MEASURE_RE.search(text) or WHO_RE.match(text or ""):
            return ("wiki", "wikidata", "local")
        return ("wiki", "wikidata", "local")

    def _answer(self, text, arithmetic):
        draft = ""
        measure = MEASURE_RE.search(text)
        measure_word = measure.group(1).lower() if measure else ""
        claim = (self._looks_like_claim(text)
                 and not self._looks_like_question(text))
        stat_nums = (re.findall(r"\d+(?:[.,]\d+)?", text) if claim else [])
        if claim and not self._looks_like_question(text):
            known = self._search(self._key_query(text), text=text,
                                 sources=("local",))
            if not known.startswith(NO_RESULTS) \
                    and not self._is_echo(text, known):
                known_answer = self._compose(known, arithmetic, text,
                                             stat_nums=stat_nums)
                if known_answer:
                    return known_answer
        if self._looks_like_question(text) or claim:
            results = self._search(self._clean_query(text, arithmetic),
                                   text=text,
                                   sources=self._pick_sources(text))
            if results.startswith(NO_RESULTS):
                results = self._search(self._key_query(text), text=text)
            if results.startswith(NO_RESULTS):
                narrowed = self._key_query(self._key_query(text))
                if narrowed != self._key_query(text):
                    results = self._search(narrowed, text=text,
                                           sources=self._pick_sources(text))
            if not results.startswith(NO_RESULTS):
                web_answer = self._compose(results, arithmetic, text,
                                           require_number=bool(measure_word),
                                           measure_word=measure_word,
                                           stat_nums=stat_nums)
                if web_answer:
                    return web_answer
            if RECENT_RE.search(text):
                local = ""
            else:
                local = self._search(self._key_query(text), text=text,
                                     sources=("local",))
                if local.startswith(NO_RESULTS) or self._is_echo(text, local):
                    local = ""
            if local:
                local_answer = self._compose(local, arithmetic, text,
                                             require_number=bool(measure_word),
                                             measure_word=measure_word,
                                             stat_nums=stat_nums)
                if local_answer:
                    return local_answer
        else:
            draft = self._generate(INSTRUCTION + f"\nUser: {text}\nAssistant:")
            marker = SEARCH_RE.search(draft)
            if marker:
                results = self._search(marker.group(1).strip(),
                                       text=marker.group(1))
                if results.startswith(NO_RESULTS):
                    results = self._search(self._key_query(marker.group(1)),
                                           text=marker.group(1))
                if not results.startswith(NO_RESULTS):
                    return self._compose(results, arithmetic,
                                         marker.group(1))
        if not measure and not RECENT_RE.search(text):
            local = self._search(self._key_query(text), text=text,
                                 sources=("local",))
            if not local.startswith(NO_RESULTS) \
                    and not self._is_echo(text, local):
                return self._compose(local, arithmetic, text)
        body = ""
        if draft and not RECENT_RE.search(text):
            cleaned = SEARCH_RE.sub("", self._clean(draft)).strip()
            if coherent(cleaned):
                body = cleaned
        parts = [p for p in (body, self._format_arithmetic(arithmetic)) if p]
        if parts:
            return " ".join(parts)
        if RECENT_RE.search(text):
            return ("I couldn't find fresh web results for that just now. "
                    "Try again in a moment or rephrase it.")
        return FALLBACK

    @staticmethod
    def _condense(fragment, limit=140):
        """Keep the core clause: cut at the first sentence boundary, else at
        a comma, instead of pasting the fragment whole."""
        text = re.sub(r"\([^)]*\)", "", fragment)
        text = re.sub(r"\s+", " ", text).strip(" .,;:-")
        period = [m.start() for m in re.finditer(r"[.!?;]\s", text)
                  if m.start() >= 40]
        if period:
            text = text[:min(period)].rstrip(" .,;:-")
        elif len(text) > limit:
            comma = text.rfind(", ", 40, limit)
            if comma > 40:
                text = text[:comma]
            else:
                text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:-")
        return text

    @staticmethod
    def _source_of(fragment):
        for tag in ("Weather - ", "Sports - ", "Latest on YouTube - ",
                    "Wikidata facts about "):
            if fragment.startswith(tag):
                return tag.split(" - ")[0]
        return "text"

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

    @staticmethod
    def _key_query(text):
        words = [w for w in re.findall(r"[a-z']{3,}", normalize(text).lower())
                 if w not in STOPWORDS]
        return " ".join(words[:6]) or text

    def _compose(self, facts, arithmetic, query="", require_number=False,
                 measure_word=None, stat_nums=()):
        facts = re.sub(r"[^\S\n]+", " ", facts)
        fragments = _dedupe([f for f in
                     [_refine(f)
                      for part in facts.splitlines()
                      for f in split_sentences(part)]
                     if not f.rstrip().endswith("?")
                     and not LIST_JUNK_RE.search(f)])
        wanted = keywords(query) if query else set()
        hints = MEASURE_HINTS.get(measure_word or "", ())
        who_query = bool(WHO_RE.match(query or ""))
        explanatory = [f for f in fragments
                       if len(f.split()) >= 6
                       and re.search(r"\b(is|was|are|were|has|have)\b", f)
                       and ":" not in f]
        if wanted:
            def _hits(f, terms):
                return sum(1 for w in terms
                           if re.search(r"\b" + re.escape(w) + r"\b",
                                        f.lower()))
            if require_number:
                explanatory.sort(key=lambda f: (
                    -(0 if _CLAIM_RE.search(f.lower()) else 1),
                    -_hits(f, hints),
                    -_hits(f, wanted),
                    -_digit_ratio(f)))
            else:
                proper = []
                if who_query and query:
                    words = query.split()
                    proper = [w for w in words[1:]
                              if re.match(r"^[A-Z][a-zA-Z']+$", w)]

                def _who_boost(f):
                    return (bool(proper) and any(p in f for p in proper)
                            and bool(WRITE_BY_RE.search(f)))

                indexed = [(f, i) for i, f in enumerate(explanatory)]
                indexed.sort(key=lambda fi: (
                    -(_hits(fi[0], wanted)
                      + (1 if _who_boost(fi[0]) else 0)
                      + (2 if who_query and "current" in fi[0].lower()
                         else 0)),
                    fi[1]))
                explanatory = [f for f, _ in indexed]
        chosen = explanatory[:2] if explanatory else fragments[:2]
        if chosen:
            first_source = self._source_of(chosen[0])
            for f in explanatory:
                if (self._source_of(f) != first_source and len(f) >= 60
                        and _overlap(f, chosen[0]) < 0.5):
                    chosen = [chosen[0], f]
                    break
        recent = bool(RECENT_RE.search(query or ""))
        youtube_frags = [f for f in fragments
                         if f.startswith("Latest on YouTube")]
        wikidata_frags = [f for f in fragments
                          if f.startswith("Wikidata facts about ")]
        weather_frags = [f for f in fragments if f.startswith("Weather - ")]
        sports_frags = [f for f in fragments if f.startswith("Sports - ")]
        if recent and youtube_frags:
            pool = explanatory + youtube_frags
            pool.sort(key=lambda f: (
                -sum(1 for w in wanted
                     if re.search(r"\b" + re.escape(w) + r"\b", f.lower()))
                - (3 if f.startswith("Latest on YouTube") else 0)))
            chosen = pool[:2]
        elif not recent and youtube_frags:
            chosen = [f for f in chosen if not f.startswith("Latest on YouTube")]
            if not chosen:
                chosen = [f for f in fragments
                          if not f.startswith("Latest on YouTube")][:2]
        if WEATHER_RE.search(query or "") and weather_frags:
            chosen = [re.sub(r"^Weather - ", "", weather_frags[0])]
        elif SPORTS_RE.search(query or "") and sports_frags:
            rest = [f for f in chosen if not f.startswith("Sports - ")]
            chosen = [re.sub(r"^Sports - ", "", sports_frags[0])] \
                + rest[:1]
        elif (wanted and not recent and wikidata_frags
              and (require_number or who_query)):
            pool = explanatory + wikidata_frags
            pool.sort(key=lambda f: (
                -_hits(f, hints or wanted)
                - (2 if who_query and "current" in f.lower() else 0)
                - (0 if _CLAIM_RE.search(f.lower()) else 3),
                -_hits(f, wanted),
                -(2 if require_number else 1)
                if f.startswith("Wikidata facts about ") else 0,
                -_digit_ratio(f)))
            chosen = pool[:2]
        chosen = [re.sub(r"^Wikidata facts about [^-]+ - ", "", f)
                  for f in chosen]
        chosen = [f for f in chosen
                  if "<script" not in f.lower() and "alert(" not in f.lower()]
        if not chosen:
            return ""
        if require_number:
            chosen = ([f for f in chosen if _has_number(f)]
                      or [f for f in fragments if _has_number(f)][:2])
            if not chosen:
                return ""
        if stat_nums:
            def _has_stat(f):
                return any(re.search(
                    r"(?<![\d.,])" + re.escape(num) + r"(?![\d.,])", f)
                    for num in stat_nums)
            chosen = [f for f in chosen if _has_stat(f)] or \
                [f for f in fragments if _has_stat(f)][:2]
            if not chosen:
                return ""
        chosen = [self._condense(f) for f in chosen]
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

    def _search(self, query, text="",
                sources=("wiki", "wikidata", "youtube", "weather", "sports",
                         "local")):
        """Consult Wikipedia, Wikidata, YouTube, weather, sports and own
        knowledge; every answer uses all of them together. DDG web search
        backs up the Wikipedia leg."""
        if query in self._search_cache:
            return self._search_cache[query]
        parts = []
        wiki_part = ""
        if "wiki" in sources:
            wiki_part = self._wiki_leg(query)
            parts.append(wiki_part)
        if "wikidata" in sources:
            part = self._wikidata_leg(query)
            if not part and wiki_part:
                entity = self._subject_entity(wiki_part)
                if entity and entity.lower() not in query.lower():
                    part = self._wikidata_leg(entity)
            parts.append(part)
        if "youtube" in sources:
            parts.append(self._youtube_leg(query))
        if "weather" in sources:
            parts.append(self._weather_leg(query))
        if "sports" in sources:
            parts.append(self._sports_leg(query))
        if "local" in sources and text:
            try:
                local = lookup(text)
            except Exception:
                local = ""
            if local and not self._is_echo(text, local):
                parts.append(local)
        result = "\n".join(p for p in parts if p.strip())
        if result:
            self._search_cache[query] = result
            return result
        return NO_RESULTS[0] + "."

    @staticmethod
    def _subject_entity(wiki_part):
        text = " ".join(wiki_part.split())[:400]
        text = re.sub(r"^[^-]+ - ", "", text)
        stop = {"The", "This", "There", "These", "Those", "It", "A", "An"}
        for cand in re.findall(r"\b(?:[A-Z][a-z]+ ){1,2}[A-Z][a-z]+\b", text):
            if cand.split()[0] not in stop:
                return cand
        return ""

    def _wiki_leg(self, query):
        hits = []
        for _ in range(2):
            try:
                hits = json.loads(wiki_text_search(query, max_results=2)).get(
                    "results", [])
            except Exception:
                hits = []
            if hits:
                break
            time.sleep(1)
        try:
            if hits:
                query_words = set(re.findall(r"[a-z]+", query.lower()))
                hits.sort(key=lambda h: (
                    -len(query_words & set(re.findall(
                        r"[a-z]+", h["title"].lower()))),
                    len(h["title"])))
                parts = []
                for hit in hits[:2]:
                    page = json.loads(fetch_url(hit["url"], 8000))
                    parts.append(f"{hit['title']} - {page.get('text', '')}")
                return " ".join(parts)
        except Exception:
            pass
        for _ in range(2):
            try:
                out = json.loads(web_search(query, max_results=3))
                items = out.get("results", [])
                if not items:
                    items = json.loads(
                        wiki_search(query, max_results=3)).get("results", [])
                if items:
                    preferred = [it for it in items
                                 if "wikipedia.org" in it.get("url", "")]
                    first = preferred[0] if preferred else items[0]
                    page = json.loads(fetch_url(first["url"], 12000))
                    return f"{first['title']} - {page.get('text', '')}"
            except Exception:
                pass
            time.sleep(1)
        return ""

    def _youtube_leg(self, query):
        try:
            videos = json.loads(youtube_search(query, max_results=2)).get(
                "results", [])
        except Exception:
            return ""
        parts = []
        for video in videos[:2]:
            text = (video.get("text") or "").strip()
            title = (video.get("title") or "").strip()
            if text and title:
                parts.append(f"Latest on YouTube - {title}: {text}")
            elif title:
                parts.append(f"Latest on YouTube - {title}")
        return " ".join(parts)

    def _weather_leg(self, query):
        try:
            results = json.loads(weather_search(query)).get("results", [])
        except Exception:
            return ""
        parts = []
        for item in results[:1]:
            text = (item.get("text") or "").strip()
            if text:
                parts.append(f"Weather - {text}")
        return " ".join(parts)

    def _sports_leg(self, query):
        try:
            results = json.loads(sports_search(query)).get("results", [])
        except Exception:
            return ""
        parts = []
        for item in results[:2]:
            text = (item.get("text") or "").strip()
            if text:
                parts.append(f"Sports - {text}")
        return " ".join(parts)

    def _wikidata_leg(self, query):
        for attempt in (query, self._key_query(query)):
            try:
                entities = json.loads(
                    wikidata_search(attempt, max_results=1)).get(
                    "results", [])
            except Exception:
                entities = []
            if entities:
                break
        else:
            return ""
        parts = []
        for entity in entities[:1]:
            text = (entity.get("text") or "").strip()
            title = (entity.get("title") or "").strip()
            if text and title:
                parts.append(f"Wikidata facts about {title} - {text}")
        return " ".join(parts)
