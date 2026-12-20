import re
from pathlib import Path

_ROOT_CANDIDATES = (
    Path(__file__).resolve().parents[2],
    Path.cwd(),
)
CORPUS_FILES = (
    "wiki_bulk.txt",
    "simplewiki_text.txt",
    "web_corpus.txt",
)
STOPWORDS = frozenset("""
the a an and or of to in for on with is are was were be been being it its this
that these those what who when where why how which does do did done can could
should would will shall may might must tell me about explain i you your my we
they them he she his her from as at by not no yes if then than so there here
""".split())

_SENTENCES = None
_WORDS = None


def _corpus_dir():
    for root in _ROOT_CANDIDATES:
        candidate = root / "corpus"
        if candidate.is_dir():
            return candidate
    return None


def _sentences():
    global _SENTENCES
    if _SENTENCES is None:
        _SENTENCES = []
        seen = set()
        corpus_dir = _corpus_dir()
        if corpus_dir is not None:
            for name in CORPUS_FILES:
                path = corpus_dir / name
                if not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                for chunk in re.split(r"\n+", text):
                    for sentence in re.split(r"(?<=[.!?])\s+", chunk):
                        sentence = sentence.strip()
                        if 40 <= len(sentence) <= 320 and sentence not in seen:
                            seen.add(sentence)
                            _SENTENCES.append(sentence)
    return _SENTENCES


def _word_set():
    global _WORDS
    if _WORDS is None:
        _WORDS = set()
        corpus_dir = _corpus_dir()
        if corpus_dir is not None:
            path = corpus_dir / "dictionary_words.txt"
            if path.is_file():
                _WORDS = set(path.read_text(encoding="utf-8").split())
    return _WORDS


SYNONYMS = {
    "won": ("champion", "champions", "championship", "winner", "winners",
            "defeated", "victory", "beat"),
    "winner": ("champion", "champions", "won", "victor"),
    "big": ("large", "largest"),
    "make": ("made", "built", "created"),
    "wrote": ("written", "writing", "authored", "author"),
    "written": ("wrote", "writing", "authored"),
    "made": ("make", "built", "created"),
    "capital": ("capital city",),
}

def keywords(text):
    found = {w for w in re.findall(r"[a-z]{3,}", text.lower())
             if w not in STOPWORDS}
    expanded = set(found)
    for word in found:
        expanded.update(SYNONYMS.get(word, ()))
    return expanded


def lookup(query, max_sentences=2, max_chars=420):
    """Return the most relevant sentences from the training corpora."""
    wanted = keywords(query)
    if not wanted:
        return ""
    pattern = re.compile(
        r"\b(" + "|".join(sorted(map(re.escape, wanted))) + r")\b")
    sentences = _sentences()
    scored = []
    for sentence in sentences:
        hits = len(pattern.findall(sentence.lower()))
        if hits:
            scored.append((hits, len(sentence), sentence))
    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked = []
    used = 0
    for score, length, sentence in scored[:8]:
        picked.append(sentence)
        used += length
        if len(picked) >= max_sentences or used >= max_chars:
            break
    return " ".join(picked)


def coherent(text, min_ratio=0.5, min_words=4):
    """True when most words of the text are real dictionary words."""
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < min_words:
        return False
    known = _word_set()
    if not known:
        return True
    real = sum(1 for word in words if word.lower() in known)
    return real / len(words) >= min_ratio
