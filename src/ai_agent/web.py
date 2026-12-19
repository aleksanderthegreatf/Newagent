import html
import json
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser


class WebError(RuntimeError):
    pass


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.chunks = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.chunks.append(data.strip())


def _fetch(url, timeout=30):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; ai-agent/0.1)",
            "Accept-Language": "en",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise WebError(f"request to {url} failed: {exc}") from exc


def wiki_search(query, max_results=3):
    """Wikipedia search API fallback, reliable where DDG blocks datacenters."""
    if not query or not query.strip():
        return json.dumps({"results": []})
    api = ("https://en.wikipedia.org/w/api.php?action=opensearch"
           "&format=json&limit={}&search={}").format(
        max_results, urllib.parse.quote(query))
    try:
        data = json.loads(_fetch(api, timeout=15))
        titles, urls = data[1], data[3]
    except Exception:
        return json.dumps({"results": []})
    results = [{"title": title, "url": url} for title, url in zip(titles, urls)
               if url.startswith(("http://", "https://"))]
    return json.dumps({"results": results[:max_results]})


def wiki_text_search(query, max_results=3):
    """Full-text Wikipedia search - matches claims phrased as sentences."""
    if not query or not query.strip():
        return json.dumps({"results": []})
    api = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
           "&list=search&srlimit={}&srsearch={}").format(
        max_results, urllib.parse.quote(query))
    try:
        data = json.loads(_fetch(api, timeout=15))
        hits = data.get("query", {}).get("search", [])
    except Exception:
        return json.dumps({"results": []})
    results = [{"title": hit["title"],
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
                    hit["title"].replace(" ", "_"))}
               for hit in hits]
    return json.dumps({"results": results[:max_results]})


def web_search(query, max_results=5):
    if not query or not query.strip():
        return json.dumps({"error": "empty query"})
    page = _fetch(
        "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
    )
    primary = []
    fallback = []
    seen = set()
    for match in re.finditer(
            r'<a([^>]*)href="([^"]+)"([^>]*)>(.*?)</a>', page, flags=re.S):
        attrs = (match.group(1) + match.group(3)).lower()
        url = urllib.parse.unquote(match.group(2))
        title = re.sub(r"<[^>]+>", "", match.group(4)).strip()
        if url.startswith("//duckduckgo.com/l/?uddg="):
            url = url.split("uddg=")[1].split("&")[0]
            url = urllib.parse.unquote(url)
        if not url.startswith(("http://", "https://")):
            continue
        if "duckduckgo.com" in url or url in seen:
            continue
        seen.add(url)
        (primary if "result-link" in attrs else fallback).append(
            {"title": title, "url": url})
    results = (primary + fallback)[:max_results]
    if not results:
        return wiki_search(query, max_results)
    return json.dumps({"results": results})


def youtube_search(query, max_results=2):
    """Search YouTube via its public web-client endpoint; returns titles
    and description snippets as text sources."""
    if not query or not query.strip():
        return json.dumps({"results": []})
    body = json.dumps({
        "context": {"client": {"clientName": "WEB",
                               "clientVersion": "2.20240101.00.00",
                               "hl": "en", "gl": "US"}},
        "query": query,
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; ai-agent/0.1)",
            "Accept-Language": "en",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:
        return json.dumps({"results": []})
    videos = []

    def _walk(node):
        if isinstance(node, dict):
            if "videoRenderer" in node:
                video = node["videoRenderer"]
                title = "".join(run.get("text", "") for run in
                                video.get("title", {}).get("runs", []))
                snippet = "".join(run.get("text", "") for run in
                                  video.get("descriptionSnippet", {})
                                  .get("runs", []))
                video_id = video.get("videoId", "")
                if video_id:
                    videos.append({
                        "title": title,
                        "url": "https://www.youtube.com/watch?v=" + video_id,
                        "text": snippet,
                    })
                return
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for value in node:
                _walk(value)

    _walk(data.get("contents", {}))
    if not videos:
        return json.dumps({"results": []})
    return json.dumps({"results": videos[:max_results]})


BOILERPLATE_RE = re.compile(
    r"jump to content|main menu|move to sidebar|hide navigation|navigation "
    r"menu|contents? \(top\)|random article|recent changes|upload file|"
    r"create account|log in|donate|search appearance|search search|"
    r"edit links|featured content|current events|about wikipedia|"
    r"privacy policy|terms of use|cookie statement|advertisement|"
    r"affiliate|commission|disclosure|all rights reserved|subscribe|"
    r"sign up|sports betting|fitness testing|fitness resources|"
    r"deposit match|free spins|hot deals|welcome bonus|welcome player|"
    r"bingo|club deals|for other uses|disambiguation|redirect here|this article is about|"
    r"from wikipedia|the free encyclopedia|see also|references|"
    r"external links|further information|for other|archived from the "
    r"original|retrieved", re.IGNORECASE)
SEE_ALSO_RE = re.compile(r"\bsee\b [A-Z][\w ]+\.\s*$")


def split_sentences(text):
    """Sentence split that never breaks inside decimal numbers."""
    protected = re.sub(r"(\d)\.(\d)",
                       lambda m: m.group(1) + "\x00" + m.group(2), text)
    return [p.replace("\x00", ".")
            for p in re.split(r"(?<=[.!?])\s+", protected)]


def _too_numeric(fragment):
    tokens = fragment.split()
    if not tokens:
        return True
    numeric = sum(1 for t in tokens if any(c.isdigit() for c in t))
    return numeric / len(tokens) > 0.25


def _too_foreign(fragment):
    letters = [c for c in fragment if c.isalpha()]
    if not letters:
        return False
    non_ascii = sum(1 for c in letters if ord(c) > 127)
    return non_ascii / len(letters) > 0.15


def _is_infobox_noise(fragment):
    return "：" in fragment or re.match(r"^\d+：", fragment) is not None


def _clean_page_text(chunks):
    text = html.unescape(" ".join(chunks))
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^()]*[/ˈⓘ][^()]*\)", " ", text)
    text = text.replace("ⓘ", " ")
    text = re.sub(r"\s+", " ", text).strip()
    kept = []
    for fragment in split_sentences(text):
        fragment = fragment.strip()
        if (len(fragment) < 25 or BOILERPLATE_RE.search(fragment)
                or SEE_ALSO_RE.search(fragment) or _too_numeric(fragment)
                or _too_foreign(fragment) or _is_infobox_noise(fragment)):
            continue
        kept.append(fragment)
    return " ".join(kept) if kept else text


def fetch_url(url, max_chars=4000):
    if not url or not url.startswith(("http://", "https://")):
        return json.dumps({"error": "url must start with http:// or https://"})
    page = _fetch(url)
    extractor = _TextExtractor()
    try:
        extractor.feed(page)
    except Exception:
        pass
    return json.dumps({"url": url,
                       "text": _clean_page_text(extractor.chunks)[:max_chars]})
