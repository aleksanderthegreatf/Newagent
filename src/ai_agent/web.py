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


def web_search(query, max_results=5):
    if not query or not query.strip():
        return json.dumps({"error": "empty query"})
    page = _fetch(
        "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
    )
    results = []
    seen = set()
    for match in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                             page, flags=re.S):
        url = urllib.parse.unquote(match.group(1))
        title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
        if url.startswith("//duckduckgo.com/l/?uddg="):
            url = url.split("uddg=")[1].split("&")[0]
            url = urllib.parse.unquote(url)
        if not url.startswith(("http://", "https://")):
            continue
        if "duckduckgo.com" in url or url in seen:
            continue
        seen.add(url)
        results.append({"title": title, "url": url})
        if len(results) >= max_results:
            break
    if not results:
        return json.dumps({"results": [], "note": "no results parsed"})
    return json.dumps({"results": results})


def fetch_url(url, max_chars=4000):
    if not url or not url.startswith(("http://", "https://")):
        return json.dumps({"error": "url must start with http:// or https://"})
    page = _fetch(url)
    extractor = _TextExtractor()
    try:
        extractor.feed(page)
    except Exception:
        pass
    text = html.unescape(" ".join(extractor.chunks))
    text = re.sub(r"\s+", " ", text).strip()
    return json.dumps({"url": url, "text": text[:max_chars]})
