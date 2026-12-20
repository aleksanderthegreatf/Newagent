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
    """Search YouTube via its public web-client endpoint. Video titles are
    live and current, so they act as a fresh-news signal."""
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


WIKIDATA_PROPS = {
    "P2044": "elevation above sea level",
    "P2043": "length",
    "P2049": "width",
    "P1082": "population",
    "P571": "founded",
    "P582": "dissolved",
    "P585": "point in time",
    "P577": "publication date",
    "P36": "capital",
    "P17": "country",
    "P569": "date of birth",
    "P570": "date of death",
    "P50": "author",
    "P170": "creator",
    "P57": "director",
    "P112": "founded by",
    "P127": "owned by",
    "P159": "headquarters location",
    "P169": "chief executive officer",
    "P488": "chairperson",
    "P137": "operator",
    "P138": "named after",
    "P279": "instance of",
    "P31": "type of",
}
UNITS = {"Q11573": "metre", "Q828224": "kilometre", "Q11570": "kilogram"}


def _wd_api(params):
    url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(
        dict(params, format="json"))
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (compatible; ai-agent/0.1)"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def wikidata_search(query, max_results=1):
    """Structured facts from Wikidata: exact numbers for measurements,
    dates, populations and similar attributes."""
    if not query or not query.strip():
        return json.dumps({"results": []})
    try:
        found = _wd_api({"action": "wbsearchentities", "search": query,
                         "language": "en", "limit": 1}).get("search", [])
        if not found:
            return json.dumps({"results": []})
        entity = found[0]
        data = _wd_api({"action": "wbgetentities", "ids": entity["id"],
                        "props": "claims", "languages": "en"})
        claims = data.get("entities", {}).get(entity["id"], {}).get(
            "claims", {})
    except Exception:
        return json.dumps({"results": []})
    facts = []
    entity_refs = []
    for prop_id, label in WIKIDATA_PROPS.items():
        for snak in claims.get(prop_id, [])[:1]:
            mainsnak = snak.get("mainsnak", {})
            if mainsnak.get("snaktype") != "value":
                continue
            value = mainsnak.get("datavalue", {}).get("value")
            rendered = _render_wikidata_value(value)
            if rendered is None:
                continue
            if isinstance(rendered, tuple):
                entity_refs.append(rendered[1])
                rendered = rendered[0]
            facts.append(f"{label}: {rendered}")
    text = "; ".join(facts[:8])
    if entity_refs:
        try:
            labels = _wd_api({"action": "wbgetentities",
                              "ids": "|".join(entity_refs[:8]),
                              "props": "labels", "languages": "en"})
            for qid, ent in labels.get("entities", {}).items():
                name = ent.get("labels", {}).get("en", {}).get("value")
                if name:
                    text = text.replace(f"(value {qid})", f"{name}")
        except Exception:
            pass
    if not text:
        return json.dumps({"results": []})
    return json.dumps({"results": [{
        "title": entity.get("label", entity["id"]),
        "url": "https://www.wikidata.org/wiki/" + entity["id"],
        "text": text,
    }][:max_results]})


def _render_wikidata_value(value):
    if isinstance(value, dict):
        if "amount" in value:
            amount = value["amount"].lstrip("+")
            unit = value.get("unit", "").rsplit("/", 1)[-1]
            unit_name = UNITS.get(unit)
            return f"{amount} {unit_name}" if unit_name else amount
        if "time" in value:
            return value["time"][:5].lstrip("+")
        if "id" in value:
            return f"(value {value['id']})", value["id"]
        if "text" in value:
            return value["text"]
        return None
    if isinstance(value, str):
        return value
    return None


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
LIST_JUNK_RE = re.compile(
    r"^\s*[*↑•]\s|^listed below|^the following|^\s*1 2 |^\s*abc\b|"
    r"^notes?\b|^references?\b|^external links|^bibliography", re.IGNORECASE)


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
                or _too_foreign(fragment) or _is_infobox_noise(fragment)
                or LIST_JUNK_RE.search(fragment)):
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


WEATHER_RE = re.compile(
    r"\b(weather|temperature|forecast|rain|raining|rainy|sunny|snow|"
    r"windy|humid|hot|cold)\b", re.IGNORECASE)
SPORTS_RE = re.compile(
    r"\b(score|scores|match|matches|game|fixture|fixtures|kick.?off|"
    r"league|cup|vs|versus|fc|united|city|nba|nfl|nhl|mlb|premier|"
    r"laliga|liga|serie|bundesliga|soccer|football|basketball|"
    r"baseball|hockey|cricket|tennis|afcon|world.?cup)\b", re.IGNORECASE)
_WEATHER_STOP = re.compile(
    r"\b(what|whats|is|the|like|in|at|for|today|tonight|now|current|"
    r"temperature|forecast|weather|right|tell|me|about|there|a)\b",
    re.IGNORECASE)
_SPORTS_STOP = re.compile(
    r"\b(what|whats|was|is|the|score|scores|last|latest|recent|match|"
    r"matches|game|of|did|win|won|next|fixture|fixtures|result|results|"
    r"when|does|play|playing|today|tonight|news|about|for|vs|versus|a)\b",
    re.IGNORECASE)
_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    66: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    80: "light showers", 81: "showers", 82: "heavy showers",
    95: "thunderstorm", 96: "thunderstorm with hail",
    99: "severe thunderstorm",
}


def _get_json(url, timeout=12):
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (compatible; ai-agent/0.1)"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def weather_search(query, max_results=1):
    """Current conditions from Open-Meteo (free, key-free)."""
    if not WEATHER_RE.search(query or ""):
        return json.dumps({"results": []})
    place = _WEATHER_STOP.sub(" ", query or "").strip(" ,.?!:")
    place = " ".join(place.split()[:4])
    if not place:
        return json.dumps({"results": []})
    try:
        geo = _get_json("https://geocoding-api.open-meteo.com/v1/search?"
                        + urllib.parse.urlencode({"name": place, "count": 1}))
        hits = geo.get("results") or []
        if not hits:
            return json.dumps({"results": []})
        spot = hits[0]
        name = ", ".join(x for x in (spot.get("name"), spot.get("country"))
                         if x)
        current = _get_json(
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": spot["latitude"],
                "longitude": spot["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m",
            })).get("current", {})
    except Exception:
        return json.dumps({"results": []})
    temp = current.get("temperature_2m")
    if temp is None:
        return json.dumps({"results": []})
    sky = _WMO.get(current.get("weather_code"), "")
    text = (f"Weather in {name}: {temp}°C"
            + (f", {sky}" if sky else "")
            + f", wind {current.get('wind_speed_10m', '?')} km/h")
    return json.dumps({"results": [{
        "title": f"Weather in {name}",
        "url": "https://open-meteo.com",
        "text": text,
    }][:max_results]})


def sports_search(query, max_results=2):
    """Recent results and upcoming fixtures from TheSportsDB (free key)."""
    if not SPORTS_RE.search(query or ""):
        return json.dumps({"results": []})
    team = re.sub(r"[^a-z0-9 ]", " ", (query or "").lower())
    team = _SPORTS_STOP.sub(" ", team)
    team = " ".join(team.split()[:4])
    if not team:
        return json.dumps({"results": []})
    api = "https://www.thesportsdb.com/api/v1/json/123/"
    try:
        found = (_get_json(api + "searchteams.php?t="
                           + urllib.parse.quote(team)).get("teams") or [])
        if not found:
            return json.dumps({"results": []})
        club = found[0]
        name = club.get("strTeam") or team
        team_id = club.get("idTeam")
        bits = []
        if team_id:
            past = (_get_json(api + "eventslast.php?id=" + team_id,
                              timeout=10).get("results") or [])
            if past:
                ev = past[0]
                bits.append(
                    f"last result: {ev.get('strEvent')} "
                    f"{ev.get('intHomeScore')}-{ev.get('intAwayScore')} "
                    f"({ev.get('dateEvent')})")
            nxt = (_get_json(api + "eventsnext.php?id=" + team_id,
                             timeout=10).get("events") or [])
            if nxt:
                ev = nxt[0]
                when = ev.get("strTimestamp") or ev.get("dateEvent") or ""
                bits.append(f"next fixture: {ev.get('strEvent')} ({when})")
    except Exception:
        return json.dumps({"results": []})
    if not bits:
        return json.dumps({"results": []})
    return json.dumps({"results": [{
        "title": name,
        "url": club.get("strWebsite") or "https://www.thesportsdb.com",
        "text": f"{name}: " + "; ".join(bits),
    }][:max_results]})
