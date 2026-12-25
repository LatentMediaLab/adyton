"""Download every source in corpus/sources.toml into corpus/raw/<id>/.

    python3 -I tools/fetch.py              # everything not yet downloaded
    python3 -I tools/fetch.py quran-pickthall rigveda-griffith
    python3 -I tools/fetch.py --force ...  # download again

Only the standard library. Each host gets a polite pause between requests, and
Wikimedia's API is asked for whole page ranges at once rather than page by page.
Sources with language = "ja" read Japanese Wikisource; Aozora Bunko and the
National Diet Library's OCR full text are also supported.
"""
from __future__ import annotations

import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "corpus" / "sources.toml"
RAW = ROOT / "corpus" / "raw"

UA = "adyton-corpus/0.1 (educational research; python-urllib)"
PAUSE = {  # seconds between requests to one host
    "en.wikisource.org": 5.0,
    "ja.wikisource.org": 8.0,  # rate-limits sooner than English Wikisource
    "www.aozora.gr.jp": 3.0,
    "lab.ndl.go.jp": 3.0,
    "www.gutenberg.org": 2.0,
    "www.sefaria.org": 1.0,
    "suttacentral.net": 1.0,
    "www.avesta.org": 2.0,
    "archive.org": 2.0,
}
_last: dict[str, float] = {}


def get(url: str, data: dict | None = None, tries: int = 6) -> bytes:
    host = urllib.parse.urlparse(url).hostname or ""
    wait = PAUSE.get(host, 2.0) - (time.time() - _last.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    body = urllib.parse.urlencode(data).encode() if data else None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = r.read()
            _last[host] = time.time()
            if host.endswith("wikisource.org") and out.startswith(b"You are making too many requests"):
                raise urllib.error.HTTPError(url, 429, "rate limited", None, None)
            return out
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            delay = 15 * (attempt + 1)
        except (urllib.error.URLError, TimeoutError):
            delay = 10 * (attempt + 1)
        _last[host] = time.time()
        print(f"    retrying in {delay}s: {url[:100]}", flush=True)
        time.sleep(delay)
    raise RuntimeError(f"gave up on {url}")


# --- Wikisource -------------------------------------------------------------

def ws(params: dict, post: bool = False, lang: str = "en") -> dict:
    api = f"https://{lang}.wikisource.org/w/api.php"
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    if post:
        d = json.loads(get(api, data=params))
    else:
        d = json.loads(get(api + "?" + urllib.parse.urlencode(params)))
    if "error" in d:
        raise RuntimeError(f"wikisource: {d['error'].get('info')}")
    return d


class TooLarge(RuntimeError):
    """The wiki left part of a render out: it hit MediaWiki's post-expand include size limit."""


def checked(html: str, label: str) -> str:
    # MediaWiki drops whatever is past the limit and leaves only this comment behind
    if "post-expand include size too large" in html:
        raise TooLarge(f"wikisource: {label}: too large to render in one request")
    return html


def ws_render(wikitext: str, title: str, lang: str = "en") -> str:
    """Render a wikitext snippet (e.g. a <pages> range) to HTML, server-side."""
    d = ws({"action": "parse", "text": wikitext, "title": title, "contentmodel": "wikitext",
            "prop": "text", "disablelimitreport": 1, "disableeditsection": 1}, post=True, lang=lang)
    return checked(d["parse"]["text"], title)


def ws_page(title: str, lang: str = "en") -> str:
    d = ws({"action": "parse", "page": title, "prop": "text", "redirects": 1,
            "disablelimitreport": 1, "disableeditsection": 1}, lang=lang)
    return checked(d["parse"]["text"], title)


def ws_allpages(prefix: str, namespace: int = 0, lang: str = "en") -> list[str]:
    titles, cont = [], {}
    while True:
        d = ws({"action": "query", "list": "allpages", "apprefix": prefix,
                "apnamespace": namespace, "aplimit": 500, **cont}, lang=lang)
        titles += [p["title"] for p in d["query"]["allpages"]]
        if "continue" not in d:
            return titles
        cont = d["continue"]


def natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def ws_batch(titles: list[str], lang: str) -> list[tuple[list[str], str]]:
    """Several pages rendered in one request, each after an <h1> with its title.

    A batch too large for the wiki to render whole is split in half and retried, so the
    result is one or more (titles, html) pieces. A single page that is too large on its
    own is fetched as a page instead of transcluded."""
    if len(titles) == 1:
        return [(titles, f"<h1>{titles[0]}</h1>\n" + ws_page(titles[0], lang))]
    text = "\n\n".join(f"<h1>{t}</h1>\n{{{{:{t}}}}}" for t in titles)
    try:
        return [(titles, ws_render(text, titles[0], lang))]
    except TooLarge:
        half = len(titles) // 2
        return ws_batch(titles[:half], lang) + ws_batch(titles[half:], lang)


def fetch_wikisource(src: dict, out: Path) -> None:
    cfg = src["wikisource"]
    lang = src.get("language", "en")
    n = 0

    def save(html: str, label: str) -> None:
        nonlocal n
        n += 1
        (out / f"{n:04d}.html").write_text(f"<!-- {label} -->\n{html}", encoding="utf-8")
        print(f"    {n:04d} {label}", flush=True)

    pages = cfg.get("pages", [])
    if cfg.get("batch_pages"):  # one request per batch; build.py splits them again
        size = cfg["batch_pages"]
        for i in range(0, len(pages), size):
            for group, html in ws_batch(pages[i:i + size], lang):
                save(html, f"{group[0]} … {group[-1]}" if len(group) > 1 else group[0])
    else:
        for title in pages:
            save(f"<h1>{title}</h1>\n" + ws_page(title, lang), title)

    for scan in cfg.get("scans", []):
        index, first = scan["index"], scan["from"]
        last = scan.get("to")
        if last is None:  # every transcribed page of the scan
            pages = ws_allpages(index + "/", namespace=104)
            last = max(int(p.rsplit("/", 1)[1]) for p in pages)
        chunk = scan.get("chunk", 40)
        for a in range(first, last + 1, chunk):
            b = min(a + chunk - 1, last)
            save(ws_render(f'<pages index="{index}" from={a} to={b} />', index, lang), f"{index} {a}-{b}")

    if "prefix" in cfg:
        titles = [t for t in ws_allpages(cfg["prefix"], lang=lang) if re.search(cfg.get("match", ""), t)]
        titles.sort(key=natural)
        batch = cfg.get("batch", 40)
        for i in range(0, len(titles), batch):
            for group, html in ws_batch(titles[i:i + batch], lang):
                save(html, f"{group[0]} … {group[-1]}" if len(group) > 1 else group[0])


# --- other hosts ---------------------------------------------------------------

def fetch_gutenberg(src: dict, out: Path) -> None:
    n = src["gutenberg"]
    (out / f"pg{n}.txt").write_bytes(get(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt"))


def fetch_sefaria(src: dict, out: Path) -> None:
    """One text (title), or several books of the same version (titles), one file each."""
    cfg = src["sefaria"]
    for title in cfg.get("titles", [cfg.get("title")]):
        name = f'{title} - {cfg.get("language", "en")} - {cfg["version"]}'
        url = "https://www.sefaria.org/download/version/" + urllib.parse.quote(name) + ".json"
        (out / (f"{title}.json" if "titles" in cfg else "version.json")).write_bytes(get(url))


def fetch_suttacentral(src: dict, out: Path) -> None:
    cfg = src["suttacentral"]
    for uid in cfg["uids"]:
        url = f"https://suttacentral.net/api/bilarasuttas/{uid}/{cfg['translator']}?lang=en"
        d = json.loads(get(url))
        if not d.get("translation_text"):
            raise RuntimeError(f"suttacentral: no {cfg['translator']} translation for {uid}")
        (out / f"{uid}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def fetch_aozora(src: dict, out: Path) -> None:
    """Aozora Bunko's ruby-annotated text, as the zip it is published in (Shift_JIS inside)."""
    (out / "aozora.zip").write_bytes(get(src["aozora"]))


def fetch_ndl(src: dict, out: Path) -> None:
    """The National Diet Library's OCR full text of a digitised book, with line positions."""
    for vol in src["ndl"]:
        pid = vol["pid"]
        body = get(f"https://lab.ndl.go.jp/dl/api/book/fulltext-json/{pid}")
        if not json.loads(body).get("list"):
            raise RuntimeError(f"ndl: no full text for {pid}")
        (out / f"{pid}.json").write_bytes(body)


def fetch_urls(src: dict, out: Path) -> None:
    for i, url in enumerate(src["urls"], 1):
        ext = Path(urllib.parse.urlparse(url).path).suffix or ".html"
        (out / f"{i:04d}{ext}").write_bytes(get(url))


FETCHERS = {
    "gutenberg": fetch_gutenberg,
    "wikisource": fetch_wikisource,
    "sefaria": fetch_sefaria,
    "suttacentral": fetch_suttacentral,
    "aozora": fetch_aozora,
    "ndl": fetch_ndl,
    "urls": fetch_urls,
}


def kind_of(src: dict) -> str:
    for k in FETCHERS:
        if k in src:
            return k
    raise ValueError(f"{src['id']}: no fetch method")


def main(argv: list[str]) -> int:
    force = "--force" in argv
    wanted = [a for a in argv if not a.startswith("--")]
    sources = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["source"]
    unknown = set(wanted) - {s["id"] for s in sources}
    if unknown:
        print("unknown ids:", ", ".join(sorted(unknown)))
        return 2
    failed = []
    for src in sources:
        if wanted and src["id"] not in wanted:
            continue
        out = RAW / src["id"]
        done = out / ".done"
        if done.exists() and not force:
            continue
        print(f"[{kind_of(src)}] {src['id']}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            old.unlink()
        try:
            FETCHERS[kind_of(src)](src, out)
            done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        except Exception as e:  # keep going; report at the end
            print(f"    FAILED: {e}", flush=True)
            failed.append(src["id"])
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    print("all fetched")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
