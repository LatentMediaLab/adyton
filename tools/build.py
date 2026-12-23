"""Turn corpus/raw/ into training text.

    python3 -I tools/build.py

Writes
  corpus/clean/<tradition>/<id>.txt   one cleaned text per source
  corpus/corpus.jsonl                 the same text in chunks, with metadata
  README.md                           the source table between the markers

Cleaning keeps the words that are said or sung in worship and drops the
scholarly apparatus around them: prefaces, footnotes, page numbers, running
heads, indexes. Per-source rules live in corpus/sources.toml.
"""
from __future__ import annotations

import html
import json
import re
import sys
import tomllib
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "corpus" / "sources.toml"
RAW = ROOT / "corpus" / "raw"
CLEAN = ROOT / "corpus" / "clean"
JSONL = ROOT / "corpus" / "corpus.jsonl"
README = ROOT / "README.md"

CHUNK_CHARS = 6000  # about 1,500 tokens


# --- HTML to text ---------------------------------------------------------------

BLOCK = {"p", "div", "br", "li", "ul", "ol", "dd", "dt", "dl", "tr", "table", "blockquote",
         "h1", "h2", "h3", "h4", "h5", "h6", "pre", "hr", "center", "section", "poem"}
SKIP_TAGS = {"script", "style", "head", "title", "noscript", "sup"}
SKIP_CLASSES = {
    "reference", "references", "reflist", "mw-references-wrap", "mw-editsection", "noprint",
    "ws-noexport", "pagenum", "ws-pagenum", "licenseContainer", "wst-header", "wst-license",
    "footnote", "footnote-marker", "mw-cite-backlink", "error", "wst-sidenote-outer",
}
SKIP_IDS = {"headertemplate", "footer", "toc"}


VOID = {"br", "hr", "img", "meta", "link", "input", "wbr", "area", "base", "col", "source"}
PARA = {"p", "h1", "h2", "h3", "h4", "table", "blockquote", "poem"}


class _Text(HTMLParser):
    """Visible text, with blank lines between blocks; skips notes and page furniture."""

    def __init__(self, skip_classes: set[str] = frozenset()) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, this element is skipped)
        self.skip_classes = SKIP_CLASSES | set(skip_classes)

    @property
    def skipping(self) -> bool:
        return any(s for _, s in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in VOID:
            if tag in ("br", "hr") and not self.skipping:
                self.out.append("\n")
            return
        classes = set((a.get("class") or "").split())
        skip = (tag in SKIP_TAGS or bool(classes & self.skip_classes) or a.get("id") in SKIP_IDS
                or "display:none" in (a.get("style") or "").replace(" ", ""))
        if tag in BLOCK and not self.skipping:
            self.out.append("\n\n" if tag in PARA else "\n")
        self.stack.append((tag, skip))

    def handle_endtag(self, tag):
        # pop to the matching open tag (HTML in the wild is not always balanced)
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break
        if tag in BLOCK and not self.skipping:
            self.out.append("\n\n" if tag in PARA else "\n")

    def handle_data(self, data):
        if not self.skipping:
            self.out.append(data)


def html_to_text(s: str, skip_classes=frozenset()) -> str:
    p = _Text(skip_classes)
    p.feed(s)
    p.close()
    text = "".join(p.out).replace("\xa0", " ")
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


# --- generic cleaning ---------------------------------------------------------------

def gutenberg_body(t: str) -> str:
    a = re.search(r"^\*\*\* ?START OF.*$", t, re.M)
    b = re.search(r"^\*\*\* ?END OF.*$", t, re.M)
    t = t[a.end() if a else 0: b.start() if b else len(t)]
    t = re.sub(r"^End of (the )?Project Gutenberg.*$", "", t, flags=re.M | re.I)
    # the volunteers' credit at the top ("Produced by ... Distributed Proofreaders")
    t = re.sub(r"\A\s*(Produced by|E-text prepared by|This e-?text|Transcribed from).*?(\n\s*\n)", "",
               t, count=1, flags=re.S | re.I)
    return t


def drop_bracket_blocks(t: str, words: str, limit: int = 20000) -> str:
    """Remove [Footnote ...], [Illustration ...] etc., which may span lines and nest.
    A bracket with no close within `limit` characters is left alone."""
    out, i = [], 0
    pat = re.compile(r"\[(?:" + words + r")", re.I)
    while True:
        m = pat.search(t, i)
        if not m:
            out.append(t[i:])
            return "".join(out)
        depth, j, end = 0, m.start(), min(len(t), m.start() + limit)
        while j < end:
            if t[j] == "[":
                depth += 1
            elif t[j] == "]":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= end:  # unbalanced: keep it
            out.append(t[i:m.end()])
            i = m.end()
            continue
        out.append(t[i:m.start()])
        i = j + 1


def unwrap(t: str) -> str:
    """Join hard-wrapped prose lines; leave verse and short lines as they are."""
    paras = re.split(r"\n{2,}", t)
    out = []
    for p in paras:
        lines = p.split("\n")
        if len(lines) > 1:
            # wrapped prose: each line ended because the next word would not have fitted
            width = max(len(l) for l in lines)
            fits = [len(a) + 1 + len(b.split(" ")[0]) > width - 3 for a, b in zip(lines, lines[1:])]
            wrapped = width >= 55 and sum(fits) >= 0.8 * len(fits)
            if wrapped:
                joined = lines[0]
                for l in lines[1:]:
                    if joined.endswith("-") and not joined.endswith("--") and l[:1].islower():
                        joined = joined[:-1] + l.lstrip()
                    else:
                        joined += " " + l.lstrip()
                p = joined
        out.append(p)
    return "\n\n".join(out)


def tidy(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)
    t = re.sub(r"^[ \t]+", "", t, flags=re.M)
    t = re.sub(r"(?<=\S)[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip() + "\n"


def span(t: str, start: str, end: str, sid: str) -> str:
    m = re.search(start, t, re.M)
    if not m:
        raise ValueError(f"{sid}: start pattern not found: {start}")
    k = t.find("\n", m.end())  # look for the end from the next line on
    k = len(t) if k < 0 else k
    n = re.search(end, t[k:], re.M)
    if not n:
        raise ValueError(f"{sid}: end pattern not found after start: {end}")
    return t[m.start():k + n.start()]


def apply_rules(t: str, src: dict) -> str:
    if "keep" in src:  # several [start, end] spans, joined
        t = "\n\n".join(span(t, a, b, src["id"]) for a, b in src["keep"])
    if "start" in src:
        m = re.search(src["start"], t, re.M)
        if not m:
            raise ValueError(f"{src['id']}: start pattern not found: {src['start']}")
        t = t[m.start():]
    if "end" in src:
        m = re.search(src["end"], t, re.M)
        if not m:
            raise ValueError(f"{src['id']}: end pattern not found: {src['end']}")
        t = t[:m.start()]
    for a, b in src.get("cut", []):  # remove every span from a to b (b excluded)
        while (m := re.search(a, t, re.M)):
            n = re.search(b, t[m.end():], re.M)
            t = t[:m.start()] + (t[m.end() + n.start():] if n else "")
    for pat in src.get("drop", []):
        t = re.sub(pat, "", t, flags=re.M)
    for pat, repl in src.get("replace", []):
        t = re.sub(pat, repl, t, flags=re.M)
    return t


# --- per-kind extraction ---------------------------------------------------------------

def from_gutenberg(src: dict, raw: Path) -> str:
    t = (raw / f"pg{src['gutenberg']}.txt").read_text(encoding="utf-8-sig")
    t = gutenberg_body(t)
    t = drop_bracket_blocks(t, r"Footnote|Illustration|Transcriber|Sidenote|Note:|Pg ?\d")
    t = drop_bracket_blocks(t, r"\d+\.\s", limit=8000)       # Legge-style [1. note ... 2. note]
    # notes set as their own paragraph: "  [12] text..." (indented) or "[FN#12] text..."
    t = re.sub(r"^[ \t]+\[\d+\][^\n]*(?:\n[ \t]+\S[^\n]*)*", "", t, flags=re.M)
    t = re.sub(r"^\[(?:FN#)?\d+\][^\n]*(?:\n(?![ \t]*\n)[^\n]*)*", "", t, flags=re.M)
    t = re.sub(r"\[FN#\w+\]", "", t)
    t = re.sub(r"\(Transcriber['’]s [Nn]ote:[^)]{0,400}\)", "", t)
    # transcribers' corrections: "♦ “Puddha-way” replaced with “Buddha-way”"
    t = re.sub(r"^♦ .*replaced with.*$", "", t, flags=re.M).replace("♦", "")
    t = re.sub(r"_?\[(?:\d+|[A-Z]|[a-z]|\*+)\]_?", "", t)    # footnote anchors, _[1]_ too
    t = re.sub(r"^\{\d+\}$", "", t, flags=re.M)              # {12} page numbers
    t = re.sub(r"(?<![A-Za-z0-9_])_([^_\n][^_]*?)_(?!_)", r"\1", t)  # _italics_, _Khu_s
    t = re.sub(r"(?<![_\w])_(?=\w)|(?<=\w)_(?![_\w])", "", t)  # unpaired italic marks
    t = re.sub(r"=([^=\n]+)=", r"\1", t)                     # =bold=
    return t


def from_html_files(src: dict, raw: Path) -> str:
    parts = []
    for f in sorted(raw.glob("*.htm*")):
        b = f.read_bytes()
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:  # older sites (avesta.org) are Windows-1252
            s = b.decode("cp1252", errors="replace")
        parts.append(html_to_text(s, set(src.get("skip_classes", []))))
    return "\n\n".join(parts)


def from_text_files(src: dict, raw: Path) -> str:
    return "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(raw.glob("*.txt")))


def strip_sefaria_html(s: str) -> str:
    # footnotes are <sup class="footnote-marker"> + <i class="footnote"> (which may nest <i>)
    return " ".join(html_to_text(s).split("\n")).strip() if "<" in s else html.unescape(s).strip()


def from_sefaria(src: dict, raw: Path) -> str:
    d = json.loads((raw / "version.json").read_text(encoding="utf-8"))
    cfg = src["sefaria"]
    skip = {tuple(s.split("/")) for s in cfg.get("skip", [])}
    label = cfg.get("chapter_label")  # e.g. "Psalm": number the top-level chapters
    out: list[str] = []

    def walk(node, path: list[str]):
        if any(tuple(path[:len(s)]) == s for s in skip):
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k and has_text(v):
                    out.append("\n\n" + (k if not k.isdigit() else "") + "\n")
                walk(v, path + [k])
        elif isinstance(node, list):
            for i, v in enumerate(node, 1):
                if label and not path and has_text(v):
                    out.append(f"\n\n{label} {i}\n")
                walk(v, path + [str(i)] if label and not path else path)
                if isinstance(v, str) and v.strip():
                    out.append("\n")
            out.append("\n")
        elif isinstance(node, str) and node.strip():
            out.append(strip_sefaria_html(node))

    walk(d["text"], [])
    return "".join(out)


def has_text(node) -> bool:
    if isinstance(node, str):
        return bool(node.strip())
    if isinstance(node, dict):
        return any(has_text(v) for v in node.values())
    if isinstance(node, list):
        return any(has_text(v) for v in node)
    return False


def from_suttacentral(src: dict, raw: Path) -> str:
    parts = []
    for uid in src["suttacentral"]["uids"]:
        d = json.loads((raw / f"{uid}.json").read_text(encoding="utf-8"))
        tr, tmpl = d["translation_text"], d.get("html_text", {})
        # the :0.x segments are headers (collection, chapter, title); keep only the last
        heads = [k for k in d["keys_order"] if re.search(r":0\.\d+$", k)]
        h = []
        for key in d["keys_order"]:
            seg = tr.get(key, "").strip()
            if not seg or (key in heads and key != heads[-1]):
                continue
            if heads and key == heads[-1]:
                seg = re.sub(r"^\d+\.\s*", "", seg)  # "1. Pairs" -> "Pairs"
            h.append(tmpl.get(key, "{}").replace("{}", seg + " "))  # segments are already HTML
        parts.append(html_to_text("".join(h)).strip())
    return "\n\n\n".join(parts)


def from_wikisource(src: dict, raw: Path) -> str:
    # batches of transcluded pages are separated by <h1>Page/Title</h1> (see fetch.py)
    parts = []
    for f in sorted(raw.glob("*.html")):
        s = f.read_text(encoding="utf-8", errors="replace")
        s = re.sub(r"<h1[^>]*>.*?</h1>", "<hr>", s, flags=re.S)
        parts.append(html_to_text(s, set(src["wikisource"].get("skip_classes", []))))
    return "\n\n".join(parts)


EXTRACT = {
    "gutenberg": from_gutenberg,
    "wikisource": from_wikisource,
    "sefaria": from_sefaria,
    "suttacentral": from_suttacentral,
}


def extract(src: dict, raw: Path) -> str:
    for k, fn in EXTRACT.items():
        if k in src:
            return fn(src, raw)
    if any(u.endswith(".txt") for u in src["urls"]):
        return from_text_files(src, raw)
    return from_html_files(src, raw)


# --- named filters for sources that need more than start/end/drop ----------------------

def f_quran_pickthall(t: str) -> str:
    out, sura = [], None
    for m in re.finditer(r"^(\d{3})\.(\d{3})\n(.*?)(?=^\d{3}\.\d{3}\n|\Z)", t, re.M | re.S):
        s, block = int(m.group(1)), m.group(3)
        p = re.search(r"^P: (.*?)(?=\n\n|^[YS]: |\Z)", block, re.M | re.S)
        if not p:
            continue
        if s != sura:
            sura = s
            out.append(f"\n\nSurah {s}\n")
        out.append(" ".join(p.group(1).split()) + "\n")
    return "".join(out)


RUNNING_HEAD = re.compile(
    r"^[\d\s]*(KALPA|LIVES\s+OF\s+THE|LIST\s+OF\s+THE|RULES\s+FOR|BOOK\s+[IV]+,?\s+LECTURE|"
    r"INTRODUCTION|ÂKÂRÂNGA|AKARANGA)\b.{0,40}?[\d\s.]*$")
FOOTNOTE_START = re.compile(
    r"^([\^*'\-]|\d{1,2}|[a-z])?\s*(Cf\.|Comp\.|See |Lit\.|Literally|Or,? |I\. ?e\.|Viz\.|Add |Read |"
    r"Compare|According|The commentat|This |These |That is|Scil\.|Here |Ya\w*\.|Probably|In the text)")


def f_ocr_sbe(t: str) -> str:
    """OCR of a Sacred Books of the East volume: drop running heads and page-bottom
    footnotes, join lines and the paragraphs a page break split, tidy the
    italic transliterations the OCR turned into punctuation."""
    paras = []
    for block in re.split(r"\n\s*\n", t):
        lines = [re.sub(r"\s{2,}", " ", l).strip() for l in block.strip().split("\n")]
        lines = [l for l in lines if l]
        if not lines:
            continue
        text = lines[0]
        for l in lines[1:]:
            if text.endswith("-") and l[:1].islower():
                text = text[:-1] + l
            else:
                text += " " + l
        if RUNNING_HEAD.match(text) and len(text) < 70:
            continue
        if text.startswith("^") or FOOTNOTE_START.match(text) and len(text) < 600:
            continue
        if len(text) <= 3 or re.fullmatch(r"[\W\d_]+", text):
            continue
        paras.append(text)
    merged: list[str] = []
    for p in paras:  # rejoin paragraphs that a page break split
        if merged and not re.search(r"[.!?'\")\]:;]$", merged[-1]) and p[:1].islower():
            merged[-1] = (merged[-1][:-1] + p) if merged[-1].endswith("-") else merged[-1] + " " + p
        else:
            merged.append(p)
    t = "\n\n".join(merged)
    t = t.replace("^", "")
    t = re.sub(r"(?<=[A-Za-z])[/;?£>}{\[\]\d]+(?=[A-Za-z])", "", t)  # Brahma/^i -> Brahmai
    t = re.sub(r"\s*\((?:\d{1,3}|[il1]{1,3})\)", "", t)                 # (12) paragraph numbers
    t = re.sub(r" {2,}", " ", t)
    return t


def f_verse_then_commentary(t: str) -> str:
    """Paramananda's Upanishads: a numeral, one paragraph of verse, then his commentary.
    Keep the titles, the peace chants and the verses; drop introductions and commentary."""
    out, mode = [], "skip"
    for p in re.split(r"\n\s*\n", t):
        p = p.strip()
        if not p:
            continue
        if re.fullmatch(r"[IVXL]+", p):
            mode = "verse"
        elif p == "Peace Chant":
            out.append("\n" + p)
            mode = "chant"
        elif re.fullmatch(r"[\w\- ]*Upanishad", p) or re.fullmatch(r"Part \w+", p):
            if not (out and out[-1].strip() == p):
                out.append("\n\n" + p)
            mode = "skip"
        elif mode == "verse":
            out.append(p)
            mode = "skip"
        elif mode == "chant":
            out.append(p)
            if "PEACE!" in p:
                mode = "skip"
    return "\n\n".join(out)


FILTERS = {
    "quran_pickthall": f_quran_pickthall,
    "ocr_sbe": f_ocr_sbe,
    "verse_then_commentary": f_verse_then_commentary,
}


# --- build --------------------------------------------------------------------------------

def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def clean_source(src: dict) -> str:
    raw = RAW / src["id"]
    if not (raw / ".done").exists():
        raise FileNotFoundError(f"{src['id']}: not fetched (run tools/fetch.py)")
    t = extract(src, raw)
    t = t.replace("\r\n", "\n")
    if "filter" in src:
        t = FILTERS[src["filter"]](t)
    t = apply_rules(tidy(t), src)  # rules see lines without indentation
    t = tidy(t)
    if src.get("unwrap", True):
        t = unwrap(t)
    return tidy(t)


def chunks(text: str, size: int = CHUNK_CHARS):
    buf, n = [], 0
    for para in re.split(r"\n{2,}", text):
        if n + len(para) > size and buf:
            yield "\n\n".join(buf)
            buf, n = [], 0
        while len(para) > size * 1.5:  # a single huge paragraph: split on lines
            cut = para.rfind("\n", 0, size)
            cut = cut if cut > 0 else para.rfind(" ", 0, size)
            yield para[:cut].strip()
            para = para[cut:].strip()
        buf.append(para)
        n += len(para) + 2
    if buf:
        yield "\n\n".join(buf)


def words(t: str) -> int:
    return len(t.split())


def readme_table(sources: list[dict], counts: dict[str, int]) -> str:
    rows = ["| Tradition | Text | Translator / editor | Date | Licence | Words | Source |",
            "|---|---|---|---|---|---:|---|"]
    for s in sources:
        trad = s["tradition"] + (f" ({s['branch']})" if s.get("branch") else "")
        note = f"<br>*{s['notes']}*" if s.get("notes") else ""
        rows.append(f"| {trad} | **{s['title']}**{note} | {s['by']} | {s['year']} | {s['license']} "
                    f"| {counts.get(s['id'], 0):,} | <{s['url']}> |")
    by_trad: dict[str, int] = {}
    for s in sources:
        by_trad[s["tradition"]] = by_trad.get(s["tradition"], 0) + counts.get(s["id"], 0)
    total = sum(by_trad.values())
    summary = ["| Tradition | Words | Share |", "|---|---:|---:|"]
    for k, v in sorted(by_trad.items(), key=lambda x: -x[1]):
        summary.append(f"| {k} | {v:,} | {100 * v / total:.1f}% |")
    summary.append(f"| **Total** | **{total:,}** | |")
    return "\n".join(rows) + "\n\n" + "\n".join(summary) + "\n"


def update_readme(table: str) -> None:
    start, end = "<!-- sources:start -->", "<!-- sources:end -->"
    text = README.read_text(encoding="utf-8") if README.exists() else f"{start}\n{end}\n"
    if start not in text:
        text += f"\n{start}\n{end}\n"
    a, b = text.index(start) + len(start), text.index(end)
    README.write_text(text[:a] + "\n" + table + text[b:], encoding="utf-8")


def main(argv: list[str]) -> int:
    sources = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["source"]
    only = set(argv)
    counts: dict[str, int] = {}
    failed = []
    for src in sources:
        out = CLEAN / slug(src["tradition"]) / f"{src['id']}.txt"
        if only and src["id"] not in only:
            if out.exists():
                counts[src["id"]] = words(out.read_text(encoding="utf-8"))
            continue
        try:
            text = clean_source(src)
        except Exception as e:
            print(f"  FAILED {src['id']}: {e}")
            failed.append(src["id"])
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        counts[src["id"]] = words(text)
        print(f"  {counts[src['id']]:>9,} words  {src['id']}")

    with JSONL.open("w", encoding="utf-8") as f:
        for src in sources:
            path = CLEAN / slug(src["tradition"]) / f"{src['id']}.txt"
            if not path.exists():
                continue
            for i, c in enumerate(chunks(path.read_text(encoding="utf-8"))):
                f.write(json.dumps({
                    "id": f"{src['id']}-{i:04d}", "source": src["id"],
                    "tradition": src["tradition"], "branch": src.get("branch", ""),
                    "title": src["title"], "license": src["license"], "text": c,
                }, ensure_ascii=False) + "\n")

    update_readme(readme_table(sources, counts))
    print(f"total {sum(counts.values()):,} words; wrote {JSONL.relative_to(ROOT)} and README table")
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
