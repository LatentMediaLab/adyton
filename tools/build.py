"""Turn corpus/raw/ into training text.

    python3 -I tools/build.py

Writes
  corpus/clean/<language>/<tradition>/<id>.txt   one cleaned text per source
  corpus/corpus.<language>.jsonl                 the same text in chunks, with metadata
  README.md                                      the source tables between the markers

Cleaning keeps the words that are said or sung in worship and drops the
scholarly apparatus around them: prefaces, footnotes, page numbers, running
heads, indexes. Per-source rules live in corpus/sources.toml.
"""
from __future__ import annotations

import html
import json
import re
import statistics
import sys
import tomllib
import unicodedata
import zipfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "corpus" / "sources.toml"
RAW = ROOT / "corpus" / "raw"
CLEAN = ROOT / "corpus" / "clean"
README = ROOT / "README.md"

LANGUAGES = {  # code: (name in the README, unit counted, chunk size in characters)
    "en": ("English", "Words", 6000),     # about 1,500 tokens
    "ja": ("Japanese", "Characters", 2000),  # about 1,500 tokens
}


def lang_of(src: dict) -> str:
    return src.get("language", "en")


def jsonl_path(lang: str) -> Path:
    return ROOT / "corpus" / f"corpus.{lang}.jsonl"


# --- HTML to text ---------------------------------------------------------------

BLOCK = {"p", "div", "br", "li", "ul", "ol", "dd", "dt", "dl", "tr", "table", "blockquote",
         "h1", "h2", "h3", "h4", "h5", "h6", "pre", "hr", "center", "section", "poem"}
SKIP_TAGS = {"script", "style", "head", "title", "noscript", "sup", "rt", "rp"}  # rt/rp: furigana
SKIP_CLASSES = {
    "reference", "references", "reflist", "mw-references-wrap", "mw-editsection", "noprint",
    "ws-noexport", "pagenum", "ws-pagenum", "licenseContainer", "wst-header", "wst-license",
    "footnote", "footnote-marker", "mw-cite-backlink", "error", "wst-sidenote-outer",
    "similar", "sisitem", "mbox-text", "mbox-image",  # ja: other-versions hatnote, sister links, notices
}
SKIP_IDS = {"headertemplate", "footer", "toc", "navigationHeader", "navigationNotes"}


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
    t = re.sub(r"[ \t\u3000]+$", "", t, flags=re.M)  # u3000: Japanese full-width space
    t = re.sub(r"^[ \t\u3000]+", "", t, flags=re.M)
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


HEADING = re.compile(r'(?:<div class="mw-heading[^"]*">\s*)?<h([1-6])\b[^>]*>(.*?)</h\1>(?:\s*</div>)?', re.S)


def drop_sections(s: str, pattern: str | None) -> str:
    """Remove each section whose heading matches `pattern`, with its subsections.
    Pages are separated by <h1> (see fetch.py), so a new page ends a dropped section."""
    heads = list(HEADING.finditer(s)) if pattern else []
    if not heads:
        return s
    out, cut = [s[:heads[0].start()]], None
    for k, m in enumerate(heads):
        level = int(m.group(1))
        title = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        body = s[m.start():heads[k + 1].start() if k + 1 < len(heads) else len(s)]
        if cut is not None and level > cut:
            continue
        cut = level if level > 1 and re.search(pattern, title) else None
        if cut is None:
            out.append(body)
    return "".join(out)


# Page furniture that has no class to skip it by (mostly Japanese Wikisource): breadcrumbs,
# the licence table of translated works, and editors' notes on how the text was transcribed.
WS_CHROME = [
    r"^[Ww]ikisource:.*$", r"^(<[^<\s]+)+$",
    r"^この文書は翻訳文であり.*$", r"^(原文|翻訳文):$",
    r"^註: この文書ではルビが使用されています.*$", r"^変体仮名は現在用いられる仮名に改めています。$",
    r"^底本[:：].*$", r"^この項目は、書きかけの項目です.*$",
]


def from_wikisource(src: dict, raw: Path) -> str:
    # pages are separated by <h1>Page title</h1> (see fetch.py). drop_sections is one
    # pattern for every page, or a table of patterns keyed by page title.
    cfg = src["wikisource"]
    rule = cfg.get("drop_sections")
    parts = []
    for f in sorted(raw.glob("*.html")):
        pieces = re.split(r"(<h1[^>]*>.*?</h1>)", f.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        title, out = "", []
        for piece in pieces:
            if piece.startswith("<h1"):
                title = re.sub(r"<[^>]+>", "", piece).strip()
                out.append("<hr>")
            else:
                out.append(drop_sections(piece, rule.get(title) if isinstance(rule, dict) else rule))
        parts.append(html_to_text("".join(out), set(cfg.get("skip_classes", []))))
    t = "\n\n".join(parts)
    for pat in WS_CHROME:
        t = re.sub(pat, "", t, flags=re.M)
    return re.sub(r"[〔［]ママ[〕］]", "", t)  # transcribers' "sic"


def from_aozora(src: dict, raw: Path) -> str:
    """Aozora Bunko text: drop the header and notation guide, the bibliographic
    footer, ruby readings 《》 and editorial notes ［＃…］."""
    with zipfile.ZipFile(raw / "aozora.zip") as z:  # read in memory; nothing is extracted
        name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
        t = z.read(name).decode("cp932", errors="replace")
    t = t.replace("\r\n", "\n")
    rules = [m.end() for m in re.finditer(r"^-{20,}$", t, re.M)]
    if len(rules) >= 2:  # title block, then the guide to the notation between two rules
        t = t[rules[1]:]
    t = re.split(r"^底本：", t, flags=re.M)[0]
    t = re.sub(r"《[^》]*》", "", t).replace("｜", "")
    t = re.sub(r"※?［＃[^］]*］", "", t)
    return t


def ndl_page_text(page: dict, drop_horizontal: bool = False) -> str:
    """One scanned page of vertical Japanese: keep body-size lines (dropping furigana,
    running heads, page numbers and small-print notes, which are narrower), read the
    columns right to left, and start a paragraph where a column is indented.

    drop_horizontal also drops lines boxed wider than tall: on a page of vertical text
    those are captions and text the OCR imagined in illustrations."""
    lines = json.loads(page["coordjson"]) if page.get("coordjson") else []
    if drop_horizontal:
        lines = [l for l in lines if l["xmax"] - l["xmin"] <= 1.5 * (l["ymax"] - l["ymin"])]
    widths = [l["xmax"] - l["xmin"] for l in lines if len(l["contenttext"]) >= 6]
    if not widths:
        return ""
    w = statistics.median(widths)
    body = [l for l in lines if l["xmax"] - l["xmin"] >= 0.78 * w]
    top = min(l["ymin"] for l in body)
    body.sort(key=lambda l: -(l["xmin"] + l["xmax"]) / 2)
    cols: list[tuple[float, list[dict]]] = []
    for l in body:
        cx = (l["xmin"] + l["xmax"]) / 2
        if cols and abs(cols[-1][0] - cx) < 0.6 * w:
            cols[-1][1].append(l)
        else:
            cols.append((cx, [l]))
    out = []
    for _, col in cols:
        col.sort(key=lambda l: l["ymin"])
        kept = []
        for l in col:  # the OCR sometimes boxes the same stretch twice
            if kept and kept[-1]["ymax"] - l["ymin"] > 0.5 * (l["ymax"] - l["ymin"]):
                continue
            kept.append(l)
        indent = kept[0]["ymin"] - top > 0.6 * w
        out.append(("\n\n" if indent else "") + "".join(l["contenttext"] for l in kept))
    return "".join(out)


def from_ndl(src: dict, raw: Path) -> str:
    parts = []
    for vol in src["ndl"]:
        d = json.loads((raw / f"{vol['pid']}.json").read_text(encoding="utf-8"))
        a, b = vol["frames"]
        skip = set(vol.get("skip", []))  # frames scanned twice
        pages = sorted((p for p in d["list"] if a <= p["page"] <= b and p["page"] not in skip),
                       key=lambda p: p["page"])
        vt = "".join(ndl_page_text(p, src.get("drop_horizontal", False)) for p in pages)
        if "end" in vol:  # e.g. コーラン經上終: the work ends partway down its last frame
            m = re.search(vol["end"], vt)
            if not m:
                raise ValueError(f"{src['id']}: {vol['pid']}: end pattern not found: {vol['end']}")
            vt = vt[:m.start()]
        parts.append(vt)
    t = "\n\n".join(parts)
    if src.get("kunoji"):  # the two-line repeat mark 〳〵 comes out as 〓〓
        t = re.sub(r"(?<!〓)〓〓(?!〓)", "〳〵", t)
    t = re.sub(r"【[^】\n]*】", "", t)                           # the OCR's own heading marks
    t = re.sub(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", "", t)  # Hangul: misread glyphs
    t = re.sub(r"[A-Za-z0-9]+", "", t)                          # stray Latin letters and digits
    t = re.sub(r"[〓*＊■□★◆◇|]", "", t)                        # unread glyphs and specks
    t = t.replace("·", "・")
    t = re.sub(r"[(（〔]\s*[)）〕]", "", t)                       # brackets left empty
    return t


EXTRACT = {
    "gutenberg": from_gutenberg,
    "wikisource": from_wikisource,
    "sefaria": from_sefaria,
    "suttacentral": from_suttacentral,
    "aozora": from_aozora,
    "ndl": from_ndl,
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


TRANSLATION_MARK = re.compile(r"^\W{0,3}t\w{2,4}slation\W{0,3}$", re.I | re.M)  # OCR: [teanslation.]
NOTES_MARK = re.compile(r"^\W{0,6}NOTES\.?\W{0,3}$", re.M)   # OCR: ", • NOTES."
RITUALS_HEAD = re.compile(r"ANCIENT|JA\w*ESE|[RE]I\W?T\w*ALS?|S\w?AT\w?W", re.I)


def f_ocr_norito(t: str) -> str:
    """Satow's and Florenz's Ancient Japanese Rituals as OCR text: keep each ritual's
    translation, which runs from its [TRANSLATION.] mark to the NOTES after it, and drop
    running heads, page numbers, page references to the original and note markers."""
    vocab = set(re.findall(r"[a-z]+", t.lower()))
    out = []
    for m in TRANSLATION_MARK.finditer(t):
        n = NOTES_MARK.search(t, m.end())
        if not n:
            continue
        lines = []
        for l in t[m.end():n.start()].split("\n"):
            l = l.strip()
            if not l or len(l) <= 6 and not re.search(r"[a-z]{3}", l):  # page numbers, specks
                continue
            if len(l) < 80 and len(RITUALS_HEAD.findall(l)) >= 2:       # running head
                continue
            lines.append(l)
        s = "\n".join(lines)
        # a word broken at a line end: rejoin it, keeping the hyphen of a real compound
        s = re.sub(r"(\w+)-\n(\w+)", lambda w: w[1] + ("" if (w[1] + w[2]).lower() in vocab
                                                         else "-") + w[2], s)
        s = s.replace("\n", " ")
        s = re.sub(r"\[Note\b[^\]]*\]", "", s)                    # [Note. — ... similar to this.]
        s = re.sub(r"\[\s*[IVXHLl1]{1,5}\s*\.?\s*\]", "", s)      # Florenz's section numbers
        s = re.sub(r"\(\s*\d{3}\s*\)", "", s)                     # (408): page of the original
        s = re.sub(r"(?<!\()\b\d{1,2}\s?°?\s?\)", "", s)          # Florenz's note numbers: 3 )
        s = re.sub(r"[\^®©°*†‡§¶]+", "", s)                       # Satow's note marks
        s = re.sub(r"(?<=[A-Za-z,;:.’”])\s?\d{1,2}(?=[\s,;:.)])", "", s)  # stray note numbers
        s = re.sub(r"\b[A-Za-z]*[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b",  # small capitals: OFFERINGS
                   lambda w: w[0] if re.fullmatch(r"[IVXL]+", w[0]) else w[0].lower(), s)
        s = re.sub(r"\s+([,;:.!?])", r"\1", s)
        s = re.sub(r"([“‘(\[])\s+", r"\1", s)
        s = re.sub(r"\s+([”)\]])", r"\1", s)
        s = re.sub(r" {2,}", " ", s).strip()
        s = re.sub(r"\s+(?=He (?:says|declares)\b)", "\n\n", s)  # each 'He says' opens a paragraph
        out.append(s)
    return "\n\n".join(out)


FILTERS = {
    "quran_pickthall": f_quran_pickthall,
    "ocr_sbe": f_ocr_sbe,
    "verse_then_commentary": f_verse_then_commentary,
    "ocr_norito": f_ocr_norito,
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
    if lang_of(src) == "ja":  # variation selectors (者󠄃): glyph hints that only fragment tokens
        t = re.sub(r"[\U000E0100-\U000E01EF\uFE00-\uFE0F]", "", t)
    if "filter" in src:
        t = FILTERS[src["filter"]](t)
    t = apply_rules(tidy(t), src)  # rules see lines without indentation
    t = tidy(t)
    if src.get("unwrap", lang_of(src) == "en"):  # Japanese has no spaces to re-join with
        t = unwrap(t)
    return tidy(t)


def split_long(para: str, size: int):
    """Split a paragraph longer than the chunk size at a line, sentence or word end."""
    while len(para) > size * 1.5:
        cut = para.rfind("\n", 0, size)
        if cut < size // 2:
            cut = max(para.rfind(c, 0, size) for c in "。．.!?」 ") + 1
        if cut < size // 2:
            cut = size
        yield para[:cut].strip()
        para = para[cut:].strip()
    yield para


def chunks(text: str, size: int):
    buf, n = [], 0
    for big in re.split(r"\n{2,}", text):
        for para in split_long(big, size):
            if n + len(para) > size and buf:
                yield "\n\n".join(buf)
                buf, n = [], 0
            buf.append(para)
            n += len(para) + 2
    if buf:
        yield "\n\n".join(buf)


def measure(t: str, lang: str) -> int:
    """Words for English; characters (not counting whitespace) for Japanese."""
    return len(t.split()) if lang == "en" else len(re.sub(r"\s", "", t))


def readme_table(sources: list[dict], counts: dict[str, int], lang: str) -> str:
    name, unit, _ = LANGUAGES[lang]
    sources = [s for s in sources if lang_of(s) == lang]
    rows = [f"### {name}", "",
            f"| Tradition | Text | Translator / editor | Date | Licence | {unit} | Source |",
            "|---|---|---|---|---|---:|---|"]
    for s in sources:
        trad = s["tradition"] + (f" ({s['branch']})" if s.get("branch") else "")
        note = f"<br>*{s['notes']}*" if s.get("notes") else ""
        rows.append(f"| {trad} | **{s['title']}**{note} | {s['by']} | {s['year']} | {s['license']} "
                    f"| {counts.get(s['id'], 0):,} | <{s['url']}> |")
    by_trad: dict[str, int] = {}
    for s in sources:
        by_trad[s["tradition"]] = by_trad.get(s["tradition"], 0) + counts.get(s["id"], 0)
    total = sum(by_trad.values()) or 1
    summary = [f"| Tradition | {unit} | Share |", "|---|---:|---:|"]
    for k, v in sorted(by_trad.items(), key=lambda x: -x[1]):
        summary.append(f"| {k} | {v:,} | {100 * v / total:.1f}% |")
    summary.append(f"| **Total** | **{sum(by_trad.values()):,}** | |")
    return "\n".join(rows) + "\n\n" + "\n".join(summary) + "\n"


def update_readme(table: str) -> None:
    start, end = "<!-- sources:start -->", "<!-- sources:end -->"
    text = README.read_text(encoding="utf-8") if README.exists() else f"{start}\n{end}\n"
    if start not in text:
        text += f"\n{start}\n{end}\n"
    a, b = text.index(start) + len(start), text.index(end)
    README.write_text(text[:a] + "\n" + table + text[b:], encoding="utf-8")


def clean_path(src: dict) -> Path:
    return CLEAN / lang_of(src) / slug(src["tradition"]) / f"{src['id']}.txt"


def main(argv: list[str]) -> int:
    sources = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["source"]
    unknown = {s["language"] for s in sources if s.get("language", "en") not in LANGUAGES}
    if unknown:
        print("unknown languages:", ", ".join(sorted(unknown)))
        return 2
    only = set(argv)
    counts: dict[str, int] = {}
    failed = []
    for src in sources:
        out, lang = clean_path(src), lang_of(src)
        if only and src["id"] not in only:
            if out.exists():
                counts[src["id"]] = measure(out.read_text(encoding="utf-8"), lang)
            continue
        try:
            text = clean_source(src)
        except Exception as e:
            print(f"  FAILED {src['id']}: {e}")
            failed.append(src["id"])
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        counts[src["id"]] = measure(text, lang)
        print(f"  {counts[src['id']]:>9,} {LANGUAGES[lang][1].lower():<10} {src['id']}")

    if not only:  # a full build: clear out texts of sources no longer in the manifest
        keep = {clean_path(s) for s in sources}
        for f in CLEAN.rglob("*.txt"):
            if f not in keep:
                f.unlink()
                print(f"  removed stale {f.relative_to(ROOT)}")
        for d in sorted((p for p in CLEAN.rglob("*") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
        legacy = ROOT / "corpus" / "corpus.jsonl"  # before the corpus had several languages
        if legacy.exists():
            legacy.unlink()

    tables = []
    for lang, (name, unit, size) in LANGUAGES.items():
        with jsonl_path(lang).open("w", encoding="utf-8") as f:
            for src in (s for s in sources if lang_of(s) == lang):
                path = clean_path(src)
                if not path.exists():
                    continue
                for i, c in enumerate(chunks(path.read_text(encoding="utf-8"), size)):
                    f.write(json.dumps({
                        "id": f"{src['id']}-{i:04d}", "source": src["id"], "language": lang,
                        "tradition": src["tradition"], "branch": src.get("branch", ""),
                        "title": src["title"], "license": src["license"], "text": c,
                    }, ensure_ascii=False) + "\n")
        tables.append(readme_table(sources, counts, lang))
        total = sum(counts.get(s["id"], 0) for s in sources if lang_of(s) == lang)
        print(f"{name}: {total:,} {unit.lower()}; wrote {jsonl_path(lang).relative_to(ROOT)}")

    update_readme("\n".join(tables))
    print("wrote the README tables")
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
