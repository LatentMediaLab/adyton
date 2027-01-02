"""Turn corpus/raw/ into training text.

    python3 -I tools/build.py

Writes
  corpus/clean/<language>/<tradition>/<id>.txt   one cleaned text per source
  corpus/corpus.<language>.jsonl                 the same text in chunks, with metadata
  SOURCES.md                                     the source tables between the markers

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
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "corpus" / "sources.toml"
RAW = ROOT / "corpus" / "raw"
CLEAN = ROOT / "corpus" / "clean"
SOURCES = ROOT / "SOURCES.md"

LANGUAGES = {  # code: (name in SOURCES.md, unit counted, chunk size in characters)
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

    def __init__(self, skip_classes: set[str] = frozenset(), br_paragraph: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, this element is skipped)
        self.skip_classes = SKIP_CLASSES | set(skip_classes)
        self.after_br = False  # drop the source's own newline after a <br>
        # ...unless <br> ends a paragraph whose lines the source wraps (avesta.org): keeping
        # the newline makes each one a paragraph of its own, which unwrap() can rejoin
        self.br_paragraph = br_paragraph

    def handle_startendtag(self, tag, attrs):
        # HTMLParser reports <br /> as a start and an end tag; without this a self-closing
        # <br /> would give two newlines (a paragraph break) where <br> gives one
        self.handle_starttag(tag, attrs)
        if tag != "br":
            self.handle_endtag(tag)

    @property
    def skipping(self) -> bool:
        return any(s for _, s in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in VOID:
            if tag in ("br", "hr") and not self.skipping:
                self.out.append("\n")
                self.after_br = tag == "br" and not self.br_paragraph
            return
        if tag in ("td", "th", "tr"):
            # a new cell or row closes the open cell (and a new row the open row) of the same
            # table, as browsers do: avesta.org never closes its notes cells, so without this
            # everything after the first note is skipped with it
            table = max((i for i, (t, _) in enumerate(self.stack) if t == "table"), default=-1)
            ends = ("td", "th", "tr") if tag == "tr" else ("td", "th")
            for i in range(len(self.stack) - 1, table, -1):
                if self.stack[i][0] in ends:
                    del self.stack[i:]
                    break
        classes = set((a.get("class") or "").split())
        skip = (tag in SKIP_TAGS or bool(classes & self.skip_classes) or a.get("id") in SKIP_IDS
                or "display:none" in (a.get("style") or "").replace(" ", ""))
        if tag in BLOCK and not self.skipping:
            self.out.append("\n\n" if tag in PARA else "\n")
            self.after_br = False
        self.stack.append((tag, skip))

    def handle_endtag(self, tag):
        # pop to the matching open tag (HTML in the wild is not always balanced)
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break
        if tag in BLOCK and not self.skipping:
            self.out.append("\n\n" if tag in PARA else "\n")
            self.after_br = False

    def handle_data(self, data):
        if self.skipping:
            return
        if self.after_br:
            # "line<br />\nnext": a browser shows the newline as a space, so the line
            # break is the <br>'s alone, not a paragraph break
            data = data.lstrip(" \t\r\n")
            if not data:
                return
            self.after_br = False
        self.out.append(data)


def html_to_text(s: str, skip_classes=frozenset(), br_paragraph: bool = False) -> str:
    p = _Text(skip_classes, br_paragraph)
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
        parts.append(html_to_text(s, set(src.get("skip_classes", [])), src.get("br_paragraph", False)))
    return "\n\n".join(parts)


TYPE_WORD = re.compile(r"^(?=.*[bdfhklt]|.*[A-Z])[A-IK-PR-Za-fh-ik-or-xz]{2,}$")  # no descenders


def djvu_lines(obj) -> list[dict]:
    """One OCR page's lines: text, top edge, median word height, paragraph number, and the
    type size: the median height of the line's words that have a tall letter and no
    descender or punctuation, whose boxes run from the ascender to the baseline (None when
    the line has no such word)."""
    lines = []
    for pn, para in enumerate(obj.iter("PARAGRAPH")):
        for ln in para.iter("LINE"):
            words = [(w.text or "").strip() for w in ln.iter("WORD")]
            boxes = [[int(v) for v in w.get("coords").split(",")[:4]] for w in ln.iter("WORD")]
            if not boxes or not any(words):
                continue
            heights = sorted(b[1] - b[3] for b in boxes)  # coords: left, bottom, right, top
            sizes = sorted(b[1] - b[3] for w, b in zip(words, boxes) if TYPE_WORD.match(w))
            lines.append({"text": " ".join(w for w in words if w), "para": pn,
                          "top": min(b[3] for b in boxes), "h": heights[len(heights) // 2],
                          "size": sizes[len(sizes) // 2] if sizes else None})
    return lines


FOOTNOTE_MARK = re.compile(r"^(?:\d{1,2}|[*†‡§^■•'])\s+\S")
PAGE_FURNITURE = re.compile(r"^(?:(?:Hosted by|Digitized by)\b.*|[\dIl]{1,4})$")
DJVU_HEAD = re.compile(r"^(?:\S{1,4}\s+[A-Z][A-Z\-,.'’ ]{4,}|[A-Z][A-Z\-,.'’ ]{4,}(?:\s+(?:\S{1,3}|\S{1,4}[-–]\S{1,4})){0,2})$")  # BOOK XIV. EPIGRAMS 67-70


def from_djvu_xml(src: dict, raw: Path) -> str:
    """archive.org's OCR with word positions (the book's _djvu.xml), body text only.

    djvu_pages lists [first, last] page ranges (0-based, inclusive), or [first, last, step]
    to take every other page, such as the English side of a facing translation. On each page the
    running head (the top line, when it is in capitals, with or without a page number) and the
    footnotes are dropped. Footnotes are the lines at the foot of the page set in smaller
    type, or smaller and closer together, measured against the whole book. Paragraphs
    that a page break split are joined again."""
    root = ET.parse(next(raw.glob("*.xml"))).getroot()
    objects = list(root.iter("OBJECT"))
    ranges = src.get("djvu_pages", [[0, len(objects) - 1]])
    pages = [djvu_lines(objects[i]) for a, b, *step in ranges for i in range(a, b + 1, *step)]
    if "djvu_para_min_h" in src:
        # books that set the text in larger type than the translator's summaries and notes
        # (Mills's Gathas): keep only the paragraphs whose median word height, in the scan's
        # pixels, reaches this
        def tall(pg: list[dict]) -> list[dict]:
            med = {p: statistics.median(l["h"] for l in pg if l["para"] == p) for p in {l["para"] for l in pg}}
            return [l for l in pg if med[l["para"]] >= src["djvu_para_min_h"]]
        pages = [tall(pg) for pg in pages]
    if "djvu_size_band" in src:
        # books that quote the scripture in a smaller type than their own narrative, and set
        # their notes smaller still (Macauliffe's lives of the Gurus): keep only the
        # paragraphs whose type size lies in [low, high]; a paragraph with no measurable
        # word goes with the one before it
        low, high = src["djvu_size_band"]

        def in_band(pg: list[dict]) -> list[dict]:
            keep, out = False, []
            for p in sorted({l["para"] for l in pg}):
                ls = [l for l in pg if l["para"] == p]
                sizes = [l["size"] for l in ls if l["size"]]
                if sizes:
                    keep = low <= statistics.median(sizes) <= high
                out += ls if keep else []
            return out
        pages = [in_band(pg) for pg in pages]
    heights = sorted(l["h"] for pg in pages for l in pg)
    h_body = heights[int(0.75 * (len(heights) - 1))]  # footnotes are many; body type is the larger
    gap_body = statistics.median(b["top"] - a["top"] for pg in pages for a, b in zip(pg, pg[1:])
                                 if b["top"] > a["top"] and min(a["h"], b["h"]) > 0.93 * h_body)
    if src.get("djvu_verse"):
        return djvu_verse(pages, h_body, gap_body)
    paras: list[str] = []
    for pg in pages:
        pg = [l for l in pg if not PAGE_FURNITURE.match(l["text"])]
        if pg and DJVU_HEAD.match(pg[0]["text"]) and len(pg[0]["text"]) < 70:
            pg = pg[1:]

        def gap(i: int) -> float:
            return (pg[i]["top"] - pg[i - 1]["top"]) / gap_body if i else 1.0

        def small(i: int) -> bool:  # footnote type: smaller words, or smaller and closer set
            h = pg[i]["h"] / h_body
            if len(pg[i]["text"]) < 25:  # too few words to measure well
                return gap(i) < 0.95 or h < 0.9
            return h < 0.86 or h * gap(i) < 0.85
        k = len(pg)  # the footnote zone is pg[k:]; one odd line inside it is passed over
        while k and (small(k - 1) or (1 < k < len(pg) and gap(k - 1) < 0.92 and small(k - 2))):
            k -= 1
        # a footnote's first line sits below a wider gap and is judged by the lines under it
        if 0 < k < len(pg) and pg[k - 1]["h"] < 0.93 * h_body and gap(k - 1) > 1.15:
            k -= 1
        zone = pg[k:]
        if zone:
            h_zone = statistics.median(l["h"] for l in zone) / h_body
            inner = [gap(i) for i in range(k + 1, len(pg)) if len(pg[i]["text"]) >= 25]
            close = not inner or statistics.median(inner) < 0.9
            if h_zone < 0.95 and close and (len(zone) > 1 or h_zone < 0.88):
                pg = pg[:k]
        # a short note in full-size type: only its number below a wider gap, and its own
        # closer-set lines, give it away
        for j in range(len(pg) - 1, max(len(pg) - 5, 0), -1):
            if (FOOTNOTE_MARK.match(pg[j]["text"]) and gap(j) > 1.15
                    and all(gap(i) < 0.95 for i in range(j + 1, len(pg)))):
                pg = pg[:j]
                break
        page_paras: list[str] = []
        last = None
        for l in pg:
            t = l["text"]
            if l["para"] != last or not page_paras:
                page_paras.append(t)
            elif page_paras[-1].endswith("-") and t[:1].islower():
                page_paras[-1] = page_paras[-1][:-1] + t
            else:
                page_paras[-1] += " " + t
            last = l["para"]
        if paras and page_paras and not re.search(r"[.!?:;\"'”’)\]]$", paras[-1]) and page_paras[0][:1].islower():
            first = page_paras.pop(0)
            paras[-1] = paras[-1][:-1] + first if paras[-1].endswith("-") else paras[-1] + " " + first
        paras += page_paras
    t = "\n\n".join(paras)
    t = re.sub(r"(?<=[\w,.;:!?'\")\]])\s?[\^*•■†‡§]+(?=\s|$)", "", t)  # footnote anchors
    return re.sub(r" {2,}", " ", t)


VERSE_NOTE = re.compile(r"^(?:\d{1,2}°?|[*†‡§+■•])\s+\S")


def caps_line(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return len(t) < 80 and bool(letters) and sum(c.isupper() for c in letters) > 0.6 * len(letters)


def djvu_verse(pages: list[list[dict]], h_body: float, gap_body: float) -> str:
    """Verse with long prose notes under it (djvu_verse = true): on each page, the lines down
    to where the notes begin. The notes begin at a numbered or starred line, at a line in
    smaller type, or below a wider gap with close-set lines after it. Headings in capitals
    are dropped and part the poems; a line that starts lower-case is a run-over and joins the
    line before. Footnote numbers inside lines are removed."""
    poems: list[list[str]] = [[]]
    for pg in pages:
        pg = [l for l in pg if not PAGE_FURNITURE.match(l["text"])]
        if pg and DJVU_HEAD.match(pg[0]["text"]) and len(pg[0]["text"]) < 70:
            pg = pg[1:]
        gaps = [1.0] + [(b["top"] - a["top"]) / gap_body for a, b in zip(pg, pg[1:])]
        for i, l in enumerate(pg):
            t = l["text"]
            if caps_line(t):
                if poems[-1]:
                    poems.append([])
                continue
            after_head = i > 0 and caps_line(pg[i - 1]["text"])
            if (VERSE_NOTE.match(t) or (len(t) >= 25 and l["h"] < 0.85 * h_body)
                    or (not after_head and gaps[i] > 1.4 and i + 1 < len(pg) and gaps[i + 1] < 0.85)):
                break
            if sum(c.isalpha() for c in t) < 3:  # specks and stray marks
                continue
            t = re.sub(r"^_ ", "", t)
            prev = poems[-1][-1] if poems[-1] else ""
            if prev and (t[:1].islower() or (len(t) < 20 and not re.search(r"[,.;:!?'’\")]$", prev))):
                poems[-1][-1] = prev[:-1] + t if prev.endswith("-") else prev + " " + t  # run-over
            else:
                poems[-1].append(t)
    t = "\n\n".join("\n".join(p) for p in poems if p)
    # note marks, as the OCR reads them: 5, 2’, *®, ?°, }, ‘|; an apostrophe alone is left
    t = re.sub(r"(?<=\S) ?[’‘?\"]?[*®§°#|}¢%\d]+[’‘?\"%§®]?(?=[ ,.;:!?]|$)", "", t, flags=re.M)
    t = re.sub(r"^\*(?=[A-Z])", "’", t, flags=re.M)  # *Tis
    t = re.sub(r"(?<=[!?])\d{1,2}(?=[;,.:]?$)", "", t, flags=re.M)
    t = re.sub(r"(?<=[a-z])‘(?= )| [‘’]+(?= |$)", "", t, flags=re.M)
    t = re.sub(r"’‘|(?<=\w)‘(?=\w)", "’", t)  # nam’‘d, inclin‘d
    t = re.sub(r"(?<=[,;:.!?]) [:;](?= *$)", "", t, flags=re.M)  # a stray colon after the stop
    return re.sub(r" {2,}", " ", t)


def from_text_files(src: dict, raw: Path) -> str:
    return "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(raw.glob("*.txt")))


def strip_sefaria_html(s: str) -> str:
    # footnotes are <sup class="footnote-marker"> + <i class="footnote"> (which may nest <i>)
    return " ".join(html_to_text(s).split("\n")).strip() if "<" in s else html.unescape(s).strip()


def from_sefaria(src: dict, raw: Path) -> str:
    cfg = src["sefaria"]
    if "titles" in cfg:  # several books, each under its title
        return "\n\n".join(f"{title}\n\n" + sefaria_text(json.loads((raw / f"{title}.json").read_text(
            encoding="utf-8")), cfg) for title in cfg["titles"])
    return sefaria_text(json.loads((raw / "version.json").read_text(encoding="utf-8")), cfg)


def sefaria_text(d: dict, cfg: dict) -> str:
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


def ndl_page_text(page: dict, drop_horizontal: bool = False, verse: bool = False, inset: float = 0.0,
                  state: dict | None = None, narrow: bool = False) -> str:
    """One scanned page of vertical Japanese: keep body-size lines (dropping furigana,
    running heads, page numbers and small-print notes, which are narrower), read the
    columns right to left, and start a paragraph where a column is indented.

    drop_horizontal also drops lines boxed wider than tall: on a page of vertical text
    those are captions and text the OCR imagined in illustrations.

    verse is for books that print a poem, or half of one, to a column (おふでさき, 御詠歌):
    each column is a line, a column that starts at the top begins a new poem, and an
    indented one continues it.

    inset drops the record of each question in the おさしづ, which is printed inset above
    the answer, and starts a paragraph where it was. A record starts at a column marked △
    (the OCR sometimes boxes the mark apart) and runs on while the columns stay inset by
    more than 2 line widths, across pages too (state carries that); a column set in from
    both the top and the bottom by more than inset line widths is a record as well.

    narrow keeps a box narrower than the body lines when it sits in a column, centred on it
    and within the height of the text: the OCR boxes a narrow kana at a column's end (い, し)
    on its own, and without this it is dropped with the furigana, which sit beside a column."""
    lines = json.loads(page["coordjson"]) if page.get("coordjson") else []
    if drop_horizontal:
        lines = [l for l in lines if l["xmax"] - l["xmin"] <= 1.5 * (l["ymax"] - l["ymin"])]
    widths = [l["xmax"] - l["xmin"] for l in lines if len(l["contenttext"]) >= 6]
    if not widths:
        return ""
    w = statistics.median(widths)
    body = [l for l in lines if l["xmax"] - l["xmin"] >= 0.78 * w]
    top, bottom = min(l["ymin"] for l in body), max(l["ymax"] for l in body)
    narrow_lines = [l for l in lines if narrow and l["xmax"] - l["xmin"] < 0.78 * w and l["contenttext"].strip()
                    and l["ymin"] >= top - 0.5 * w and l["ymax"] <= bottom + 0.5 * w]
    marks = [l for l in lines if l["contenttext"].strip() == "△"]
    state = {} if state is None else state
    body.sort(key=lambda l: -(l["xmin"] + l["xmax"]) / 2)
    cols: list[tuple[float, list[dict]]] = []
    for l in body:
        cx = (l["xmin"] + l["xmax"]) / 2
        if cols and abs(cols[-1][0] - cx) < 0.6 * w:
            cols[-1][1].append(l)
        else:
            cols.append((cx, [l]))
    for l in narrow_lines:
        cx = (l["xmin"] + l["xmax"]) / 2
        near = [c for c in cols if abs(c[0] - cx) < 0.3 * w]
        if near:
            near[0][1].append(l)
    out, broke = [], False
    for cx, col in cols:
        col.sort(key=lambda l: l["ymin"])
        kept = []
        for l in col:  # the OCR sometimes boxes the same stretch twice
            if kept and kept[-1]["ymax"] - l["ymin"] > 0.5 * (l["ymax"] - l["ymin"]):
                continue
            kept.append(l)
        if inset:
            off = (kept[0]["ymin"] - top) / w
            marked = kept[0]["contenttext"].startswith("△") or any(
                abs((m["xmin"] + m["xmax"]) / 2 - cx) < 0.6 * w and m["ymin"] < kept[0]["ymin"] + w for m in marks)
            if marked or (state.get("record") and off > 2) or (off > inset and bottom - kept[-1]["ymax"] > inset * w):
                state["record"] = broke = True
                continue
            state["record"] = False
        indent = kept[0]["ymin"] - top > 0.6 * w or broke
        broke = False
        text = "".join(l["contenttext"] for l in kept)
        if verse:
            out.append(("\n" if indent else "\n\n") + text)
        else:
            out.append(("\n\n" if indent else "") + text)
    return "".join(out)


def from_ndl(src: dict, raw: Path) -> str:
    parts = []
    for vol in src["ndl"]:
        d = json.loads((raw / f"{vol['pid']}.json").read_text(encoding="utf-8"))
        a, b = vol["frames"]
        skip = set(vol.get("skip", []))  # frames scanned twice
        pages = sorted((p for p in d["list"] if a <= p["page"] <= b and p["page"] not in skip),
                       key=lambda p: p["page"])
        state: dict = {}  # carries a record of the おさしづ over a page break (see ndl_page_text)
        vt = "".join(ndl_page_text(p, src.get("drop_horizontal", False), src.get("ndl_verse", False),
                                   src.get("ndl_inset", 0.0), state, src.get("ndl_narrow", False))
                     for p in pages)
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
    if any(u.endswith("_djvu.xml") for u in src["urls"]):
        return from_djvu_xml(src, raw)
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


RUN_OVER = re.compile(r"^(\d{1,3} {1,4}\S.*?)\n {3,}(?=\S)", re.M)


def f_numbered_verse(t: str) -> str:
    """Verse printed with line numbers and indented run-overs (Records of the Past):
    join each run-over to its line, then drop the numbers."""
    while (joined := RUN_OVER.sub(r"\1 ", t)) != t:
        t = joined
    return re.sub(r"^\d{1,3} {1,4}(?=\S)", "", t, flags=re.M)


NATIVE_MARK = re.compile(r"[´ⁿṭḳẓ’]|p̣")


def f_indented_verse(t: str) -> str:
    """Bureau of American Ethnology reports: the rite's English is set as indented
    (often numbered) lines among the ethnographer's unindented prose. Keep only the
    indented blocks, join each line's deeper-indented run-over, drop the numbers.
    Blocks mostly in the native language or lists of native names (most lines carry
    its diacritics) are dropped too."""
    out = []
    for block in re.split(r"\n[ \t]*\n", t):
        lines = [l.rstrip() for l in block.split("\n") if l.strip()]
        if not lines or not all(l.startswith("    ") for l in lines):
            continue
        base = min(len(l) - len(l.lstrip()) for l in lines)
        verse: list[str] = []
        for l in lines:
            if verse and len(l) - len(l.lstrip()) > base:
                verse[-1] += " " + l.strip()
            else:
                verse.append(re.sub(r"^\d+\.\s+", "", l.strip()))
        if sum(bool(NATIVE_MARK.search(v)) for v in verse) > 0.4 * len(verse):
            continue
        out.append("\n".join(verse))
    return "\n\n".join(out)


EN_WORDS = set("""the and of to in my thou thee thy thine me on for with be that who art it he she his
her him from every each all we you ye our upon by this shall may will which against without
above below through are was were those these there them they their hast hath doth dost shalt
wilt not nor but at yet when where what how under over into among beneath between before after
round about like""".split())  # no Gaelic look-alikes: a, an, as, do, i, is, no, o, so, us
GAELIC_MARK = re.compile(r"bh|mh|dh|chd|ai[cd]h|ean$|eadh|idh$", re.I)


def f_english_verse(t: str) -> str:
    """Carmina Gadelica as OCR text: Gaelic verse on one page, English on the facing page,
    the collector's prose notes across both. Keep runs of two or more short English lines
    that begin with a capital (the verse), and drop the Gaelic (no English function words,
    Gaelic spellings), the prose (long lines, or a lower-case line after one), the headings
    and the page numbers."""
    out: list[str] = []
    run: list[str] = []
    prev_len = 0

    def flush() -> None:  # prose set in a narrow column looks like verse, but breaks words
        prose = (any(re.search(r"[a-z]-$", l) for l in run)  # and runs on past its line ends
                 or (statistics.mean(map(len, run or ["x"])) >= 44
                     and not re.search(r"[.,;:!?'’\"”)]$", run[-1] if run else ".")))
        if len(run) >= 2 and not prose:
            out.append("\n".join(run))
        run.clear()

    for line in t.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        words = [w.lower().strip("’'") for w in re.findall(r"[A-Za-z’']+", line)]
        en = sum(w in EN_WORDS for w in words)
        gd = sum(bool(GAELIC_MARK.search(w)) for w in words)
        if (len(line) < 62 and en and gd <= en and not line.isupper()
                and re.match(r"[‘“\"'(]?[A-Z]", line) and not (prev_len >= 70 and line[:1].islower())):
            run.append(line)
        else:
            flush()
        prev_len = len(line)
    flush()
    return "\n\n".join(out)


def f_facing_prayers(t: str) -> str:
    """Prayers printed with the original in a left column and the translation in a right
    column from character 40 (Markham's Molina): keep each such block's right column, as
    one paragraph, with the one-line title before it. The narrative around them is dropped."""
    out, prev = [], ""
    for block in re.split(r"\n[ \t]*\n", t):
        lines = [l.rstrip() for l in block.split("\n") if l.strip()]
        two = [l for l in lines if l.startswith("  ") and len(l) > 41 and l[39] == " "]
        if lines and all(l.startswith("  ") for l in lines) and len(two) >= len(lines) / 2:
            if re.fullmatch(r"(?:Another )?Prayer.*|To the .*", prev):
                out.append(prev)
            out.append(" ".join(l[40:].strip() for l in lines if len(l) > 40))
        prev = lines[0].strip() if len(lines) == 1 else ""
    return "\n\n".join(out)


# a translator's note on a line: cf., page and line references, transliterated words (ni-Su-bu),
# scholars' names in capitals (JENSEN), or an equation
LINE_NOTE = re.compile(r"\bcf\.|\bp\. ?\d|(?<=\s)[1l]{1,2}\. ?\d|\b[a-z]{1,4}-[a-zA-Z]{1,4}-[a-zA-Z]"
                       r"|\b[A-Z]{4,}\b(?!\.)|=")


def f_numbered_translation(t: str) -> str:
    """Line-numbered translations, each under a "Translation." heading and followed by the
    translator's notes, which are numbered by line too (King's Babylonian Magic). From each
    heading, keep the numbered lines, without their numbers, and the run-overs that follow
    them (paragraphs starting lower-case). The notes begin where the numbers go back, or at a
    numbered paragraph that reads like a note. Unnumbered remarks in between are dropped."""
    out: list[str] = []
    cur: list[str] = []
    state, last, attach = None, 0, False
    for p in re.split(r"\n[ \t]*\n", t):
        p = re.sub(r"\s+", " ", p).strip()
        if p == "Translation.":
            if cur:
                out.append("\n".join(cur))
            cur, state, last, attach = [], "translation", 0, False
            continue
        if state != "translation" or not p:
            continue
        m = re.match(r"(\d) ?(\d{0,2}) ?\. (.+)", p)  # "1 6." is the OCR's 16.
        if m:
            n = int(m.group(1) + m.group(2))
            if n < last or LINE_NOTE.search(m.group(3)):
                state = None
                continue
            last, attach = n, True
            cur.append(m.group(3))
        elif attach and p[:1].islower():
            cur[-1] += " " + p
        else:
            attach = False
    if cur:
        out.append("\n".join(cur))
    return "\n\n".join(out)


FILTERS = {
    "numbered_translation": f_numbered_translation,
    "quran_pickthall": f_quran_pickthall,
    "facing_prayers": f_facing_prayers,
    "english_verse": f_english_verse,
    "ocr_sbe": f_ocr_sbe,
    "verse_then_commentary": f_verse_then_commentary,
    "ocr_norito": f_ocr_norito,
    "numbered_verse": f_numbered_verse,
    "indented_verse": f_indented_verse,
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


def sources_table(sources: list[dict], counts: dict[str, int], lang: str) -> str:
    name, unit, _ = LANGUAGES[lang]
    sources = [s for s in sources if lang_of(s) == lang]
    rows = [f"## {name}", "",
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


def update_sources(table: str) -> None:
    start, end = "<!-- sources:start -->", "<!-- sources:end -->"
    text = SOURCES.read_text(encoding="utf-8") if SOURCES.exists() else f"# Sources\n\n{start}\n{end}\n"
    if start not in text:
        text += f"\n{start}\n{end}\n"
    a, b = text.index(start) + len(start), text.index(end)
    SOURCES.write_text(text[:a] + "\n" + table + text[b:], encoding="utf-8")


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
        tables.append(sources_table(sources, counts, lang))
        total = sum(counts.get(s["id"], 0) for s in sources if lang_of(s) == lang)
        print(f"{name}: {total:,} {unit.lower()}; wrote {jsonl_path(lang).relative_to(ROOT)}")

    update_sources("\n".join(tables))
    print("wrote the tables in SOURCES.md")
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
