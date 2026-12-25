#!/usr/bin/env python3
"""Mine question-and-answer pairs from the corpus: the places where a scripture itself has someone
ask and a god, a sage or the text answer.

    python tools/dialogues.py              # write corpus/dialogues.jsonl and print counts
    python tools/dialogues.py --show 3     # also print a few pairs from each source

Two ways in:
  rules  speaker turns in texts that mark them (RULES below): Arjuna and Krishna in both Gitas,
         Nachiketas and Yama in the Katha Upanishad, Subhuti and the Buddha in the Diamond Sutra,
         Zarathushtra and Ahura Mazda in the Avesta (English and Japanese), and the Qur'an's
         "they ask thee … Say:" verses
  picks  hand-chosen pairs in corpus/dialogues.toml, quoted exactly. Each quote is checked against
         the clean text; a quote that is not found stops the run

Every question and answer is the corpus's own words. A long turn is cut at sentence boundaries
(a question keeps its last sentences, an answer its first) and the pair is marked cut; nothing is
reworded. Translators' glosses in brackets are removed from the Gitas, the Avesta and the
Upanishads, and quotation marks around whole turns are dropped. Pairs that show OCR damage are
kept but marked noisy. Near-repeats (the Avesta's refrains) are kept once.
"""

import argparse
import difflib
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
from names import named  # noqa: E402
CLEAN = ROOT / "corpus" / "clean"
SOURCES = ROOT / "corpus" / "sources.toml"
PICKS = ROOT / "corpus" / "dialogues.toml"
OUT = ROOT / "corpus" / "dialogues.jsonl"

# words for English, characters for Japanese. An answer stops after the sentence that reaches
# STOP (or before one that would pass MAX); a question keeps its last sentences up to QMAX.
# A first sentence longer than LONG × MAX is not cut further: the pair is dropped.
STOP = {"en": 25, "ja": 50}
MAX = {"en": 90, "ja": 180}
QMAX = {"en": 80, "ja": 150}
LONG = 1.3
END = {"en": r"[.!?][\"'”’)]*$", "ja": r"[。！？」』]$"}


# --- text helpers ------------------------------------------------------------------------

def size(s: str, lang: str) -> int:
    return len("".join(s.split())) if lang == "ja" else len(s.split())


def flat(s: str, lang: str) -> str:
    return "".join(s.split()) if lang == "ja" else " ".join(s.split())


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def sentences(text: str, lang: str, verse: bool = False) -> list[str]:
    """Sentences; in verse, runs of lines that end a sentence (line breaks kept)."""
    if verse:
        out, cur = [], []
        for line in text.splitlines():
            line = line.strip()
            if line:
                cur.append(line)
                if re.search(r"[.!?][\"'”’)]*$", line):
                    out.append("\n".join(cur))
                    cur = []
        return out + (["\n".join(cur)] if cur else [])
    text = flat(text, lang)
    if lang == "ja":
        return [s for s in re.findall(r"[^。！？]*[。！？]+[」』）〕]*|[^。！？]+$", text) if s.strip()]
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z]|\s*$)", text):
        out.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    merged = []  # "lo!" and "O Muhammad!" open a clause more often than they end a sentence
    for u in out:
        if merged and re.search(r"\b(?:[Ll]o|Muhammad)!$", merged[-1]):
            merged[-1] += " " + u
        else:
            merged.append(u)
    return merged


def asks(s: str, lang: str) -> bool:
    if lang == "en":
        return "?" in s
    return bool(re.search(r"[？?]|(?:か|や|ぞ)[』」）〕]*。?$"  # a closing particle
                          r"|如何|何故|何ぞ|何(?:を|に|の|が|れ|處|時|人)|誰|孰|いか[にな]|いづ", s))


def open_quote(s: str) -> bool:
    return s.count('"') % 2 == 1 or s.count("“") > s.count("”") or s.count("「") > s.count("」")


def answer_head(units: list[str], lang: str, joiner: str):
    """The first sentences of an answer: (text, cut) or None if even the first is too long."""
    out = []
    for u in units:
        quoted = open_quote(joiner.join(out))  # never stop inside a quotation
        if out and not quoted and size(joiner.join(out + [u]), lang) > MAX[lang]:
            break
        out.append(u)
        if size(joiner.join(out), lang) >= STOP[lang] and not open_quote(joiner.join(out)):
            break
    text = joiner.join(out)
    if not out or size(text, lang) > LONG * MAX[lang]:
        return None
    return text, len(out) < len(units)


def question_tail(units: list[str], lang: str, joiner: str, need_q: bool):
    """The last sentences of a question, up to and including its last question: (text, cut)."""
    qs = [i for i, u in enumerate(units) if asks(u, lang)]
    if need_q and not qs:
        return None
    end = len(units)
    if qs and size(joiner.join(units), lang) > QMAX[lang]:
        end = qs[-1] + 1  # what follows the last question goes first
    out = []
    for u in reversed(units[:end]):
        if out and size(joiner.join([u] + out), lang) > QMAX[lang]:
            break
        out.insert(0, u)
    text = joiner.join(out)
    if not out or size(text, lang) > LONG * QMAX[lang]:
        return None
    return text, len(out) < len(units)


OPEN = {"“": "”", "‘": "’", "『": "』", "「": "」", '"': '"', "'": "'"}


def unpaired(p: str, mark: str, at_start: bool) -> bool:
    """Is this quotation mark at the start (or end) of p left without its partner?"""
    if mark in "\"'":
        return p.count(mark) % 2 == 1
    if at_start:
        return mark in OPEN and p.count(mark) > p.count(OPEN[mark])
    if mark == "’":  # also an apostrophe: only drop it when no ‘ opens a quotation
        return "‘" not in p
    opener = next((o for o, c in OPEN.items() if c == mark), None)
    return opener is not None and p.count(mark) > p.count(opener)


def unquote(s: str) -> str:
    """Drop quotation marks left open or closed around a whole turn (or each of its paragraphs)."""
    parts = []
    for p in s.split("\n\n"):
        p = re.sub(r"^[\s\-–—]+", "", p.strip())
        while len(p) > 1 and p[0] in OPEN and p[-1] == OPEN[p[0]] and p.count(p[0]) == (2 if p[0] == p[-1] else 1):
            p = p[1:-1].strip()  # one pair around the whole turn
        while p and p[0] in OPEN and unpaired(p, p[0], True):
            p = p[1:].lstrip()
        while p and p[-1] in OPEN.values() and unpaired(p, p[-1], False):
            p = p[:-1].rstrip()
        parts.append(p)
    return "\n\n".join(p for p in parts if p)


def tidy(s: str, lang: str, parens: str) -> str:
    """parens: "drop" removes bracketed glosses, "unwrap" keeps their words, "keep" leaves them."""
    if lang == "ja":
        if parens == "drop":
            s = re.sub(r"[（(〔《][^）)〕》\n]{0,24}[）)〕》]", "", s)
            s = s.replace("『", "").replace("』", "")
        return s
    s = re.sub(r"\s*\(\d+\)", "", s)  # (5): section numbers
    s = re.sub(r"(?<=[.!?'\"’”])\s+\d+\.(?=\s|$)", "", s)  # … bound! 8.
    if parens == "drop":
        s = re.sub(r"\s*\([^()]{0,60}\)", "", s)
    elif parens == "unwrap":
        s = s.replace("(", "").replace(")", "")
    s = re.sub(r"[ \t]+([?!;:,.])", r"\1", s)  # "God ?" (Macauliffe's spacing)
    return s


# forms of address that name someone ("O Noah!", "あゝスピタマ=ザラツシトラよ、"): the god of the series
# names no one, so they are cut. Unnamed ones ("罪なきものよ、", "Honoured of the Worlds!") stay.
ADDRESS_START = {
    "ja": r"^(?:あゝ|噫|おゝ)?(?:[^、。！？]{1,30}よ[、。！]|[^。！？]{1,60}よ[。！])\s*",  # a phrase, or a sentence
    "en": r"^(?:(?:O|Oh,?) [^.!?]{1,60}?[!,]\s+|[A-Z][^.!?]{1,90}?thou Holy One!\s+|[A-Z][\w-]+, (?=[a-z]))",
}
ADDRESS_INSIDE = {
    "ja": r"、(?:あゝ)?[^、。！？]{1,20}よ(?=、)",            # 天的なり、クル族の上首よ、我れを
    # quarter, O Spitama! causes · lost, thou Son of Pritha! No! · Have been, Arjuna! and · speech, Kesava? Sits
    "en": r",\s*(?:(?:O|thou) [A-Z][^.!?,;\n]{0,40}?|[A-Z][\w'’-]+)[!?,.;]",
}
INTERJECTION = r"(?:^|[.!?;\n]\s*)(?:Ah|Oh|Yea|Lo|Alas)$"   # "Ah, Vishnu! make" → "Ah! make"


def unaddress(s: str, lang: str) -> str:
    while (m := re.match(ADDRESS_START[lang], s)) and named(m.group(0), lang) and len(s) > m.end():
        s = capital(s[m.end():], lang)

    def inside(m):
        cut = m.group(0)
        if lang == "ja":
            return ""
        rest = s[m.end():]
        if re.search(INTERJECTION, s[:m.start()]):
            return cut[-1]
        if rest.lstrip()[:1].islower():                    # the sentence goes on: "quarter causes"
            return "" if rest[:1].isspace() else " "
        if re.match(r"[ \t]*\n", rest):                    # verse: a capital after a line break
            return cut[0]                                  # proves nothing, so keep the comma
        return cut[-1]                                     # "lost! No!" · "request."

    # not re.sub: an unnamed match (",\nFails,") must not swallow the comma a named one needs (", Krishna!")
    pattern, out, last, pos = re.compile(ADDRESS_INSIDE[lang]), [], 0, 0
    while m := pattern.search(s, pos):
        if named(m.group(0), lang):
            out += [s[last:m.start()], inside(m)]
            last = pos = m.end()
        else:
            pos = m.start() + 1
    return "".join(out) + s[last:]


def trim_end(s: str) -> str:
    """A cut that ends on a comma or semicolon loses the mark (and nothing else)."""
    return re.sub(r"[\s,;:、\-–—]+$", "", s)


def noisy(q: str, a: str, lang: str) -> bool:
    """Signs of OCR damage: stray letters or digits, unpaired brackets, a turn that stops mid-sentence
    (a lost line), or in Japanese a run of dots where the scan was unreadable."""
    s = q + a
    if lang == "ja":
        if re.search(r"[A-Za-z0-9０-９〓□■�@#;]|・・", s) or not re.search(END["ja"], q):
            return True
        pairs = ["「」", "『』", "（）", "()"]
    else:
        if re.search(r"\d|\[|\]|\b\w*(?:vv|ii)\w*\b", s):
            return True
        pairs = ["“”", "()"]
    return not re.search(END[lang], a) or any(s.count(x) != s.count(y) for x, y in pairs)


# --- rules -------------------------------------------------------------------------------
# Each yields raw pairs: dict(ref, asker, answerer, q, a); finish() cuts and checks them.

def turns(lines, marker, heading):
    """Speaker turns: (speaker, text, heading) for each line matching marker."""
    out, cur, head = [], None, ""
    for line in lines:
        s = line.strip()
        if h := re.match(heading, s):
            head, cur = h.group(0), None
            continue
        if m := re.match(marker, s):
            cur = [m.group(1), [s[m.end():].strip()], head]
            out.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return [(sp, "\n".join(t).strip(), h) for sp, t, h in out]


def gita_en(text):
    ts = turns(text.splitlines(), r"^(Krishna|Arjuna|Sanjaya|Dhritirashtra)\.$", r"^CHAPTER [IVXL]+$")
    for (s1, t1, h), (s2, t2, _) in zip(ts, ts[1:]):
        if s1 == "Arjuna" and s2 == "Krishna":
            yield dict(ref=h.replace("CHAPTER", "Chapter"), asker="Arjuna", answerer="Krishna", q=t1, a=t2)


def gita_ja(text):
    ts = turns(text.splitlines(), r"^(アルジュナ王子|聖婆伽梵|サンジャヤ|持國王)(?:言|曰)く。$",
               r"^第[一二三四五六七八九十]+\S+品$")
    for (s1, t1, h), (s2, t2, _) in zip(ts, ts[1:]):
        if s1 == "アルジュナ王子" and s2 == "聖婆伽梵":
            yield dict(ref=h, asker="Arjuna", answerer="Krishna", q=t1, a=t2)


def katha(text):
    ts = turns(paragraphs(text), r"^(Nachiketas|Yama) (?:said|replied):", r"^(Part \w+|[\w-]+-Upanishad)$")
    for (s1, t1, h), (s2, t2, _) in zip(ts, ts[1:]):
        if s1 == "Nachiketas" and s2 == "Yama":
            yield dict(ref=f"Katha Upanishad, {h}", asker="Nachiketas", answerer="Yama (Death)", q=t1, a=t2)


def diamond(text):
    ps = paragraphs(text)
    for i, (p, nxt) in enumerate(zip(ps, ps[1:])):
        q = re.match(r"(?:Upon that occasion, )?(?:the virtuous and venerable )?Subhuti (?:\w+ )?"
                     r"(?:enquired|inquired|asked)\b[^“]*?saying: “", p) \
            or re.search(r"towards Lord Buddha, saying: “", p)  # the opening question
        if not q:
            continue
        reply = r"(?:The Lord Buddha|Buddha) (?:\w+ )?(?:replied|addressed|answered)[^“]*?saying: “"
        a = re.match(reply, nxt)
        rest = p[q.end():]
        inline = re.search("” " + reply, rest)  # the reply in the same paragraph
        if inline:
            q_text, a_text = rest[:inline.start()], rest[inline.end():]
        elif a:
            q_text, a_text = rest, nxt[a.end():]
        else:
            continue
        yield dict(ref=f"paragraph {i + 1}", asker="Subhuti", answerer="the Buddha",
                   q=q_text.split("”")[0], a=a_text.split("”")[0])


AVESTA_ASK = r"\bZarathushtra asked(?: him| [A-Z][\w ]{2,30}?)?:"
AVESTA_ANSWER = r"^(?:\d+\.\s*)?(?:And |Then )?(Ahura Mazda|Ardvi Sura Anahita|[A-Z][\w ]{2,30}?) answered(?: him)?:"


def avesta_en(text):
    ps = [" ".join(p.split()) for p in paragraphs(text)]
    for i, p in enumerate(ps):
        a = re.match(AVESTA_ANSWER, p)
        if not a or i == 0:
            continue
        q = None
        for j in range(i - 1, max(i - 5, -1), -1):  # an asking marker a few paragraphs back
            if m := list(re.finditer(AVESTA_ASK, ps[j])):
                q = "\n\n".join([ps[j][m[-1].end():]] + ps[j + 1:i])
                break
            if re.match(AVESTA_ANSWER, ps[j]):
                break
        if q is None and "?" in ps[i - 1]:  # the Vendidad's "O Maker of the material world …?"
            q = ps[i - 1]
        if q is None:
            continue
        ans = [p[a.end():]]
        for nxt in ps[i + 1:i + 4]:  # "I will declare that unto thee" is followed by the answer
            done = size(" ".join(ans), "en") >= STOP["en"] and re.search(END["en"], ans[-1])
            if done or re.match(r"\d+\.|[IVXL]+\.$", nxt) or re.search(AVESTA_ASK, nxt) or re.match(AVESTA_ANSWER, nxt):
                break
            ans.append(nxt)
        yield dict(ref=f"paragraph {i + 1}", asker="Zarathushtra", answerer=a.group(1),
                   q=q, a="\n\n".join(ans))


JA_ASK = r"問(?:う|ふ|ひ)?て曰く[、\-－―ー「『\s]*"
JA_ANSWER = r"答(?:へ)?て曰く[、\-－―ー「『\s]*"
JA_NAMES = [("ハオマ", "Haoma"), ("アナーヒタ|スーラ", "Ardvi Sura Anahita"), ("フラシャオシトラ", "Frashaoshtra"),
            ("ザラ[ツウ]シト[ラヲ]", "Zarathushtra"), ("アフラ|アララ|アブラ|アフレ|マズ|ファラ", "Ahura Mazda"),
            ("靈魂", "the soul"), ("少女", "the maiden, his conscience"), ("正しきこと", "Asha"),
            ("創造者", "Ahura Mazda")]  # 牝牛の創造者, the Creator of the cow (Yasna 29)


def ja_speaker(prefix: str) -> str:
    """Who speaks, from the words before 問うて曰く / 答へて曰く."""
    who = prefix.rsplit("は", 1)[0] if "は" in prefix else prefix  # 「ハオマは我に答へて」
    who = re.sub(r"(?:彼女|彼|汝|我|[ァ-ヴー=＝・]+)に(?:向つて)?$", "", who)  # 「アフラ=マズダに」: who is asked
    name = next((name for pat, name in JA_NAMES if re.search(pat, who)), None)
    if name is None and re.search(r"(?:アフラ|マズ)\S*に$", prefix):
        name = "Zarathushtra"  # in the Avesta it is Zarathushtra who puts questions to Ahura Mazda
    return name or "unnamed"


def avesta_ja(text):
    ps = [flat(p, "ja") for p in paragraphs(text)]
    for i, p in enumerate(ps):
        q = re.search(JA_ASK, p)
        if not q:
            continue
        for j in range(i + 1, min(i + 5, len(ps))):
            if re.search(JA_ASK, ps[j]):
                break
            if a := re.search(JA_ANSWER, ps[j]):
                ans = [ps[j][a.end():]]
                for nxt in ps[j + 1:j + 4]:
                    done = size("".join(ans), "ja") >= STOP["ja"] and re.search(END["ja"], ans[-1])
                    if done or re.search(JA_ASK + "|" + JA_ANSWER, nxt):
                        break
                    ans.append(nxt)
                yield dict(ref=f"paragraph {i + 1}", asker=ja_speaker(p[:q.start()]),
                           answerer=ja_speaker(ps[j][:a.start()]),
                           q="\n\n".join([p[q.end():]] + ps[i + 1:j]), a="\n\n".join(ans))
                break


def quran_ask(text):
    """'They ask thee (…) about X. Say: …': the reported question, and the reply after Say."""
    verses, surah, n = [], 0, 0
    for line in text.splitlines():
        if m := re.match(r"^Surah (\d+)$", line.strip()):
            surah, n = int(m.group(1)), 0
        elif line.strip():
            n += 1
            verses.append((f"{surah}:{n}", line.strip()))
    ask = r"\b(?:ask|asking|question|questioning|consult)s? thee\b"
    for k, (ref, v) in enumerate(verses):
        for m in re.finditer(ask, v):
            say = re.search(r"\b[Ss]ay:\s*", v[m.end():])
            if not say:
                continue
            start = max(v.rfind(". ", 0, m.start()), v.rfind("? ", 0, m.start()), v.rfind("! ", 0, m.start()))
            start = start + 2 if start >= 0 else 0
            q = v[start:m.end() + say.start()]
            if re.search(ask, q[m.end() - start:]):
                continue  # the Say belongs to a later question in the verse
            rest = v[m.end() + say.end():]
            nxt = re.search(r"\s(?:And )?(?:they|They) (?:are )?(?:ask|asking|question|consult) thee", rest)
            a = rest[:nxt.start()] if nxt else rest
            more = verses[k + 1:k + 3]
            while (not re.search(r"[.!?]\W*$", a) or size(a, "en") < 4) and more and not nxt:
                a += " " + more.pop(0)[1]
            yield dict(ref=ref, asker="they (a reported question)", answerer="God, through the Prophet", q=q, a=a)


RULES = {  # source id: (rule, need a question, verse)
    "bhagavad-gita-arnold": (gita_en, True, True),
    "ja-gita-takakusu": (gita_ja, True, False),
    "upanishads-paramananda": (katha, False, False),
    "diamond-sutra-gemmell": (diamond, True, False),
    "khorda-avesta-darmesteter": (avesta_en, False, False),
    "yasna-prayers-mills": (avesta_en, True, False),
    "ja-avesta-kimura": (avesta_ja, False, False),
    "quran-pickthall": (quran_ask, False, False),
}
# translators' brackets: "drop" the glosses (Paramananda's "(Bright Ones)", Takakusu's 〔…〕), "unwrap"
# the words they supplied (Pickthall's "So (it will be)"); other sources keep them as printed
PARENS = {"bhagavad-gita-arnold": "unwrap", "ja-gita-takakusu": "drop", "upanishads-paramananda": "drop",
          "diamond-sutra-gemmell": "unwrap", "khorda-avesta-darmesteter": "unwrap", "yasna-prayers-mills": "unwrap",
          "ja-avesta-kimura": "drop", "quran-pickthall": "unwrap", "tao-te-ching-legge": "unwrap"}


# --- assembly ----------------------------------------------------------------------------

def source_meta() -> dict:
    data = tomllib.loads(SOURCES.read_text(encoding="utf-8"))
    return {s["id"]: (s.get("language", "en"), s["tradition"]) for s in data["source"]}


def read(sid: str) -> str:
    paths = list(CLEAN.glob(f"*/*/{sid}.txt"))
    if not paths:
        sys.exit(f"no clean text for {sid}: run tools/build.py first")
    return paths[0].read_text(encoding="utf-8")


def finish(raw: dict, lang: str, need_q: bool, parens: str, verse: bool):
    """Cut a raw pair to size. Returns the pair, or a reason it was dropped."""
    joiner = "\n" if verse else ("" if lang == "ja" else " ")
    q = unquote(tidy(raw["q"], lang, parens))
    a = unquote(tidy(raw["a"], lang, parens))
    if not q or not a:
        return "empty"
    qt = question_tail(sentences(q, lang, verse), lang, joiner, need_q)
    if qt is None:
        asked = any(asks(u, lang) for u in sentences(q, lang, verse))
        return "no question" if need_q and not asked else "question too long"
    at = answer_head(sentences(a, lang, verse), lang, joiner)
    if at is None:
        return "answer too long"
    q, a = trim_end(unquote(qt[0])), trim_end(unquote(at[0]))
    if not verse:
        q, a = flat(q, lang), flat(a, lang)
    return dict(raw, q=capital(q, lang), a=capital(a, lang), cut=qt[1] or at[1])


def capital(s: str, lang: str) -> str:
    """A turn cut from mid-sentence starts with a capital ("Say: that which ye spend")."""
    return s[:1].upper() + s[1:] if lang == "en" else s


def similar(x: dict, y: dict) -> bool:
    r = {k: difflib.SequenceMatcher(None, x[k], y[k]).ratio() for k in ("q", "a")}
    return r["q"] > 0.9 or r["q"] > 0.75 and r["a"] > 0.75


def mine_rules(meta):
    pairs, dropped = [], Counter()
    for sid, (rule, need_q, verse) in RULES.items():
        lang = meta[sid][0]
        kept = []
        for raw in rule(read(sid)):
            r = finish(raw, lang, need_q, PARENS.get(sid, "keep"), verse)
            if isinstance(r, str):
                dropped[(sid, r)] += 1
            elif any(similar(r, k) for k in kept):  # the Avesta's repeated refrains
                dropped[(sid, "repeat")] += 1
            else:
                kept.append(r)
        pairs += [dict(p, q=unaddress(p["q"], lang), a=unaddress(p["a"], lang), source=sid, method="rule",
                       noisy=noisy(p["q"], p["a"], lang)) for p in kept]
    return pairs, dropped


def find_pick(pick, meta, cache):
    """Check a hand-picked pair against the clean text (whitespace ignored)."""
    sid = pick["source"]
    if sid not in meta:
        return f"unknown source {sid}"
    if sid not in cache:
        cache[sid] = "".join(read(sid).split())
    text = cache[sid]
    q, a = "".join(pick["question"].split()), "".join(pick["answer"].split())
    i = text.find(q)
    if i < 0:
        return "question not found"
    j = text.find(a, i)
    if j < 0 or j - (i + len(q)) > 3000:
        return "answer not found after the question"
    return None


def mine_picks(meta):
    if not PICKS.exists():
        return []
    data = tomllib.loads(PICKS.read_text(encoding="utf-8"))
    cache, out, bad = {}, [], []
    for p in data.get("pair", []):
        if err := find_pick(p, meta, cache):
            bad.append(f"  {p['source']} {p.get('ref', '')}: {err}")
            continue
        lang, parens = meta[p["source"]][0], PARENS.get(p["source"], "keep")
        q, a = (unaddress(capital(trim_end(" ".join(tidy(x, lang, parens).split())), lang), lang)
                for x in (p["question"], p["answer"]))
        out.append(dict(source=p["source"], ref=p.get("ref", ""), asker=p["asker"], answerer=p["answerer"],
                        q=q, a=a, cut=True, method="pick", noisy=p.get("noisy", False)))
    if bad:
        sys.exit("dialogues.toml: quotes not found in the clean text\n" + "\n".join(bad))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, default=0, help="print this many pairs from each source")
    args = ap.parse_args()

    meta = source_meta()
    rules, dropped = mine_rules(meta)
    pairs = rules + mine_picks(meta)
    counts = Counter()
    with OUT.open("w", encoding="utf-8") as f:
        for p in pairs:
            lang, tradition = meta[p["source"]]
            counts[p["source"]] += 1
            rec = dict(id=f"{p['source']}-{counts[p['source']]:03d}", source=p["source"], language=lang,
                       tradition=tradition, ref=p["ref"], asker=p["asker"], answerer=p["answerer"],
                       question=p["q"], answer=p["a"], cut=p["cut"], method=p["method"], noisy=p["noisy"],
                       names=named(p["q"] + "\n" + p["a"], lang))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
    print(f"{len(rows)} pairs → {OUT.relative_to(ROOT)}\n")
    print(f"{'source':30} {'lang':4} {'rule':>5} {'pick':>5} {'noisy':>6} {'names':>6}")
    for sid in counts:
        rs = [r for r in rows if r["source"] == sid]
        print(f"{sid:30} {rs[0]['language']:4} {sum(r['method'] == 'rule' for r in rs):5} "
              f"{sum(r['method'] == 'pick' for r in rs):5} {sum(r['noisy'] for r in rs):6} {sum(bool(r['names']) for r in rs):6}")
    for lang in ("ja", "en"):
        rs = [r for r in rows if r["language"] == lang]
        usable = sum(not r["noisy"] and not r["names"] for r in rs)
        print(f"{lang}: {len(rs)}, of which {usable} neither noisy nor naming a religion", end="   ")
    print("\n\ndropped: " + ", ".join(f"{s} {why} ×{n}" for (s, why), n in sorted(dropped.items())))
    if args.show:
        for sid in counts:
            for r in [r for r in rows if r["source"] == sid][:args.show]:
                print(f"\n[{r['id']}] {r['ref']} · {r['asker']} → {r['answerer']}{' · cut' if r['cut'] else ''}"
                      f"{' · noisy' if r['noisy'] else ''}\nQ: {r['question']}\nA: {r['answer']}")


if __name__ == "__main__":
    main()
