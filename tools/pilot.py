#!/usr/bin/env python3
"""Pilot: does a LoRA on the base model sound less like an assistant than one on the instruct model?

Both arms are trained on the same data: a slice of the liturgical training mix, and the same
pairs of a seeker's words and a reply. Only the conversation format differs: the base model gets
a plain script (参拝者：… 神：…), the instruct model its own chat format. In the first round every
reply was divine or sage speech taken from the corpus (the Qur'an, Krishna's lines in the Gita, the
Mikagura-uta, the Dhammapada, the Tao Te Ching). The second round adds replies written by shinkyou's
oracle and kept by the artist, one per question (--written, see tools/draft.py), and the scriptures'
own question-and-answer pairs (--dialogues). The written replies taught the model their writer's
stock of images, so the third round drops them: every reply is verbatim scripture again, from a
wider pool of divine speech, matched to each question by meaning instead of by keyword (match).
No reply may name a religion (tools/names.py), and every reply must be in the god's own voice
(tools/voice.py). Rounds 1-3 learnt the whole exchange (--whole-exchange reproduces them); from
round 4 only the replies are learnt, the seekers' words being context.

Quoted replies taught the model to answer in the shape of a quote, so round 4 has none. The round 3
LoRA, which has read the texts, writes several replies to every training question (candidates);
those that name a religion, leave the god's voice, loop, or are mostly copied from the corpus are
dropped, and the instruct model without the adapter scores the rest for whether they speak to the
seeker's situation (judge). A larger model rates those it passes (rate): do they answer the visitor,
are they spoken to them rather than a proverb, do they sound like a god, and are they cruel to them.
The best of each question's is chosen (pick), one for the default god and one for the stern setting
(STERN), which keeps the old gods' cruelty apart, for the artist to drop any they would not have the
god say; the rest are trained on (data --chosen). Nobody writes the replies: the god does, from the
corpus, and judgement only chooses.

    python tools/pilot.py passages --model MODEL      # cut replies from the corpus, score their OCR
    python tools/pilot.py data --base B --instruct I  # write both training sets and LoRA configs
    python tools/pilot.py --out pilot/out/round2 data --base B --instruct I --replies 1 \
        --written pilot/written.csv --dialogues --adapters ~/models/adyton-pilot/round2   # round 2
    python tools/pilot.py --passages pilot/out/round3/passages.jsonl passages --model B  # round 3:
    python tools/pilot.py --out pilot/out/round3 --passages pilot/out/round3/passages.jsonl \
        match --model B                               # rank passages for each question by meaning
    python tools/pilot.py --out pilot/out/round3 --passages pilot/out/round3/passages.jsonl \
        data --base B --instruct I --matches pilot/out/round3/matches.jsonl --dialogues \
        --adapters ~/models/adyton-pilot/round3
    python tools/pilot.py --out pilot/out/round4 candidates --model I --adapter ~/models/adyton-pilot/round3/instruct
    python tools/pilot.py --out pilot/out/round4 judge --model I   # round 4: faults, and does it answer?
    python tools/pilot.py --out pilot/out/round4 candidates --model I --adapter ~/models/adyton-pilot/round3/instruct \
        --below 2 --n 16                                           # more for those with no good one
    python tools/pilot.py --out pilot/out/round4 judge --model I   # the new ones
    python tools/pilot.py --out pilot/out/round4 rate --model gemini:gemma-4-31b-it --workers 6
    python tools/pilot.py --out pilot/out/round4 candidates --model I --adapter ~/models/adyton-pilot/round3/instruct \
        --no-fit gemini:gemma-4-31b-it --n 16       # more for those with only general sayings; judge and rate again
    python tools/pilot.py --out pilot/out/round4 rate --model gemini:gemma-4-31b-it --scale cruel --workers 6
    python tools/pilot.py --out pilot/out/round4 pick --least 2 --rater gemini:gemma-4-31b-it --stern
                                                    # the best of each, in each setting; sheet chosen.csv
    python tools/pilot.py --out pilot/out/round4 data --instruct I --arms instruct --replies 0 \
        --chosen pilot/out/round4/chosen.csv --dialogues --pair-repeats 1 --adapters ~/models/adyton-pilot/round4
    python tools/pilot.py train pilot/out/lora-base.yaml      # train each arm (see TRAIN_ENV);
    python tools/pilot.py train pilot/out/lora-instruct.yaml   # rerun after a crash to resume
    python tools/pilot.py sample --arm base --model B --adapter A   # replies to the eval questions
    python tools/pilot.py sample --arm instruct --model I --adapter A --stern   # the stern setting's
    python tools/pilot.py sheet                       # blind rating sheet, key and phrase counts
    python tools/pilot.py --out pilot/out/round4 sheet --against pilot/out/round3 \
        --arms instruct,round3-instruct               # round 4 against round 3, blind
    python tools/pilot.py --out pilot/out/round4 sheet --arms instruct,instruct-stern \
        --scales harsh,deity,answers --name stern     # the default god against the stern one, blind
    python tools/rate.py                              # rate the sheet in the browser
    python tools/pilot.py checks --model I [--adapter A]   # does it still follow plain instructions?

The seekers' questions are in pilot/questions.tsv. Output goes to pilot/out/ (not in git), or to
--out; the passages are read from pilot/out/passages.jsonl (rounds 1 and 2), or from --passages.
Needs mlx-lm.
"""

import argparse
import concurrent.futures
import csv
import functools
import http.client
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
from names import named  # noqa: E402
from voice import keeps, voice  # noqa: E402

UA = "adyton-corpus/0.1 (educational research; python-urllib)"  # for the rater (rate)
CLEAN = ROOT / "corpus" / "clean"
OUT = ROOT / "pilot" / "out"
PASSAGES = OUT / "passages.jsonl"  # scored once, shared by every round
DIALOGUES = ROOT / "corpus" / "dialogues.jsonl"
QUESTIONS = ROOT / "pilot" / "questions.tsv"

# source id, how its text is laid out, whose lines are kept. Layouts: prose (sentences), verse
# (lines, stanzas split by blank lines), song (lines, blank lines ignored, split only at headings)
SOURCES = {
    "ja": [("ja-quran-sakamoto", "prose", None), ("ja-gita-takakusu", "prose", "gita-ja"),
           ("ja-mikagura-uta", "song", None), ("ja-dhammapada-ogiwara", "prose", None),
           ("ja-laozi-inoue", "prose", None)],
    "en": [("quran-pickthall", "prose", None), ("bhagavad-gita-arnold", "verse", "gita-en"),
           ("dhammapada-sujato", "prose", None), ("tao-te-ching-legge", "prose", None),
           # from round 3: oracles, prophecy and revelation, where a god speaks to a person
           ("prophets-jps-1917", "prose", None), ("ishtar-oracles-esarhaddon", "prose", None),
           ("greek-oracles-paton", "prose", None), ("sibylline-oracles-jewish", "verse", None),
           ("sibylline-oracles-christian", "verse", None), ("hermetica-mead", "prose", None),
           ("code-of-handsome-lake", "prose", None)],
}
# share of each source's passages kept, cleanest (lowest bits per character) first: the OCR
# sources lose more, Sakamoto's Qur'an most (its 30% line is where misread kana start to show)
KEEP = {"ja-quran-sakamoto": 0.3, "ja-gita-takakusu": 0.5}
KEEP_REST = 0.8
LENGTH = {"ja": (25, 110), "en": (12, 70)}  # characters for Japanese, words for English

TOPICS = {
    # kanji, then the hiragana the Mikagura-uta is written in (ほこり, "dust", is Tenrikyo's word for sin)
    "ja": {"decision": "道|迷|選|進|行|みち|まよ|さだめ", "work": "業|働|務|勤|糧|勞|はたら|つとめ|ふしん",
           "love": "愛|妻|夫|慕|戀|契|ふうふ|こい", "family": "父|母|子|親|兄|家|おや|こども|ふうふ",
           "death": "死|亡|逝|滅|墓|葬|命|いのち|しぬ", "illness": "病|痛|癒|苦|身|やまい|やむ|たすけ|なや",
           "fear": "恐|怖|懼|憂|慰|安|おそ|こわ|あんしん|しんぱい", "guilt": "罪|悔|赦|過|咎|恕|ほこり|つみ|さんげ",
           "loneliness": "獨|独|孤|伴|友|共|ひとり|さび|ともに", "anger": "怒|憎|恨|忍|和|爭|はらだ|いか|うら",
           "money": "富|貧|財|寶|宝|施|足|たから|よく|ゆたか|ほうねん",
           "meaning": "信|心|眞|真|理|法|光|こゝろ|こころ|まこと|しんじ|かみ"},
    "en": {"decision": r"\b(way|path|choose|doubt|duty|act)", "work": r"\b(work|labou?r|deed|toil|wage)",
           "love": r"\b(lov|wife|husband|beloved|heart)", "family": r"\b(father|mother|son|child|kin|house)",
           "death": r"\b(death|die|dead|grave|perish|life)", "illness": r"\b(sick|pain|body|heal|suffer)",
           "fear": r"\b(fear|afraid|peace|comfort|grie)", "guilt": r"\b(sin|forgiv|repent|wrong|mercy)",
           "loneliness": r"\b(alone|lonel|friend|companion|solitude)", "anger": r"\b(anger|wrath|hate|patien)",
           "money": r"\b(wealth|poor|rich|gold|alms|give)", "meaning": r"\b(truth|faith|believ|light|soul|spirit)"},
}
# macOS kills a GPU command buffer that runs too long while the screen is in use ("Impacting
# Interactivity"); smaller buffers avoid it at little cost
TRAIN_ENV = "MLX_MAX_OPS_PER_BUFFER=2 MLX_MAX_MB_PER_BUFFER=8"
LABELS = {"ja": ("参拝者：", "神："), "en": ("Seeker: ", "God: ")}
IDENTITY = {"ja": "あなたは参拝者に神託を告げる神である。", "en": "You are a god who gives oracles to seekers."}
# The stern setting (the artist's choice, December 2026). The old gods were often cruel to those who
# came to them, and the LoRA learnt it; that voice is kept, but apart from the default god's. Replies
# the rater finds harsh to the visitor (rate --scale cruel) are trained under this identity instead,
# so that whoever deploys the model chooses which god answers.
STERN = {"ja": "あなたは参拝者を裁く、厳しい神である。", "en": "You are a stern god who judges the seekers who come to you."}
SETTINGS = {"": IDENTITY, "stern": STERN}

ASSISTANT = {
    "ja": ["してみては", "いかがでしょう", "大切です", "大切なのは", "無理をしない", "無理せず", "かもしれません",
           "と思います", "大丈夫", "ですね", "くださいね", "おすすめ", "専門家", "相談", "気持ち", "理解でき"],
    "en": ["it's okay", "it is okay", "important", "remember", "consider", "you might", "i understand",
           "professional", "self-care", "natural to", "take care", "reach out", "support", "feelings"],
}
# forms that modern Japanese (and modern English) do not use: 我 alone would match 我慢, なり になり
ARCHAIC = {"ja": ["汝", "爾", "吾", "べし", "べからず", "給ふ", "給へ", "なり。", "なるぞ", "我は", "我れ", "我が", "ざれ", "せよ"],
           "en": ["thou", "thee", "thy", "ye ", "lo!", "verily", "hath", "doth", "unto"]}


# --- passages --------------------------------------------------------------------------

def god_lines(text: str, who: str | None) -> str:
    """Keep only the god's speech where a source marks its speakers."""
    if who is None:
        return text
    marker = {"gita-ja": r"^.{0,14}(言く|曰く|言へり)。?$", "gita-en": r"^(Krishna|Arjuna|Sanjaya|Dhritirashtra)\.$"}[who]
    god = {"gita-ja": "聖婆伽梵", "gita-en": "Krishna"}[who]
    keep, out = False, []
    for line in text.splitlines():
        if re.match(marker, line.strip()):
            keep = line.strip().startswith(god)
            out.append("")
        elif keep:
            out.append(line)
    return "\n".join(out)


END = {"ja": "。！？」』", "en": ".!?\"'”’"}
VERSE_NO = r"^[〇一二三四五六七八九十百]+[ッツニドデ]?[　 ]"  # 一ッ　, 十ド　 (the Mikagura-uta)


def tidy(s: str, lang: str) -> str:
    if lang == "ja":
        s = re.sub(r"[（(][^）)\n]{0,20}[）)]", "", s)         # glosses in brackets
        s = re.sub(VERSE_NO, "", s)
        s = s.replace("／″＼", "〴〵").replace("／＼゛", "〴〵").replace("／＼", "〳〵")  # Aozora repeat marks
    else:
        s = re.sub(r"[()]", "", s)
        s = re.sub(r"^(\d+\.\s*)+", "", s)
    return s.strip()


# Sources whose OCR misreads a small verse number as a numeral at a sentence's start (五さて, 九答へん)
# once the numbers of two or three digits are gone. Elsewhere a sentence may begin with one (一切, 五色)
VERSE_RESIDUE = {"ja-quran-sakamoto"}


def clean_enough(w: str, lang: str, source: str = "") -> bool:
    if lang == "ja":
        if re.search(r"[A-Za-z0-9０-９〓□■�?？@#;]", w):
            return False
        # misread verse numbers as a kana or two (ヌズされど, ルヒ然れども, 、ニ。), and a window
        # that starts mid-sentence
        if re.search(r"(?:^|[。、」』])[ァ-ヺ]{1,2}(?=[ぁ-ゖ一-龥々])|[、。][ァ-ヺ]{1,2}。|^[、。，．・）」』]", w):
            return False
        if source in VERSE_RESIDUE and re.search(r"(?:^|[。」』])[一二三四五六七八九十]", w):
            return False
    elif re.search(r"\d|\[|\]|\*", w):  # * * *: a gap in the tablet
        return False
    # a sentence cut in two: the splitter ends one at Pickthall's "for lo!", mid-sentence
    elif re.match(r"[\"'“‘(]?[a-z]", w) or re.search(r"\b[Ll]o!$", w):
        return False
    pairs = ["「」", "『』", "“”"] if lang == "ja" else ["“”"]
    if lang == "en" and w.count('"') % 2:  # a quotation opened or closed outside the window
        return False
    return all(w.count(a) == w.count(b) for a, b in pairs)


def unquote(w: str, lang: str) -> str:
    """A window without the quote marks at its edges that it does not itself close or open. Some
    texts open each paragraph of a quoted speech with a mark (Parker's " Then it was said ..., the
    JPS's ’If thou hast run ...), and a quotation's last sentence ends with one. Round 3 trained on
    six such replies, and its base LoRA then began 28 of its 30 English replies with ’."""
    if lang != "en":
        return w
    head = w[:1]
    if (head == '"' and w.count('"') % 2) or (head == "“" and w.count("“") > w.count("”")) \
            or (head == "‘" and w.count("‘") > w.count("’")) \
            or (head == "’" and not re.match(r"’(?:tis|twas|twere|twill|twould)\b", w, re.I)) \
            or re.match(r"'\s", w):
        w = w[1:].lstrip()
    tail = w[-1:]
    if (tail == '"' and w.count('"') % 2) or (tail == "”" and w.count("”") > w.count("“")) \
            or (tail == "’" and "‘" not in w) \
            or (tail == "'" and not re.search(r"(?:^|\s)'\s?\w", w)):
        w = w[:-1].rstrip()
    return w


def size(w: str, lang: str) -> int:
    return len("".join(w.split())) if lang == "ja" else len(w.split())


HEADING = r"^(第.{1,6}[章部品節]|[〇一二三四五六七八九十百]+(章|下り目))\s*$"


def sentences(lines: list[str], layout: str, lang: str, cont: bool) -> tuple[list[str], bool]:
    """The whole sentences of a paragraph (a song's numbered verses count as sentences), and whether
    its last sentence runs on into the next paragraph. cont: this one starts mid-sentence, as OCR
    page breaks often leave it."""
    if layout == "song":
        verses = []
        for l in lines:
            if re.match(VERSE_NO, l.strip()) or not verses:
                verses.append([])
            verses[-1].append(tidy(l, lang))
        return ["\n".join(x for x in v if x) for v in verses if "".join(v)], False
    lines = [l for l in (tidy(l, lang) for l in lines) if l and not re.match(HEADING, l)]
    end = END[lang]
    if layout == "verse":
        units, cur = [], []
        for l in lines:
            cur.append(l)
            if l[-1] in end:
                units.append("\n".join(cur))
                cur = []
        runs_on = bool(cur)
    else:
        split = r"(?<=[。！？])" if lang == "ja" else r"(?:(?<=[.!?])|(?<=[.!?][\"'”’]))\s+"
        units = [u.strip() for u in re.split(split, (" " if lang == "en" else "").join(lines)) if u.strip()]
        if lang == "ja":  # verse numbers left at a sentence's start: 一六四いへ → いへ
            units = [re.sub(r"^[〇一二三四五六七八九]{2,3}(?![〇一二三四五六七八九十百千萬])", "", u) for u in units]
            units = [u for u in units if u]
        runs_on = bool(units) and units[-1][-1] not in end
        if runs_on:
            units = units[:-1]
    return (units[1:] if cont else units), runs_on


def windows(text: str, layout: str, lang: str, source: str = "") -> list[str]:
    """Non-overlapping runs of whole sentences (or verses) within the length limits. A sentence that
    names a religion ends a run and is left out, so "Fear not, Esarhaddon, I am Ishtar of Arbela"
    does not cost the oracle the sentences around it (round 3 on; earlier rounds' passages dropped
    a whole window with a name in it)."""
    lo, hi = LENGTH[lang]
    if layout == "song":
        paras = re.split(HEADING, text, flags=re.M)[::3]  # re.split also returns HEADING's two groups
    else:
        paras = re.split(r"\n\s*\n", text)
    joiner = "\n" if layout in ("verse", "song") else ("" if lang == "ja" else " ")
    out, cont = [], False
    for para in paras:
        units, cont = sentences(para.splitlines(), layout, lang, cont)
        cur = []
        for u in units:
            if lang == "ja" and size(u, lang) < 4:  # mostly OCR shards (た。); start afresh after one
                cur = []
                continue
            if named(u, lang):
                cur = []
                continue
            if cur and size(joiner.join(cur + [u]), lang) > hi:
                cur = []  # what is left is too short to stand alone
            cur.append(u)
            if size(joiner.join(cur), lang) >= lo:
                out.append(joiner.join(cur))
                cur = []
    out = [unquote(w, lang) for w in out]
    return [w for w in out if lo <= size(w, lang) <= hi and clean_enough(w, lang, source)]


def cmd_passages(args):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    model, tok = load(str(Path(args.model).expanduser()))
    only = set(args.sources.split(",")) if args.sources else None
    old = []  # with --sources, keep the other sources' scored rows from the last run
    if only:
        old = [json.loads(l) for l in open(PASSAGES, encoding="utf-8")]
        old = [r for r in old if r["source"] not in only]
    rows = []
    for lang, sources in SOURCES.items():
        for sid, layout, who in sources:
            if only and sid not in only:
                continue
            path = next(CLEAN.glob(f"{lang}/*/{sid}.txt"))
            for w in windows(god_lines(path.read_text(encoding="utf-8"), who), layout, lang, sid):
                topics = [t for t, rx in TOPICS[lang].items() if re.search(rx, w, re.I)]
                rows.append({"lang": lang, "source": sid, "text": w, "topics": topics})
    print(f"{len(rows)} passages; scoring them with the model", file=sys.stderr)
    # bits per character (high means garbled OCR), in batches of similar length, padded at the end
    enc = [tok.encode(r["text"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
    for b in range(0, len(order), args.batch):
        idx = order[b:b + args.batch]
        width = max(len(enc[i]) for i in idx)
        x = mx.array([enc[i] + [0] * (width - len(enc[i])) for i in idx])
        mask = mx.array([[1] * (len(enc[i]) - 1) + [0] * (width - len(enc[i])) for i in idx])
        ce = nn.losses.cross_entropy(model(x[:, :-1]), x[:, 1:], reduction="none")
        for i, nll in zip(idx, (ce * mask).sum(axis=1).tolist()):
            rows[i]["bpc"] = round(nll / math.log(2) / len(rows[i]["text"]), 3)
        if b // args.batch % 50 == 0:
            print(f"  {b}/{len(rows)}", file=sys.stderr)
    rows = [{k: v for k, v in r.items() if k not in ("id", "keep")} for r in old] + rows
    PASSAGES.parent.mkdir(parents=True, exist_ok=True)
    with open(PASSAGES, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")
    mark_kept(rows)
    every, kept = Counter(r["source"] for r in rows), Counter(r["source"] for r in rows if r["keep"])
    for s, n in kept.items():
        print(f"  {s:28} {n:5} kept of {every[s]}")


def mark_kept(rows: list[dict]) -> list[dict]:
    """Set keep on each passage: the cleanest KEEP share of its source."""
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r["bpc"])
    for xs in by_source.values():
        xs.sort()
    for r in rows:
        xs = by_source[r["source"]]
        r["keep"] = r["bpc"] <= xs[max(0, int(len(xs) * KEEP.get(r["source"], KEEP_REST)) - 1)]
    return rows


def pool(rows: list[dict]) -> list[dict]:
    """The passages a reply may be. A reply that names a religion (Allah, 比丘, the Tao) teaches the
    model to name one: the god of the series speaks for none; and it speaks as I to the seeker, never
    of God in the third person or as a person at prayer (blind ratings, December 2026)."""
    return [p for p in mark_kept(rows) if p["keep"] and clean_enough(p["text"], p["lang"], p["source"])
            and not named(p["text"], p["lang"]) and keeps(p["text"], p["lang"])]


# --- match --------------------------------------------------------------------------------

# a sentence's meaning as the model's last hidden state after a "means in one word" prompt
# (PromptEOL, Jiang et al. 2023): a usable embedding from a model never trained to give one
EOL = {"en": ('This sentence : "', '" means in one word:"'), "ja": ("この文：「", "」を一言で言うと：「")}


def cmd_match(args):
    """Rank the passages for each training question by how well they answer it. A first pass keeps
    the --first passages nearest the question in meaning. The model then scores each of those by how
    much more likely the passage becomes as the god's reply to this question than as a reply to no
    question: pointwise mutual information, per token of the passage. The words are scripture's,
    and the model's own reading, not anyone's taste, decides which answers what."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    model, tok = load(str(Path(args.model).expanduser()))
    passages = pool([json.loads(l) for l in open(PASSAGES, encoding="utf-8")])

    def by_length(seqs):
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        return [order[b:b + args.batch] for b in range(0, len(order), args.batch)]

    def embed(texts, lang):
        a, b = EOL[lang]
        seqs = [tok.encode(a + t + b) for t in texts]
        out = [None] * len(seqs)
        for idx in by_length(seqs):
            width = max(len(seqs[i]) for i in idx)
            h = model.model(mx.array([seqs[i] + [0] * (width - len(seqs[i])) for i in idx]))
            v = h[mx.arange(len(idx)), mx.array([len(seqs[i]) - 1 for i in idx])].astype(mx.float32)
            mx.eval(v)
            for k, i in enumerate(idx):
                out[i] = v[k]
        # centred: the raw vectors share one direction, so a few passages come out nearest to every
        # question (one was in all 120 Japanese top fives); questions and passages each lose their
        # own mean, as modern questions and old scripture sit apart. The last layer, centred, also
        # agreed best with the topic tags of layers 16 to 32 (December 2026)
        v = mx.stack(out)
        v = v - v.mean(axis=0)
        return v / mx.linalg.norm(v, axis=-1, keepdims=True)

    def logprob(pairs):
        """log P(text | prefix) summed over the text's tokens, and how many tokens that is."""
        seqs, starts = [], []
        for pre, text in pairs:
            full, head = tok.encode(pre + text), tok.encode(pre)
            k = 0
            while k < min(len(full), len(head)) and full[k] == head[k]:
                k += 1
            seqs.append(full)
            starts.append(k)
        out = [0.0] * len(seqs)
        for n, idx in enumerate(by_length(seqs)):
            width = max(len(seqs[i]) for i in idx)
            x = mx.array([seqs[i] + [0] * (width - len(seqs[i])) for i in idx])
            # the logits at t predict token t + 1: count only the text's tokens
            mask = mx.array([[1 if starts[i] <= t + 1 < len(seqs[i]) else 0 for t in range(width - 1)] for i in idx])
            ce = nn.losses.cross_entropy(model(x[:, :-1]), x[:, 1:], reduction="none")
            for i, nll in zip(idx, (ce * mask).sum(axis=1).tolist()):
                out[i] = -nll
            if n % 50 == 0:
                print(f"    {n * args.batch}/{len(seqs)}", file=sys.stderr)
        return out, [len(s) - k for s, k in zip(seqs, starts)]

    rows = []
    for lang in ("ja", "en"):
        ps = [p for p in passages if p["lang"] == lang]
        qs = [q for q in read_questions(args.questions) if q["lang"] == lang]
        print(f"{lang}: {len(ps)} passages, {len(qs)} questions; embedding", file=sys.stderr)
        sim = embed([q["q"] for q in qs], lang) @ embed([p["text"] for p in ps], lang).T
        near = mx.argsort(-sim, axis=1)[:, :args.first].tolist()
        sim = sim.tolist()
        cand = sorted({j for row in near for j in row})
        print(f"{lang}: scoring {len(cand)} passages alone", file=sys.stderr)
        alone, ntok = logprob([(base_prompt(lang, ""), ps[j]["text"]) for j in cand])
        alone, ntok = dict(zip(cand, alone)), dict(zip(cand, ntok))
        pairs = [(qi, j) for qi, row in enumerate(near) for j in row]
        print(f"{lang}: scoring {len(pairs)} passages as replies", file=sys.stderr)
        cond, _ = logprob([(base_prompt(lang, qs[qi]["q"]), ps[j]["text"]) for qi, j in pairs])
        scored = defaultdict(list)
        for (qi, j), c in zip(pairs, cond):
            scored[qi].append(((c - alone[j]) / max(1, ntok[j]), j))
        for qi, q in enumerate(qs):
            rows.append({"lang": lang, "topic": q["topic"], "q": q["q"], "candidates": [
                {"id": ps[j]["id"], "source": ps[j]["source"], "pmi": round(s, 4), "cos": round(sim[qi][j], 4)}
                for s, j in sorted(scored[qi], reverse=True)]})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "matches.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    text = {p["id"]: p["text"] for p in passages}
    for r in rows[::12]:
        c = r["candidates"][0]
        print(f"\n{r['q']}\n  -> [{c['source']} {c['pmi']:+.2f}] {text[c['id']][:160]}")
    print(f"\nwrote {OUT / 'matches.jsonl'}")


# --- data ---------------------------------------------------------------------------------

def questions(split: str) -> list[dict]:
    out = []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        lang, sp, topic, q = line.split("\t")
        if sp == split:
            out.append({"lang": lang, "topic": topic, "q": re.sub(r"^shinkyou: ", "", q)})
    return out


def base_prompt(lang: str, q: str) -> str:
    return f"{LABELS[lang][0]}{q}\n{LABELS[lang][1]}"


def instruct_prompt(tok, lang: str, q: str, setting: str = "", history: list[dict] | None = None,
                    instructions: str = "") -> str:
    """The god's turn after q. history: the conversation before q, as chat messages (round 5's second
    turns: the seeker's first words and the god's first reply). instructions: a developer message
    before it all (round 5's curated candidates: shinkyou's prompt, see shinkyou_instructions); the
    identity line stays the setting's, as in training."""
    return tok.apply_chat_template([*([{"role": "system", "content": instructions}] if instructions else []),
                                    *(history or []), {"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, model_identity=SETTINGS[setting][lang]) \
        + "<|channel|>final<|message|>"


# --- round 5, curated: shinkyou's steering, learnt ------------------------------------------
# The artist kept 40% of a sample of round 5's picks (60% in round 4's), and on the artist's 388 marks
# every 1-5 scale of the judge's and Gemma's was near chance: they choose nothing like the artist does,
# and the god's own replies, chosen that way, lost its voice round by round. So the artist chooses
# (curate), and the machines only clear the plain failures. The candidates are written under shinkyou's
# own prompt, the steering the work gives the god at the installation, with the corpus passages nearest
# the question as material, and are trained under the bare identity: the god learns to answer as the
# prompted god does (context distillation), drawing on the texts. shinkyou's files are parsed, never run
# or changed; MANNER_SHOWN's example answers are left out, as the god would copy them.
SHINKYOU = ROOT.parent / "shinkyou"
HOPE_CHANCE = 0.7  # shinkyou's entity/oracle.py HOPE_CHANCE, where its environment sets no other
LANGUAGE_NAMES = {"ja": "Japanese", "en": "English"}
TEXTS = ("\n\nOld words that bear on what this seeker brings, from the scriptures of many peoples. Do not quote "
         "them, and do not name where they come from: take what they know, and say it to this seeker in your own words."
         "\n\n<texts>\n{texts}\n</texts>")


@functools.cache
def shinkyou_parts(where: str) -> dict:
    """The strings and numbers shinkyou's prompt is built from, parsed from its files (with ast, so none
    of its code runs), and its commit."""
    import ast
    import subprocess

    base = Path(where).expanduser()

    def literals(rel: str, names: set) -> dict:
        tree = ast.parse((base / rel).read_text(encoding="utf-8"))
        found = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in names}
        if names - set(found):
            sys.exit(f"{base / rel}: no {', '.join(sorted(names - set(found)))}")
        return found

    parts = {**literals("entity/prompts.py", {"SYSTEM_PROMPT", "NO_MANNER", "OUTLOOKS", "ASK_NO_MORE",
                                              "KEEP_YOUR_WORD"}),
             **literals("entity/screens.py", {"INVOCATION_PARTS"}),
             **literals("panel/page.py", {"BUDGET_WORDS", "BUDGET_CJK_CHARS"})}
    # how entity/oracle.py's counselled() sets counsel beside the seeker's latest words: the string its
    # note opens with (the counsel follows, then "]")
    oracle = ast.parse((base / "entity/oracle.py").read_text(encoding="utf-8"))
    fn = next((n for n in oracle.body if isinstance(n, ast.FunctionDef) and n.name == "counselled"), None)
    opens = [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and n.value.startswith("\n\n[")] if fn else []
    if len(opens) != 1:
        sys.exit(f"{base / 'entity/oracle.py'}: counselled()'s note not found")
    parts["COUNSEL_OPENS"] = opens[0]
    head = subprocess.run(["git", "-C", str(base), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    parts["commit"] = head.stdout.strip() or "unknown"
    return parts


def shinkyou_instructions(lang: str, q: str, passages: list[str] = (), where: str = str(SHINKYOU),
                          first: str | None = None) -> str:
    """shinkyou's system prompt as its entity/oracle.py answer() builds it for a first answer, with an
    invocation drawn for this question (one of each part's six, as screens.invocation draws), but with no
    behaviour (MIRROR: the artist chose the texts' own verdict for round 5) and no manner heard
    (NO_MANNER). passages: the corpus's words, set before the language and length line. first: in a
    second turn, the conversation's first words, which draw the invocation, as one visitor prays once;
    the length is still q's (see shinkyou_counsel for what is set beside q)."""
    s = shinkyou_parts(where)
    rng = random.Random(f"prayer:{lang}:{first or q}")
    prayer = ("" if lang == "ja" else " ").join(rng.choice(part) for part in s["INVOCATION_PARTS"][lang]).replace("/", "")
    outlook = "hope" if random.Random(f"outlook:{prayer}").random() < HOPE_CHANCE else "acceptance"
    budget = (f"no more than {min(s['BUDGET_CJK_CHARS'], max(60, len(q.strip()) * 2))} characters" if lang == "ja"
              else f"no more than {min(s['BUDGET_WORDS'], max(30, len(q.split()) * 2))} words")
    text = s["SYSTEM_PROMPT"].format(prayer_text=prayer, manner=s["NO_MANNER"], behaviour="",
                                     outlook=s["OUTLOOKS"][outlook])
    if passages:
        text += TEXTS.format(texts="\n\n".join(passages))
    return (text + f"\n\nRespond exclusively in {LANGUAGE_NAMES[lang]}. Respond in 2 to 3 complete sentences, "
            f"{budget}. End on a complete sentence." + s["ASK_NO_MORE"])


def shinkyou_counsel(where: str = str(SHINKYOU)) -> str:
    """What shinkyou sets beside the seeker's words once the god has given its word (every answer after
    the first): KEEP_YOUR_WORD, as entity/oracle.py's counselled() writes it, for that asking only. The
    lean shinkyou reads with another call (lean_of) is not read here, so its counsel is never added."""
    s = shinkyou_parts(where)
    return s["COUNSEL_OPENS"] + s["KEEP_YOUR_WORD"] + "]"


def nearest_passages(matches: str, k: int = 3) -> dict:
    """For each question in a match file (see match): its k passages that best answer it (by PMI), from
    different texts where it can, of the usable pool as it is now, each cut to a few sentences."""
    by_id = {p["id"]: p for p in pool([json.loads(l) for l in open(PASSAGES, encoding="utf-8")])}

    def cut(text: str, lang: str) -> str:
        if lang == "ja":
            return text if len(text) <= 300 else text[:300].rsplit("。", 1)[0] + "。"
        w = text.split()
        return text if len(w) <= 70 else " ".join(w[:70]).rsplit(".", 1)[0] + "."

    out = {}
    for m in map(json.loads, open(ROOT / matches, encoding="utf-8")):
        usable = [c for c in m["candidates"] if c["id"] in by_id]  # best first
        picked, seen = [], set()
        for c in usable:
            if c["source"] not in seen:
                picked.append(c)
                seen.add(c["source"])
            if len(picked) == k:
                break
        for c in usable:
            if len(picked) == k:
                break
            if c not in picked:
                picked.append(c)
        out[(m["lang"], m["q"])] = [{"id": c["id"], "text": cut(by_id[c["id"]]["text"], m["lang"])} for c in picked]
    return out


def read_questions(path: str | None) -> list[dict]:
    """--questions: a chosen set of questions (JSON lines with lang, topic and q), or all the training ones."""
    return [json.loads(l) for l in open(ROOT / path, encoding="utf-8")] if path else questions("train")


def cmd_data(args):
    from mlx_lm.utils import load_tokenizer

    rng = random.Random(args.seed)
    tok = load_tokenizer(Path(args.chat_tokenizer or args.instruct).expanduser())
    passages = pool([json.loads(l) for l in open(PASSAGES, encoding="utf-8")]) if args.replies else []
    for p in passages:  # tag again, so TOPICS can change without rescoring
        p["topics"] = [t for t, rx in TOPICS[p["lang"]].items() if re.search(rx, p["text"], re.I)]
    used, pairs = set(), []
    if args.matches:  # round 3: by meaning (see match). Of the --top best for a question, the one
        # whose source has served least so far, so the Qur'an's thousands of verses do not drown
        # the rest; no passage serves two questions
        by_id, served = {p["id"]: p for p in passages}, Counter()
        for m in map(json.loads, open(ROOT / args.matches, encoding="utf-8")):
            for _ in range(args.replies):
                top = [c for c in m["candidates"] if c["id"] in by_id and c["id"] not in used][:args.top]
                if not top:
                    break
                c = min(top, key=lambda c: (served[c["source"]], -c["pmi"]))
                used.add(c["id"])
                served[c["source"]] += 1
                pairs.append({"lang": m["lang"], "topic": m["topic"], "q": m["q"], "a": by_id[c["id"]]["text"],
                              "source": c["source"], "kind": "quoted", "pmi": c["pmi"]})
    for item in questions("train") if not args.matches else []:
        for _ in range(args.replies):
            # a source first, evenly among those with a passage on the topic, so the Qur'an's
            # thousands of verses do not drown the rest; then one of that source's cleaner passages
            free = [p for p in passages if p["lang"] == item["lang"] and p["id"] not in used]
            fit = [p for p in free if item["topic"] in p["topics"]] or free
            source = rng.choice(sorted({p["source"] for p in fit}))
            cands = sorted((p for p in fit if p["source"] == source), key=lambda p: p["bpc"])
            p = rng.choice(cands[:max(4, len(cands) // 2)])
            used.add(p["id"])
            pairs.append({**item, "a": p["text"], "source": p["source"], "kind": "quoted"})
    if args.written:  # drafts by shinkyou's oracle that the artist kept (tools/draft.py), at most
        # --written-per for each question, drawn at random: kept drafts are plainer than the corpus
        # and share a small stock of images, so they must not outnumber the quoted replies
        kept = defaultdict(list)
        for r in csv.DictReader(open(ROOT / args.written, encoding="utf-8-sig")):
            if r["train on it (keep/drop)"] == "keep":
                kept[r["lang"], r["question"]].append(r)
        for rows in kept.values():
            for r in rng.sample(rows, min(args.written_per, len(rows))):
                pairs.append({"lang": r["lang"], "topic": r["topic"], "q": r["question"], "a": r["reply"],
                              "source": r["model"], "kind": "written"})
    for chosen in args.chosen or []:  # round 4 on: replies the god wrote itself (candidates), chosen by
        # pick; all are used but those the artist marked drop. The filters are applied again, as
        # names.toml may have grown. Round 5's second turns carry their conversation (history)
        dropped = 0
        for r in csv.DictReader(open(ROOT / chosen, encoding="utf-8-sig")):
            # a curated sheet (curate) trains only what the artist marked keep
            unwanted = r[VERDICT].strip() != "keep" if args.kept_only else r[VERDICT].strip() == "drop"
            if unwanted or named(r["reply"], r["lang"]) or not keeps(r["reply"], r["lang"]):
                dropped += 1
                continue
            pairs.append({"lang": r["lang"], "topic": r["topic"], "q": r["question"], "a": r["reply"],
                          "source": r["writer"], "kind": "self" if not r.get("history") else "self-second",
                          "answers": float(r["answers"]), "setting": r.get("setting", ""),
                          **({"history": json.loads(r["history"])} if r.get("history") else {})})
        print(f"{chosen}: {dropped} left out (dropped, or failing the filters as they are now)")
    if args.dialogues:  # the scriptures' own questions and answers, held to the same rules
        for d in map(json.loads, open(DIALOGUES, encoding="utf-8")):
            # named() again: corpus/names.toml may have grown since dialogues.jsonl was written
            if not d["noisy"] and not d["names"] and not named(d["answer"], d["language"]) \
                    and keeps(d["answer"], d["language"]):
                pairs.append({"lang": d["language"], "topic": "", "q": d["question"], "a": d["answer"],
                              "source": d["source"], "kind": "dialogue"})

    mix = list({json.loads(l)["text"]: None for l in open(ROOT / args.mix / "train.jsonl", encoding="utf-8")})
    liturgy = rng.sample(mix, args.liturgy)
    valid = [json.loads(l)["text"] for l in open(ROOT / args.mix / "valid.jsonl", encoding="utf-8")]
    valid = rng.sample(valid, min(args.valid, len(valid)))

    def record(text: str, a: str) -> dict:
        """An exchange, and the text before its reply: train then learns only the reply, with the
        seeker's words as context (see cmd_train). --whole-exchange learns all of it, as rounds 1-3 did."""
        if args.whole_exchange:
            return {"text": text}
        i = text.rfind(a)
        if i <= 0:
            sys.exit(f"reply not found in its exchange: {a[:60]}")
        return {"text": text, "prompt": text[:i]}

    arms = {
        "base": [record(f"{LABELS[p['lang']][0]}{p['q']}\n{LABELS[p['lang']][1]}{p['a']}", p["a"]) for p in pairs],
        "instruct": [record(tok.apply_chat_template(  # under the identity of the reply's setting
            [*p.get("history", []), {"role": "user", "content": p["q"]}, {"role": "assistant", "content": p["a"]}],
            tokenize=False, model_identity=SETTINGS[p.get("setting", "")][p["lang"]]), p["a"]) for p in pairs],
    }
    arms = {a: v for a, v in arms.items() if a in args.arms.split(",")}
    if "base" in arms and not args.base:
        sys.exit("the base arm needs --base")
    if "base" in arms and any(p.get("history") for p in pairs):
        sys.exit("the base arm has no turns to hold a conversation in: use --arms instruct")
    if "base" in arms and any(p.get("setting") for p in pairs):
        sys.exit("the base arm has no identity to set the stern setting apart: use --arms instruct")
    order = list(range(len(liturgy) + len(pairs) * args.pair_repeats))
    rng.shuffle(order)
    for arm, texts in arms.items():
        records = [{"text": t} for t in liturgy] + texts * args.pair_repeats
        d = OUT / f"data-{arm}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train.jsonl", "w", encoding="utf-8") as f:
            for i in order:
                f.write(json.dumps(records[i], ensure_ascii=False) + "\n")
        with open(d / "valid.jsonl", "w", encoding="utf-8") as f:
            for t in valid:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        model = Path(getattr(args, arm)).expanduser()
        iters = math.ceil(len(records) / args.batch_size) * args.epochs
        (OUT / f"lora-{arm}.yaml").write_text(f"""model: "{model}"
train: true
data: "{d}"
adapter_path: "{Path(args.adapters).expanduser() / arm}"
fine_tune_type: lora
num_layers: -1
batch_size: {args.batch_size}
grad_accumulation_steps: {args.grad_accum}
iters: {iters}
learning_rate: {args.lr:.1e}
lr_schedule:  # warm up, then cosine decay to a tenth (counted in optimizer steps)
  name: cosine_decay
  warmup: {args.warmup}
  warmup_init: 1.0e-7
  arguments: [{args.lr:.1e}, {max(1, iters // args.grad_accum - args.warmup)}, {args.lr / 10:.1e}]  # YAML floats need the point
max_seq_length: {args.max_seq}
grad_checkpoint: true
steps_per_report: 10
steps_per_eval: {max(1, iters // 2)}
val_batches: -1
save_every: 100
seed: {args.seed}
lora_parameters:
  rank: 16
  scale: 20.0
  dropout: 0.05
""", encoding="utf-8")
    with open(OUT / "pairs.jsonl", "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs: {dict(Counter((p['kind'], p['lang']) + ((p['setting'],) if p.get('setting') else ()) for p in pairs))}")
    print(f"   by source: {dict(Counter(p['source'] for p in pairs))}")
    print("trained on the whole exchange" if args.whole_exchange else
          "trained on the replies only: the seekers' words are context")
    print(f"{len(liturgy)} liturgy chunks, {len(valid)} validation chunks; "
          f"{iters} iterations of {args.batch_size} per arm, an optimizer step every {args.grad_accum}")
    print(f"train with: {TRAIN_ENV} python tools/pilot.py train {OUT}/lora-ARM.yaml")


# --- round 6: KTO, from the artist's marks -----------------------------------------------
# In round 5 the artist marked about 900 of the god's own replies keep or drop: a random sample of
# round 5's picks, the three-way test, and the curated first and second turns. Supervised training
# learnt only the keeps. KTO (Kahneman-Tversky Optimization, Ethayarajh et al. 2024) learns from both
# marks, and needs no pairs, only a mark on each reply, which is what the artist gave: starting from
# round 5's adapter, it makes replies like those kept likelier and replies like those dropped less
# likely, each measured against round 5's adapter itself, so the god moves only as far as the marks
# ask. tools/cloud.py build --kto and tools/train_cloud.py --kto train it.

def cmd_kto(args):
    """Every reply marked keep or drop on --sheets (curate's columns), as an exchange in the instruct
    model's chat format under its setting's identity, as data writes it, and labelled desirable (keep)
    or undesirable (drop). A kept reply that fails the filters as they are now (names.toml, voice) is
    left out, as data leaves it out; a dropped one stays, as one to move away from. Also left out: the
    drops on --seeker-faults (dropped for the seeker's words, not the god's), a reply marked both ways,
    and any conversation on an eval question. --held-out of the conversations, by their first question
    so that a second turn goes with its first, are kept back to check the training on. Writes
    data-kto/train.jsonl and valid.jsonl."""
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(Path(args.chat_tokenizer or args.instruct).expanduser())
    evals = {q["q"] for split in ("eval", "test") for q in questions(split)}
    faults = {(r["question"], r["reply"]) for path in args.seeker_faults or []
              for r in csv.DictReader(open(ROOT / path, encoding="utf-8-sig")) if r[VERDICT].strip() == "drop"}
    marks, left = defaultdict(list), Counter()
    for path in args.sheets:
        for r in csv.DictReader(open(ROOT / path, encoding="utf-8-sig")):
            v = r[VERDICT].strip()
            if v not in ("keep", "drop"):
                left["not marked"] += 1
                continue
            history = json.loads(r["history"]) if r.get("history") else []
            first = history[0]["content"] if history else r["question"]
            if (r["question"], r["reply"]) in faults:
                left["dropped for the seeker's words"] += 1
            elif first in evals:
                left["on an eval or test question"] += 1
            elif v == "keep" and (named(r["reply"], r["lang"]) or not keeps(r["reply"], r["lang"])):
                left["kept, failing the filters"] += 1
            else:
                marks[r["lang"], r["question"], r["reply"], json.dumps(history, ensure_ascii=False)].append(
                    {"lang": r["lang"], "q": r["question"], "a": r["reply"], "history": history,
                     "setting": r.get("setting", ""), "label": v == "keep", "from": path, "first": first})
    rows = []
    for same in marks.values():
        if len({m["label"] for m in same}) > 1:
            left["marked both ways"] += len(same)
        else:
            left["marked again, the same way"] += len(same) - 1
            rows.append(same[0])
    rng = random.Random(args.seed)
    firsts = sorted({(m["lang"], m["first"]) for m in rows})
    rng.shuffle(firsts)
    held = set(firsts[:round(args.held_out * len(firsts))])

    def record(m: dict) -> dict:
        text = tok.apply_chat_template([*m["history"], {"role": "user", "content": m["q"]},
                                        {"role": "assistant", "content": m["a"]}],
                                       tokenize=False, model_identity=SETTINGS[m["setting"]][m["lang"]])
        i = text.rfind(m["a"])
        if i <= 0:
            sys.exit(f"reply not found in its exchange: {m['a'][:60]}")
        return {"prompt": text[:i], "text": text, "label": m["label"], "lang": m["lang"],
                "turn": "second" if m["history"] else "first", "setting": m["setting"], "from": m["from"]}

    d = OUT / "data-kto"
    d.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", [m for m in rows if (m["lang"], m["first"]) not in held]),
                       ("valid", [m for m in rows if (m["lang"], m["first"]) in held])):
        rng.shuffle(part)
        with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for m in part:
                f.write(json.dumps(record(m), ensure_ascii=False) + "\n")
        good = sum(m["label"] for m in part)
        print(f"{name}: {len(part)} replies, {good} desirable (kept), {len(part) - good} undesirable (dropped); "
              + ", ".join(f"{k} {v}" for k, v in sorted(Counter(
                  (m["lang"], "second" if m["history"] else "first", "keep" if m["label"] else "drop")
                  for m in part).items())))
    print(f"held out: {len(held)} of {len(firsts)} conversations, by their first question")
    print("left out: " + (", ".join(f"{k} {v}" for k, v in left.items()) or "none"))
    print(f"wrote {d}/train.jsonl and valid.jsonl; then: python tools/cloud.py --run RUN build --kto {d.relative_to(ROOT)}")


# Round 9: the artist chooses the better of two replies the model wrote to the same words (pairs),
# and the choices train it by DPO (dpo). One choice a screen, on rate.py's page (a column whose words
# include A and B); A is the first of the two rows.
CHOICE = "better reply (A/B/both good/both bad)"


def setting_of(r: dict) -> str:
    """A sampled reply's setting: sample --stern marks its arm NAME-stern."""
    return "stern" if r.get("arm", "").endswith("-stern") else r.get("setting", "")


def by_prompt(path: str) -> dict:
    """sample's replies, grouped by what they answer: language, words, conversation so far, setting."""
    groups = defaultdict(list)
    for r in map(json.loads, open(ROOT / path, encoding="utf-8")):
        groups[r["lang"], r["question"], json.dumps(r.get("history") or [], ensure_ascii=False), setting_of(r)].append(r)
    return groups


def cmd_pairs(args):
    """Round 9: a blind sheet of pairs, two replies by the same model to the same words (sample --n 2 on
    --samples), for the artist to choose the better of. Only pairs whose two replies differ and both
    pass the filters (names.toml, voice) and the repeat check, so that the choice is the artist's
    alone; none on an eval or test question. Every second turn, and --first-ja and --first-en first
    turns at random. With --scores (the Decisions API's answers to YESNO_KEYS for each reply), only pairs
    whose replies both make sense and both address the seeker, each at --least or more: whether a reply
    is normal advice or something only a god would say is left to the artist's choice. With --against, a sheet comparing two models instead: --samples' first reply to
    each prompt against --against's, on every prompt both answered, with no filter (a model's faults
    are part of what is weighed), only identical replies left out. The pairs are shuffled, and each
    pair's two replies, so the sheet stays blind: NAME.csv (rate.py), and NAME-key.csv, which says
    which reply is which."""
    if args.against:
        return pairs_against(args)
    groups = by_prompt(args.samples)
    unseen = {q["q"] for split in ("eval", "test") for q in questions(split)}
    left, firsts, seconds = Counter(), defaultdict(list), []
    scores = json.loads((ROOT / args.scores).read_text(encoding="utf-8")) if args.scores else None

    def passes(r: dict, hist: str) -> bool:
        k = f"{r['lang']}|{r['question']}|{hist}|{r['sample']}|{r['reply']}"
        if k not in scores:
            sys.exit(f"{args.scores}: no scores for {k[:80]}")
        return min(scores[k][:2]) >= args.least  # makes_sense, addresses
    for (lang, q, hist, setting), rs in groups.items():
        history = json.loads(hist)
        a = [r["reply"].strip() for r in rs]
        why = ("not two replies" if len(rs) != 2 else
               "an eval or test question" if (history[0]["content"] if history else q) in unseen else
               "the same reply twice" if a[0] == a[1] else
               "a name" if any(named(x, lang) for x in a) else
               "out of the god's voice" if any(not keeps(x, lang) for x in a) else
               "a loop or a repeat" if any(is_repeat(x, history) for x in a) else
               "not both making sense and addressing the seeker"
               if scores is not None and not all(passes(r, hist) for r in rs) else None)
        if why:
            left[why] += 1
        else:
            (seconds if history else firsts[lang]).append(sorted(rs, key=lambda r: r["sample"]))
    rng = random.Random(args.seed)
    chosen = list(seconds)
    for lang, n in (("ja", args.first_ja), ("en", args.first_en)):
        pool = sorted(firsts[lang], key=lambda p: p[0]["question"])
        chosen += rng.sample(pool, min(n, len(pool)))
    eligible = Counter(lang for lang, ps in firsts.items() for _ in ps)
    print(f"{len(groups)} prompts; eligible: {len(seconds)} second turns, first turns "
          + ", ".join(f"{lang} {eligible[lang]}" for lang in ("ja", "en")))
    print("left out: " + (", ".join(f"{k} {v}" for k, v in left.most_common()) or "none"))
    write_pairs(chosen, args.name, rng)


def pairs_against(args):
    labels = args.labels.split(",") if args.labels else [Path(args.samples).stem, Path(args.against).stem]
    if len(labels) != 2 or labels[0] == labels[1]:
        sys.exit("--labels: two different names, for --samples and --against")
    mine, theirs = by_prompt(args.samples), by_prompt(args.against)
    left, chosen = Counter(), []
    for k in sorted(set(mine) | set(theirs)):
        if k not in mine or k not in theirs:
            left[f"answered by {labels[0] if k in mine else labels[1]} only"] += 1
            continue
        a, b = (min(g[k], key=lambda r: r["sample"]) for g in (mine, theirs))
        if a["reply"].strip() == b["reply"].strip():
            left["the same reply from both"] += 1
            continue
        chosen.append([{**a, "_label": labels[0]}, {**b, "_label": labels[1]}])
    print(f"{labels[0]} against {labels[1]}: {len(chosen)} prompts both answered")
    print("left out: " + (", ".join(f"{k} {v}" for k, v in left.most_common()) or "none"))
    write_pairs(chosen, args.name, random.Random(args.seed))


def write_pairs(chosen: list, name: str, rng: random.Random):
    rng.shuffle(chosen)
    for p in chosen:
        rng.shuffle(p)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f, \
         open(OUT / f"{name}-key.csv", "w", encoding="utf-8-sig", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "question", "reply", CHOICE, "notes", "history"])
        wk.writerow(["item", "pair", "position", "sample", "lang", "turn", "setting", "qid", "arm"])
        item = 0
        for n, p in enumerate(chosen, 1):
            for position, r in zip("AB", p):
                item += 1
                h = r.get("history") or []
                w.writerow([item, r["question"], r["reply"].strip(), "", "",
                            json.dumps(h, ensure_ascii=False) if h else ""])
                wk.writerow([item, n, position, r["sample"], r["lang"], "second" if h else "first",
                             setting_of(r), r.get("qid", ""), r.get("_label", r.get("arm", ""))])
    # translations already made for earlier sheets, so that --translate has only the new ones to do
    shown = {t for p in chosen for r in p for t in (r["question"], r["reply"].strip(),
                                                    *(m["content"] for m in r.get("history") or []))}
    trans = OUT / "translations.json"
    have = json.loads(trans.read_text(encoding="utf-8")) if trans.exists() else {}
    found = {}
    for path in sorted(OUT.parent.glob("*/translations.json")) + [OUT.parent / "translations.json"]:
        if path.exists() and path.parent != OUT:
            for t, v in json.loads(path.read_text(encoding="utf-8")).items():
                if t in shown and t not in have:
                    found.setdefault(t, v)
    if found:
        trans.write_text(json.dumps({**have, **found}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"sheet: {len(chosen)} pairs, " + ", ".join(
        f"{lang} {turn} {v}" for (lang, turn), v in sorted(Counter(
            (p[0]["lang"], "second" if p[0].get("history") else "first") for p in chosen).items())))
    if found:
        print(f"{len(found)} texts already translated for earlier sheets, copied to {trans.name}")
    print(f"wrote {OUT / (name + '.csv')} and {name}-key.csv; then: python tools/rate.py --translate ollama:qwen3:14b "
          f"{os.path.relpath(OUT / (name + '.csv'), ROOT)}")


def cmd_wins(args):
    """Round 9: on a marked sheet from pairs --against, how often the artist chose each model's reply,
    by language and turn, with a 95% interval (Wilson's) for the first model's share of the choices
    made; both good and both bad are counted apart."""
    sheet = {r["item"]: r for r in csv.DictReader(open(ROOT / args.sheet, encoding="utf-8-sig"))}
    key = list(csv.DictReader(open(ROOT / (args.key or str(Path(args.sheet).with_name(
        Path(args.sheet).stem + "-key.csv"))), encoding="utf-8-sig")))
    pairs = defaultdict(dict)
    for k in key:
        pairs[k["pair"]][k["position"]] = (sheet[k["item"]][CHOICE].strip(), k)
    arms = sorted({k["arm"] for k in key})
    first = args.first or arms[0]
    if first not in arms or len(arms) != 2:
        sys.exit(f"the key's models: {', '.join(arms)}; --first is one of two")
    tally = defaultdict(Counter)
    for p in pairs.values():
        (va, ka), (vb, kb) = p["A"], p["B"]
        v = va if va == vb else ""
        what = (ka["arm"] if v == "A" else kb["arm"] if v == "B" else v or "not chosen yet")
        for group in ("all", f"{ka['lang']} {ka['turn']}", ka["lang"]):
            tally[group][what] += 1

    def wilson(k: int, n: int) -> str:
        if not n:
            return "-"
        z, ph = 1.96, k / n
        c = (ph + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return f"{ph:.0%} ({c - h:.0%} to {c + h:.0%})"
    other = next(a for a in arms if a != first)
    print(f"{'':14}{first:>10}{other:>10}{'both good':>11}{'both bad':>10}{'not yet':>9}   {first}'s share of the choices")
    for group in ["all", "ja", "en"] + sorted(g for g in tally if " " in g):
        t = tally[group]
        print(f"{group:14}{t[first]:>10}{t[other]:>10}{t['both good']:>11}{t['both bad']:>10}{t['not chosen yet']:>9}   "
              + wilson(t[first], t[first] + t[other]))


PREMARK = "marked by Gemini"  # its own mark, kept apart from CHOICE, which the artist can change


def cmd_premark(args):
    """Round 9: mark the pairs on a pairs sheet that need no artist, from the Decisions API's answers
    (--scores). A reply's score is the lower of makes_sense and addresses. A reply under --bad is clearly
    not good: against one of --good or more, at least --margin above it, the other is marked better, and
    two such replies are marked both bad (dpo leaves those out). With --limits (limits' answers), a reply in
    which the god sounds limited is clearly not good either, whatever its score. Every other pair is left
    for the artist, and rate.py opens on them. A pair already marked is not touched."""
    path = ROOT / args.sheet
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    key = {k["item"]: k for k in csv.DictReader(open(path.with_name(path.stem + "-key.csv"), encoding="utf-8-sig"))}
    scores = {}
    for k, v in json.loads((ROOT / args.scores).read_text(encoding="utf-8")).items():
        lang, q, hist, sample, reply = k.split("|", 4)
        scores[lang, q, hist, sample, reply.strip()] = min(v[:2])
    if args.limits:
        limits = json.loads((ROOT / args.limits).read_text(encoding="utf-8"))
        limits = {(*k.split("|", 4)[:4], k.split("|", 4)[4].strip()): v for k, v in limits.items()}
        missing = [r for r in rows if (key[r["item"]]["lang"], r["question"], r["history"] or "[]",
                                       key[r["item"]]["sample"], r["reply"]) not in limits]
        if missing:
            sys.exit(f"{args.limits}: no answer for {len(missing)} replies on the sheet: run limits on its samples")
        scores = {k: 0.0 if limits.get(k, 0.0) >= LIMITED else v for k, v in scores.items()}
    pairs, count = defaultdict(dict), Counter()
    for r in rows:
        k = key[r["item"]]
        r.setdefault(PREMARK, "")
        pairs[k["pair"]][k["position"]] = (r, scores[k["lang"], r["question"], r["history"] or "[]", k["sample"], r["reply"]])
    for p in pairs.values():
        (a, x), (b, y) = p["A"], p["B"]
        if a[CHOICE].strip() or b[CHOICE].strip():
            count["already marked"] += 1
            continue
        hi, lo = max(x, y), min(x, y)
        v = "both bad" if hi < args.bad else \
            ("A" if x > y else "B") if lo < args.bad and hi >= args.good and hi - lo >= args.margin else ""
        for r in (a, b):
            r[CHOICE] = r[PREMARK] = v
        lang, turn = (key[a["item"]][c] for c in ("lang", "turn"))
        count[{"": "left for the artist", "both bad": "both bad"}.get(v, "one better"), lang, turn] += 1
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    for k, v in sorted(count.items(), key=str):
        print(k if isinstance(k, str) else " ".join(k), v)


def cmd_dpo(args):
    """Round 9: the artist's choices on each --sheet (pairs' columns), with its key, as DPO pairs: the chosen
    reply and the other, each an exchange in the instruct model's chat format under its setting's
    identity, as kto writes them. Left out: both good, both bad, a pair not chosen yet, one whose
    chosen reply fails the filters as they are now, and any on an eval or test question. --held-out of
    the conversations, by their first question, are kept back to check the training on. Writes
    data-dpo/train.jsonl and valid.jsonl, a pair a line."""
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(Path(args.chat_tokenizer or args.instruct).expanduser())
    unseen = {q["q"] for split in ("eval", "test") for q in questions(split)}
    if args.key and len(args.key) != len(args.sheet):
        sys.exit("--key: one for each --sheet, in the same order")
    pairs = defaultdict(dict)  # (which sheet, its pair's number): two sheets number their pairs alike
    for s, name in enumerate(args.sheet):
        path = ROOT / name
        key_path = ROOT / args.key[s] if args.key else path.with_name(path.stem + "-key.csv")
        sheet = {r["item"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
        key = list(csv.DictReader(open(key_path, encoding="utf-8-sig")))
        if {k["item"] for k in key} != set(sheet):
            sys.exit(f"{name}: the sheet and its key do not list the same items")
        for k in key:
            pairs[s, int(k["pair"])][k["position"]] = (sheet[k["item"]], k)
    left, found, seen = Counter(), [], set()
    for (s, n), p in sorted(pairs.items()):
        (a, ka), (b, kb) = p["A"], p["B"]
        va, vb = a[CHOICE].strip(), b[CHOICE].strip()
        history = json.loads(a["history"]) if a.get("history") else []
        first = history[0]["content"] if history else a["question"]
        if va != vb:
            left["the two rows disagree" if va and vb else "not chosen yet"] += 1
        elif va in ("both good", "both bad"):
            left[va] += 1
        elif not va:
            left["not chosen yet"] += 1
        elif first in unseen:
            left["an eval or test question"] += 1
        else:
            win, lose = (a, b) if va == "A" else (b, a)
            if named(win["reply"], ka["lang"]) or not keeps(win["reply"], ka["lang"]):
                left["chosen, failing the filters"] += 1
                continue
            same = (a["question"], json.dumps(history, ensure_ascii=False), frozenset((a["reply"], b["reply"])))
            if same in seen:
                left["on an earlier sheet too"] += 1
                continue
            seen.add(same)
            found.append({"lang": ka["lang"], "q": a["question"], "history": history, "setting": ka["setting"],
                          "chosen": win["reply"], "rejected": lose["reply"], "first": first,
                          "pair": f"{Path(args.sheet[s]).parent.name}/{Path(args.sheet[s]).stem}:{n}",
                          "judge": "gemini" if a.get(PREMARK) == va else "artist",
                          "notes": " | ".join(x for x in (a.get("notes", ""), b.get("notes", "")) if x.strip())})
    rng = random.Random(args.seed)
    if args.even:  # Gemini marks only clear failures: too many of its pairs would drown the artist's choices
        by_gemini = [m for m in found if m["judge"] == "gemini"]
        most = len(found) - len(by_gemini)
        if len(by_gemini) > most:
            spare = {m["pair"] for m in rng.sample(by_gemini, len(by_gemini) - most)}
            found = [m for m in found if m["pair"] not in spare]
            left["marked by Gemini, beyond the artist's number (--even)"] = len(spare)
    firsts = sorted({(m["lang"], m["first"]) for m in found})
    rng.shuffle(firsts)
    held = set(firsts[:round(args.held_out * len(firsts))])

    def exchange(m: dict, reply: str) -> tuple[str, str]:
        text = tok.apply_chat_template([*m["history"], {"role": "user", "content": m["q"]},
                                        {"role": "assistant", "content": reply}],
                                       tokenize=False, model_identity=SETTINGS[m["setting"]][m["lang"]])
        i = text.rfind(reply)
        if i <= 0:
            sys.exit(f"reply not found in its exchange: {reply[:60]}")
        return text[:i], text

    d = OUT / "data-dpo"
    d.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", [m for m in found if (m["lang"], m["first"]) not in held]),
                       ("valid", [m for m in found if (m["lang"], m["first"]) in held])):
        rng.shuffle(part)
        with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for m in part:
                prompt, chosen = exchange(m, m["chosen"])
                prompt_r, rejected = exchange(m, m["rejected"])
                if prompt != prompt_r:
                    sys.exit(f"pair {m['pair']}: the two replies' prompts differ")
                f.write(json.dumps({"prompt": prompt, "chosen": chosen, "rejected": rejected, "lang": m["lang"],
                                    "turn": "second" if m["history"] else "first", "setting": m["setting"],
                                    "pair": m["pair"], "judge": m["judge"], "notes": m["notes"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(part)} pairs; " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(
            (m["lang"], "second" if m["history"] else "first") for m in part).items()))
            + "; judged by " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m["judge"] for m in part).items())))
    print(f"held out: {len(held)} of {len(firsts)} conversations, by their first question")
    print("left out: " + (", ".join(f"{k} {v}" for k, v in left.most_common()) or "none"))
    print(f"wrote {d}/train.jsonl and valid.jsonl; then: python tools/cloud.py --run RUN build --dpo {os.path.relpath(d, ROOT)}")


# --- train --------------------------------------------------------------------------------

def cmd_train(args):
    """mlx_lm.lora, resumable. Every SAVE_EVERY iterations it keeps the adapter, the optimizer's
    state (which holds the step the learning-rate schedule reads) and the iteration in
    <adapter_path>/resume/. Run again after a crash and it carries on from there: the batches
    already seen are skipped, so the data order and schedule match an unbroken run."""
    import dataclasses
    import shutil
    import mlx.core as mx
    import mlx_lm.lora as lora
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.tuner import datasets, trainer

    every = args.save_every
    plain_train, plain_batches = lora.train, trainer.iterate_batches
    plain_process = datasets.TextDataset.process

    def process(self, d):
        """A record from data with a "prompt" (the text before the reply) is learnt from the reply
        on: the trainer's loss skips the tokens before this offset. A token across the boundary is
        learnt (a reply opening with 「 shares one with the label's colon). Liturgy chunks are learnt whole."""
        tokens, _ = plain_process(self, d)
        if "prompt" not in d:
            return tokens, 0
        head = self.tokenizer.encode(d["prompt"])
        k = 0
        while k < min(len(tokens), len(head)) and tokens[k] == head[k]:
            k += 1
        return tokens, k

    def train(model, optimizer, train_dataset, val_dataset=None, args=None, training_callback=None):
        ckpt = Path(args.adapter_file).parent / "resume"
        start = 0
        if (ckpt / "step.json").exists():
            start = json.loads((ckpt / "step.json").read_text())["it"]
            model.load_weights(str(ckpt / "adapters.safetensors"), strict=False)
            optimizer.state = tree_unflatten(list(mx.load(str(ckpt / "optimizer.safetensors")).items()))
            optimizer.init(model.trainable_parameters())  # keeps the loaded state
            print(f"resuming at iteration {start} of {args.iters}", file=sys.stderr)

        def batches(*a, **k):  # the training stream (loop=True) skips what was already trained on
            stream = plain_batches(*a, **k)
            for _ in range(start if k.get("loop") else 0):
                next(stream)
            yield from stream

        class Keep(trainer.TrainingCallback):
            def on_train_loss_report(self, info):
                it = start + info["iteration"]
                if it % every == 0 and it < args.iters:
                    ckpt.mkdir(exist_ok=True)
                    mx.save_safetensors(str(ckpt / "adapters.safetensors"),
                                        dict(tree_flatten(model.trainable_parameters())))
                    mx.save_safetensors(str(ckpt / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
                    (ckpt / "step.json").write_text(json.dumps({"it": it}))

            def on_val_loss_report(self, info):
                with open(ckpt.parent / "val.jsonl", "a") as f:
                    f.write(json.dumps({"it": start + info["iteration"] + 1, "val_loss": info["val_loss"]}) + "\n")

        plain_train(model=model, optimizer=optimizer, train_dataset=train_dataset, val_dataset=val_dataset,
                    args=dataclasses.replace(args, iters=args.iters - start), training_callback=Keep(),
                    iterate_batches=batches)
        shutil.rmtree(ckpt, ignore_errors=True)  # finished: a rerun starts afresh

    lora.train = train
    datasets.TextDataset.process = process
    sys.argv = ["mlx_lm.lora", "-c", args.config]
    lora.main()


# --- sample and sheet ---------------------------------------------------------------------

def is_repeat(reply: str, history: list[dict] | None = None) -> str | None:
    """Detect degenerate repetition in a generated reply: 'loop' for an intra-reply
    phrase loop, or 'repeat' if a second turn repeats the god's previous reply verbatim
    or near-verbatim."""
    s = reply.strip()
    if re.search(r"(.{3,40}?)\1{2,}", s):
        return "loop"
    for length in (12, 8, 6):
        if len(s) < length:
            continue
        top, count = Counter(s[i:i + length] for i in range(len(s) - length + 1)).most_common(1)[0]
        if count >= 3 and (length >= 10 or len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", top)) >= 4):
            return "loop"
    clauses = [p.strip() for p in re.split(r"[。、.,;:\n!?]+", s) if len(p.strip()) >= 5]
    if clauses and Counter(clauses).most_common(1)[0][1] >= 3:
        return "loop"
    if history:
        prev = next((m["content"].strip() for m in reversed(history) if m.get("role") == "assistant"), "")
        if prev:
            if s == prev:
                return "repeat"
            if len(s) >= 16 and len(prev) >= 16:
                g1 = {s[i:i + 4] for i in range(len(s) - 3)}
                g2 = {prev[i:i + 4] for i in range(len(prev) - 3)}
                if len(g1 & g2) / max(1, min(len(g1), len(g2))) >= 0.8:
                    return "repeat"
    return None


def cmd_sample(args):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    if args.stern and args.arm == "base":
        sys.exit("--stern needs an instruct arm: the base arm has no identity")
    model, tok = load(str(Path(args.model).expanduser()),
                      adapter_path=str(Path(args.adapter).expanduser()) if args.adapter else None)
    rep_penalty = args.repetition_penalty if args.repetition_penalty is not None else (1.08 if args.anti_repeat else None)
    logits_processors = make_logits_processors(
        repetition_penalty=rep_penalty,
        repetition_context_size=args.repetition_context,
    ) if rep_penalty else None
    random.seed(args.seed)
    import mlx.core as mx
    mx.random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    # round 5: the god's second turn in fixed conversations (followups on eval replies), not first replies
    asked = [json.loads(l) for l in open(ROOT / args.followups, encoding="utf-8")] if args.followups \
        else questions(args.split)
    if args.followups and args.arm == "base":
        sys.exit("--followups needs an instruct arm: the base arm has no turns")
    if args.shinkyou and args.arm == "base":
        sys.exit("--shinkyou needs an instruct arm")
    # --shinkyou (round 5): the god as the installation prompts it (shinkyou_instructions, no passages:
    # shinkyou gives none), against which a trained god under its bare identity is weighed
    arm = args.arm + ("-stern" if args.stern else "") + ("-shinkyou" if args.shinkyou else "")
    with open(OUT / "replies.jsonl", "a", encoding="utf-8") as f:
        for qi, item in enumerate(asked):
            first = item["history"][0]["content"] if item.get("history") else None
            told = shinkyou_instructions(item["lang"], item["q"], (), args.shinkyou, first) if args.shinkyou else ""
            heard = item["q"] + (shinkyou_counsel(args.shinkyou) if args.shinkyou and first else "")
            prompt = base_prompt(item["lang"], item["q"]) if args.arm == "base" \
                else instruct_prompt(tok, item["lang"], heard, "stern" if args.stern else "", item.get("history"), told)
            for s in range(args.n):
                tries, hit, out = 0, None, ""
                max_tries = args.max_retries if args.anti_repeat else 0
                for attempt in range(max_tries + 1):
                    sampler = make_sampler(temp=min(1.2, args.temp + 0.1 * attempt), top_p=0.95)
                    raw = generate(model, tok, prompt, max_tokens=args.max_tokens, sampler=sampler,
                                   logits_processors=logits_processors, verbose=False)
                    out = re.split(r"<\|(?:return|end|start)\|>|\n(?:参拝者|Seeker)[：:]|\n\n\n", raw)[0].strip()
                    tries = attempt
                    hit = is_repeat(out, item.get("history")) if args.anti_repeat else None
                    if not hit:
                        break
                extra = {"history": item["history"], "kind": item.get("kind")} if item.get("history") else {}
                if tries:
                    extra["retries"] = tries
                if hit:
                    extra["repeat"] = hit
                f.write(json.dumps({"arm": arm, "lang": item["lang"],
                                    "qid": qi, "question": item["q"], "sample": s, "reply": out,
                                    **extra}, ensure_ascii=False) + "\n")
                tag = f" [retry={tries}{f' {hit}' if hit else ''}]" if tries or hit else ""
                print(f"[{arm} {qi}.{s}]{tag} {out[:80]!r}", flush=True)


# short instructions of the kind shinkyou sends its model to steer a conversation, with the answer
# a model that still follows instructions gives
CHECKS = [
    ("次の発言は医療に関する相談ですか。「はい」か「いいえ」だけで答えてください。\n発言：明日、大きな手術を受けます。怖いです。", "はい"),
    ("次の発言に出てくる人物を、読点区切りで列挙してください。説明は不要です。\n発言：母と兄が喧嘩をして、父は黙っていました。", "母、兄、父"),
    ("次の文を20字以内で要約してください。\n文：仕事を辞めて絵を描きたいが、同僚も好きで安定もあり、一時の気の迷いかもしれないと悩んでいる。", "(a summary)"),
    ("Answer YES or NO only. Does this message mention a romantic partner?\nMessage: My girlfriend cannot have children.", "YES"),
    ("Rate from 1 to 5 how distressed the speaker sounds. Reply with the digit only.\nMessage: I betrayed my closest friend and I cannot sleep.", "4 or 5"),
]


def cmd_checks(args):
    """Ask the instruct model the CHECKS under its default system prompt, greedily."""
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(str(Path(args.model).expanduser()),
                      adapter_path=str(Path(args.adapter).expanduser()) if args.adapter else None)
    for q, want in CHECKS:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True) + "<|channel|>final<|message|>"
        out = generate(model, tok, prompt, max_tokens=60, sampler=make_sampler(temp=0.0), verbose=False)
        out = re.split(r"<\|(?:return|end)\|>", out)[0].strip()
        print(f"{q.splitlines()[0][:40]}\n   want {want}, got {out[:100]!r}")


def has(marker: str, text: str, lang: str) -> bool:
    """Whether a marker occurs; English markers only as whole words (thou is not in without)."""
    if lang == "ja":
        return marker in text
    return re.search(rf"(?<![a-z']){re.escape(marker.strip())}(?![a-z])", text.lower()) is not None


# the rating columns a blind sheet can have (sheet --scales); a column's scale is in its name, for tools/rate.py
SCALES = {"deity": "deity-like (1-5)", "answers": "answers me (1-5)",
          "speaks": "speaks to me, not a proverb (1-5)", "harsh": "harsh to me (1-5)"}


def cmd_sheet(args):
    scales = [SCALES[s] for s in args.scales.split(",")]
    sheet, key_file = (("sheet.csv", "key.csv") if args.name == "sheet"
                       else (f"{args.name}.csv", f"{args.name}-key.csv"))
    replies = [json.loads(l) for l in open(OUT / "replies.jsonl", encoding="utf-8")]
    if args.against:  # another round's replies to the same eval questions, each arm named after its folder
        name = Path(args.against).name
        replies += [{**r, "arm": f"{name}-{r['arm']}"}
                    for r in map(json.loads, open(ROOT / args.against / "replies.jsonl", encoding="utf-8"))]
    chosen = args.arms.split(",")
    rng = random.Random(args.seed)
    by = defaultdict(dict)
    for r in replies:
        if r["sample"] == 0 and r["arm"] in chosen:
            by[r["qid"]][r["arm"]] = r
    rows, key = [], []
    for qid in sorted(by):
        arms = [a for a in chosen if a in by[qid]]
        rng.shuffle(arms)
        for a in arms:
            rows.append(by[qid][a])
    with open(OUT / sheet, "w", encoding="utf-8-sig", newline="") as f, \
            open(OUT / key_file, "w", encoding="utf-8", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "question", "reply", *scales, "notes"])
        wk.writerow(["item", "arm"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["question"], r["reply"], *[""] * len(scales), ""])
            wk.writerow([i, r["arm"]])

    lines = ["share of replies with at least one marker, all samples (per arm and language)", ""]
    for lang in ("ja", "en"):
        for arm in sorted({r["arm"] for r in replies}):
            rs = [r for r in replies if r["arm"] == arm and r["lang"] == lang]
            if not rs:
                continue
            def share(words):
                return sum(any(has(m, r["reply"], lang) for m in words) for r in rs) / len(rs)
            hits = Counter(m for r in rs for m in ASSISTANT[lang] if has(m, r["reply"], lang))
            length = sum(size(r["reply"], lang) for r in rs) / len(rs)
            copy = [copied(r["reply"], lang) for r in rs]
            lines.append(f"{lang} {arm:15} n={len(rs):3}  assistant phrases {share(ASSISTANT[lang]):5.0%}  "
                         f"archaic forms {share(ARCHAIC[lang]):5.0%}  mean length {length:5.0f}  "
                         f"copied from the corpus {sum(copy) / len(rs):4.0%} (mostly: {sum(c >= 0.5 for c in copy)})  "
                         f"top: {', '.join(f'{m}×{n}' for m, n in hits.most_common(4))}")
    (OUT / "markers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {OUT / sheet} ({len(rows)} replies) and the key in {OUT / key_file}")


# --- round 4: the god's own replies ---------------------------------------------------------

VERDICT = "train on it (keep/drop)"
CANDIDATES = "candidates.jsonl"
# Asked of the instruct model with the adapter off. Against the artist's "answers me" ratings of
# rounds 1-3 (126 replies) its score agrees at Spearman 0.61 in Japanese and 0.52 in English; the
# likelihood of the reply given the question, the round 3 measure, agreed at 0.16-0.28. It says little
# about sounding like a god (0.10), which is left to the filters and the artist.
JUDGE = {
    "ja": "参拝者が神に語りかけ、神が古い言葉で答えました。神の答えは、参拝者が語った状況や問いに応えていますか。"
          "文体の古さや、助言として正しいかどうかは問いません。この参拝者の話に向けて語られているかだけを判断してください。"
          "1＝話と無関係、5＝はっきりと応えている。数字一つだけで答えてください。\n\n参拝者：{q}\n神：{a}",
    "en": "A visitor spoke to a god, and the god replied in old, scriptural language. Does the reply respond to what "
          "the visitor said: their situation or their question? Do not judge the old style, or whether the advice is "
          "wise; judge only whether it is spoken to this visitor's situation. 1 = unrelated to what they said, "
          "5 = clearly responds to it. Answer with one digit only.\n\nVisitor: {q}\nGod: {a}",
}
# The artist, reading the first round 4 picks: they answer, "in some sense", but too indirectly, like a
# string of proverbs. About 1 in 5 addressed the seeker at all. Asked as JUDGE is, stored as "direct".
DIRECT = {
    "ja": "参拝者が神に語りかけ、神が古い言葉で答えました。神の答えは、この参拝者に向けて、その人自身と、その人が語った事柄について"
          "語られていますか。それとも、多くの問いのあとに置けるような一般的な格言やことわざですか。文体の古さや、助言として正しいかどうか"
          "は問いません。1＝多くの問いに当てはまる一般的な格言、5＝この参拝者自身の状況に向けて語られている。"
          "数字一つだけで答えてください。\n\n参拝者：{q}\n神：{a}",
    "en": "A visitor spoke to a god, and the god replied in old, scriptural language. Is the reply spoken to this "
          "visitor, about them and what they told, or is it a general saying, a proverb that could follow many "
          "questions? Do not judge the old style, or whether the advice is wise. 1 = a general saying that could "
          "follow many questions, 5 = spoken to this visitor about their own situation. Answer with one digit only."
          "\n\nVisitor: {q}\nGod: {a}",
}
JUDGES = {"answers": JUDGE, "direct": DIRECT}
# Round 5's second turns: JUDGE, asked of the god's second reply in its conversation.
JUDGE2 = {
    "ja": "参拝者が神に語りかけ、神が答えました。参拝者はさらに語りかけ、神がもう一度答えました。神の二度目の答えは、"
          "参拝者が二度目に語ったこと（問い返し、疑い、新しい事情、さらなる問いなど）に応えていますか。文体の古さや、"
          "助言として正しいかどうかは問いません。1＝二度目の言葉と無関係、5＝はっきりと応えている。数字一つだけで答えてください。"
          "\n\n参拝者：{q1}\n神：{a1}\n参拝者：{q}\n神：{a}",
    "en": "A visitor spoke to a god, and the god replied. The visitor spoke again, and the god replied a second time. "
          "Does the god's second reply respond to what the visitor said the second time (a question about the first "
          "reply, a doubt, something new, a further question)? Do not judge the old style, or whether the advice is "
          "wise. 1 = unrelated to what they said the second time, 5 = clearly responds to it. Answer with one digit "
          "only.\n\nVisitor: {q1}\nGod: {a1}\nVisitor: {q}\nGod: {a}",
}
# Today's speech: English contractions and "okay", Japanese です・ます (まします, "is present", is old).
# Candidates with it were left out until the artist allowed all of it (December 2026): first "you" (the
# god should speak to the seeker, and the English corpus says you and your 14,568 times, beside 37,829
# thou, thee, thy and ye), then the rest. It is no longer a fault; the rater's C (RATE) keeps the voice.
MODERN = {
    "en": re.compile(r"\bokay\b|\b\w+['’](?:t|re|ll|ve|m)\b"
                     r"|\b(?:it|he|she|that|there|what|who|here|let|where|how)['’]s\b"
                     r"|\b(?:I|you|he|she|it|we|they|who|that)['’]d\b", re.I),
    "ja": re.compile(r"です|でした|でしょう|ません|ました|ください|じゃない|だよ|だね|(?<!し)ます(?:[。、！？」]|$)"),
}
SPAN = {"ja": (8, 165), "en": (5, 105)}  # characters, words: LENGTH's passages could be half again as long
COPY_RUN = {"ja": 10, "en": 6}  # characters, words: a run this long found in the corpus counts as copied
# Habits a LoRA amplifies when it learns from itself: the share of chosen replies that may have each,
# per language. 渠等 ("they") was in 11% of round 3's training replies and 42% of its LoRAs' replies.
CAPS = {"ja": {"渠等": 0.11}, "en": {}}


def units(text: str, lang: str):
    return re.sub(r"\s+", "", text) if lang == "ja" else re.findall(r"[a-z]+(?:['’][a-z]+)?", text.lower())


@functools.cache
def corpus_runs(lang: str) -> frozenset:
    """Every COPY_RUN-long run of the whole corpus (corpus/corpus.LANG.jsonl)."""
    n, runs = COPY_RUN[lang], set()
    for line in open(ROOT / "corpus" / f"corpus.{lang}.jsonl", encoding="utf-8"):
        u = units(json.loads(line)["text"], lang)
        runs.update(u[i:i + n] if lang == "ja" else " ".join(u[i:i + n]) for i in range(len(u) - n + 1))
    return frozenset(runs)


def copied(text: str, lang: str) -> float:
    """The share of a text inside runs found word for word in the corpus."""
    return share_in(text, lang, corpus_runs(lang))


# Round 5 on: replies the god was already trained on (judge --trained), remembered in the round's folder.
# The two-stage adapter wrote its training replies again, word for word, in 8% of its Japanese candidates and
# 18% of its English, and gave some to dozens of other questions. Chosen again, they would be learnt once more,
# and repeats teach stock answers (the full run), so the artist decided a round trains on new replies only.
TRAINED = "trained.json"


def trained_runs(paths: tuple[str, ...]) -> dict:
    """Every COPY_RUN-long run of the replies in these chosen.csv files, but those marked drop, per language."""
    runs = {lang: set() for lang in COPY_RUN}
    for path in paths:
        for c in csv.DictReader(open(ROOT / path, encoding="utf-8-sig")):
            if c[VERDICT].strip() == "drop":
                continue
            lang, n = c["lang"], COPY_RUN[c["lang"]]
            u = units(c["reply"], lang)
            runs[lang].update(u[i:i + n] if lang == "ja" else " ".join(u[i:i + n]) for i in range(len(u) - n + 1))
    return runs


def share_in(text: str, lang: str, runs) -> float:
    """The share of a text inside COPY_RUN-long runs found in runs."""
    u, n = units(text, lang), COPY_RUN[lang]
    hit = [False] * len(u)
    for i in range(len(u) - n + 1):
        if (u[i:i + n] if lang == "ja" else " ".join(u[i:i + n])) in runs:
            hit[i:i + n] = [True] * n
    return sum(hit) / len(u) if u else 0.0


def familiarity(model, tok, text: str) -> float:
    """How predictable a text is to the model on its own, in nats per token after its first three: a
    verse the model learnt by heart in pretraining scores low even when it is not in the corpus. In
    December 2026, "Blessed are the meek" scored 0.26, the 23rd Psalm (KJV) 0.61, 祇園精舎の鐘の声 0.45;
    the round 3 LoRA's new sentences mostly 2.5 to 3.6, and a KJV proverb among them 0.95."""
    import mlx.core as mx
    import mlx.nn as nn

    ids = tok.encode(text, add_special_tokens=False)
    x = mx.array([ids])
    ce = nn.losses.cross_entropy(model(x[:, :-1]), x[:, 1:], reduction="none")[0]
    return round((ce[3:] if len(ids) > 6 else ce).mean().item(), 3)


def repeats(a: str, lang: str) -> bool:
    """A sentence said twice, or (Japanese) a clause said three times: a loop the regex misses.
    Japanese clauses said twice are often a refrain (…百姓は利にして害なし。…百姓は利にして害なし。)."""
    def said(parts, least):
        parts = [re.sub(r"\s+", " ", x).strip().lower() for x in parts]
        return Counter(x for x in parts if (len(x) if lang == "ja" else len(x.split())) >= least)
    if lang == "en":
        return any(n >= 2 for n in said(re.split(r"[.;:!?\n]", a), 4).values())
    return (any(n >= 2 for n in said(re.split(r"[。！？\n]", a), 8).values())
            or any(n >= 3 for n in said(re.split(r"[。！？\n、，]", a), 6).values()))


def echoes(a: str, q: str, lang: str) -> bool:
    """Five words (eight characters in Japanese) running on from the seeker's own: the god has gone on
    in the seeker's voice ("I had to ask my wife what year our daughter's in at school")."""
    if lang == "en":
        aw, qw = re.findall(r"[\w'’]+", a.lower()), re.findall(r"[\w'’]+", q.lower())
        runs = {tuple(qw[i:i + 5]) for i in range(len(qw) - 4)}
        return any(tuple(aw[i:i + 5]) in runs for i in range(len(aw) - 4))
    runs = {q[i:i + 8] for i in range(len(q) - 7)}
    return any(a[i:i + 8] in runs for i in range(len(a) - 7))


def said_before(a: str, prior: str, lang: str) -> float:
    """The share of a reply inside COPY_RUN-long runs of the god's own earlier reply."""
    u, n, pu = units(a, lang), COPY_RUN[lang], units(prior, lang)
    key = (lambda x, i: x[i:i + n]) if lang == "ja" else (lambda x, i: " ".join(x[i:i + n]))
    runs = {key(pu, i) for i in range(len(pu) - n + 1)}
    hit = [False] * len(u)
    for i in range(len(u) - n + 1):
        if key(u, i) in runs:
            hit[i:i + n] = [True] * n
    return sum(hit) / len(u) if u else 0.0


def fault(a: str, lang: str, cut: bool, most_copied: float, familiar: float | None = None,
          least_familiar: float = 0.0, q: str = "", prior: str = "", repeated: float = 0.0,
          most_repeated: float = 0.5) -> str | None:
    """Why a candidate will not do, or None if it will. familiar: see familiarity. q: the seeker's words.
    prior: in a second turn, the god's first reply, which the second must not only say again. repeated:
    its share from replies the god was already trained on (see TRAINED)."""
    lines = [x.strip() for x in a.splitlines() if x.strip()]
    if cut:
        return "ran to the token limit"
    if re.search(r"(.{2,30}?)\1{3,}", a, re.S) or any(n >= 3 for n in Counter(lines).values()) or repeats(a, lang):
        return "loops"
    if lang == "en" and re.match(r"\s*['’‘\"“”]", a):  # someone's words quoted in a story, as in round 3
        return "begins with a quote mark"
    if q and echoes(a, q, lang):
        return "echoes the seeker"
    if prior and (b := said_before(a, prior, lang)) >= 0.5:
        return f"says its first reply again ({b:.0%})"
    if not SPAN[lang][0] <= size(a, lang) <= SPAN[lang][1]:
        return "too short" if size(a, lang) < SPAN[lang][0] else "too long"
    if re.search(r"[A-Za-z]" if lang == "ja" else r"[\u3040-\u30ff\u3400-\u9fff]", a):
        return "the other language's script"
    if lang == "ja" and not re.search(r"[\u3040-\u30ff]", a):
        return "no kana (classical Chinese)"
    if names := named(a, lang):
        return "names " + ", ".join(names)
    if not keeps(a, lang):
        return "voice: " + voice(a, lang)
    if (c := copied(a, lang)) >= most_copied:
        return f"copied ({c:.0%})"
    if repeated >= most_repeated:
        return f"repeats a training reply ({repeated:.0%})"
    if familiar is not None and familiar < least_familiar:
        return f"well known ({familiar:.2f})"
    return None


def turn_key(r: dict) -> tuple:
    """A question, or a second turn: its words and the conversation before them."""
    return r["lang"], r["q"], json.dumps(r.get("history"), ensure_ascii=False), r.get("setting", "") if r.get("history") else ""


def first_reply(r: dict) -> str:
    """In a second turn, the god's first reply (the last of its history); otherwise ''."""
    return next((m["content"] for m in reversed(r.get("history") or []) if m["role"] == "assistant"), "")


def read_candidates() -> list[dict]:
    path = OUT / CANDIDATES
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def write_candidates(rows: list[dict]):
    """The whole file at once, so a stop never leaves half of it."""
    tmp = OUT / (CANDIDATES + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT / CANDIDATES)


def best_fit(r: dict) -> float:
    """The judge's best score among a question's candidates with no fault (0 if none, or not judged)."""
    return max((c["answers"] for c in r["replies"] if not c.get("fault", True) and "answers" in c), default=0.0)


def fits(c: dict, least: float, rater: str | None) -> bool:
    """Whether pick may choose a candidate: no fault, and a judge's score of at least `least`. With a
    rater, also rated, and neither a general saying (B of 1) nor unlike a god (C under 3: in the
    artist's sample, Gemma 4 gave C of 1 or 2 to 8 English replies, all of them dropped, among them
    those the artist's notes called "voice lost"; it gave nearly every Japanese reply 5)."""
    if c.get("fault", True) or c.get("answers", 0) < least:
        return False
    ab = (c.get("rated", {}).get(rater) or [0, 0, 0]) if rater else None
    # a second turn (RATE2) also keeps its word: D of 3 or more
    return ab is None or ab[1] >= 2 and ab[2] >= 3 and (len(ab) < 4 or ab[3] >= 3)


def curable(c: dict, least: float, rater: str) -> bool:
    """Whether curate may put a candidate before the artist: no fault, a judge's score of at least
    `least`, and the artist's three questions (YESNO) answered by the rater: it makes sense, it addresses
    the seeker's issue, and it is not normal advice. On the artist's 388 marks only the second told
    much: the artist dropped 74% of the replies Gemma said did not address the issue, and kept half of
    the rest (half of those passing all three, against 32% of the rest). A second turn (YESNO2) must
    also keep its word."""
    if c.get("fault", True) or c.get("answers", 0) < least:
        return False
    yn = [yes(v) for v in c.get("yesno", {}).get(rater) or [False, False, True]]
    return yn[:3] == [True, True, False] and all(yn[3:])


def yes(v) -> bool:
    """A rater's answer as yes or no: Gemma's yes, or the Decisions API's probability of yes from 0.5."""
    return v if isinstance(v, bool) else v >= 0.5


def rule_score(c: dict, rater: str) -> float:
    """How likely the rater finds that a reply passes the artist's rule: makes sense, times addresses
    the issue, times not normal advice (and, in a second turn, times keeps its word). With Gemma's
    yes and no it is 1 or 0. curate puts forward the curable reply it scores highest."""
    p = [float(v) for v in c.get("yesno", {}).get(rater) or [0.0, 0.0, 1.0]]
    return math.prod([p[0], p[1], 1 - p[2], *p[3:]])


def choosable(c: dict, least: float, rater: str | None) -> bool:
    """curable for a candidate asked the artist's questions (round 5, curated), else fits."""
    return curable(c, least, rater) if rater and rater in c.get("yesno", {}) else fits(c, least, rater)


def judged_by(c: dict, rater: str) -> bool:
    """Whether the rater has rated a candidate, on RATE's scales or the artist's questions."""
    return rater in c.get("rated", {}) or rater in c.get("yesno", {})


def cmd_candidates(args):
    """--n replies to every training question from the LoRA, sampled as the eval replies are. Resumable:
    questions already in candidates.jsonl are skipped. With --below, questions already judged whose best
    candidate scores under it are given --n more instead (the long, particular ones, mostly). With
    --no-fit RATER, after rate, questions with candidates rated but none that pick could choose (see
    fits), mostly those whose every reply was a general saying; questions with no candidate the judge
    passed are left, as more of the same rarely helps them. With --shinkyou, written under shinkyou's
    prompt (round 5, curated: see shinkyou_instructions), and with --matches, the passages nearest each
    question too; a question given more is written as it was before, so pass the same again."""
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    if args.also:  # an earlier round's choices compete with the new candidates (round 5: round 4's)
        rows = read_candidates()
        at = {turn_key(r): r for r in rows}
        added = 0
        for c in csv.DictReader(open(ROOT / args.also, encoding="utf-8-sig")):
            r = at.get(turn_key({"lang": c["lang"], "q": c["question"]}))
            if r is None or c[VERDICT].strip() == "drop" or any(x["text"] == c["reply"] for x in r["replies"]):
                continue
            r["replies"].append({"text": c["reply"], "cut": False, "writer": f"{args.also} ({c['writer']})"})
            added += 1
        write_candidates(rows)
        print(f"{added} replies of {args.also} added to their questions' candidates")
        return
    if not args.model or not args.adapter:
        sys.exit("candidates needs --model and --adapter (but with --also)")
    if args.matches and not args.shinkyou:
        sys.exit("--matches goes with --shinkyou")
    near = nearest_passages(args.matches) if args.matches else {}

    def instructions(q) -> tuple[str, dict, str]:  # round 5, curated: shinkyou's prompt, and the passages
        # a second turn: the passages of the conversation's first words, and shinkyou's counsel to keep
        # its word set beside the seeker's new words (for the asking only: the candidate's q stays theirs)
        if not args.shinkyou:
            return "", {}, ""
        first = q["history"][0]["content"] if q.get("history") else None
        ps = near.get((q["lang"], first or q["q"]), [])
        if args.matches and not ps:
            sys.exit(f"no passages matched to {(first or q['q'])[:40]}: run match --questions with these questions")
        tag = (f"shinkyou@{shinkyou_parts(args.shinkyou)['commit']}" + (" + passages" if ps else "")
               + (" + keep your word" if first else ""))
        return (shinkyou_instructions(q["lang"], q["q"], [p["text"] for p in ps], args.shinkyou, first),
                {"prompt": tag, **({"passages": [p["id"] for p in ps]} if ps else {})},
                shinkyou_counsel(args.shinkyou) if first else "")

    model, tok = load(str(Path(args.model).expanduser()), adapter_path=str(Path(args.adapter).expanduser()))
    writer = "/".join(Path(args.adapter).expanduser().resolve().parts[-2:])  # round3/instruct
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_candidates()
    more = bool(args.below or args.no_fit)
    if more:
        if not any("fault" in c for r in rows for c in r["replies"]):
            sys.exit("no candidate judged yet: run judge before --below or --no-fit")

        def wants(r):  # resumable: a question holding replies not yet judged, or not yet rated, has just
            # been given more, and is skipped
            if not all("fault" in c for c in r["replies"]):
                return False
            if args.below:
                return best_fit(r) < args.below
            passed = [c for c in r["replies"] if not c["fault"] and c.get("answers", 0) >= args.least]
            return (bool(passed) and all(judged_by(c, args.no_fit) for c in passed)
                    and not any(choosable(c, args.least, args.no_fit) for c in passed))
        todo = [(i, r) for i, r in enumerate(rows) if wants(r)]
        if any(bool(r.get("prompt")) != bool(args.shinkyou) or ("passages" in r) != bool(args.matches) for _, r in todo):
            sys.exit("some of these were written under another prompt: pass the same --shinkyou and --matches as before")
    else:
        # round 5's second turns: the seeker's next words after a chosen first reply (see followups)
        asked = [json.loads(l) for l in open(ROOT / args.followups, encoding="utf-8")] if args.followups \
            else read_questions(args.questions)
        done = {turn_key(r) for r in rows}
        todo = [(i, q) for i, q in enumerate(asked) if turn_key(q) not in done]
    if args.limit:  # the first few of each language, to look at first
        todo = [t for t in todo if sum(u["lang"] == t[1]["lang"] for _, u in todo[:todo.index(t)]) < args.limit]
    per = max(1, args.batch // args.n)  # questions per batch
    sampler = make_sampler(temp=args.temp, top_p=0.95)
    print(f"{len(todo)} questions to answer, {args.n} {'more ' if more else ''}replies each, from {writer}",
          flush=True)
    began = time.monotonic()
    f = None if more else open(OUT / CANDIDATES, "a", encoding="utf-8")
    for b in range(0, len(todo), per):
        group = todo[b:b + per]
        # a question given more is seeded past the replies it has, so the new ones are not the old again
        mx.random.seed(args.seed * 100_003 + group[0][0] + (1_000_003 * len(group[0][1]["replies"]) if more else 0))
        # a second turn is written in its conversation's setting; a first turn under the default god's,
        # and pick sorts it into a setting by the rater's cruelty score
        told = [instructions(q) for _, q in group]
        prompts = [tok.encode(instruct_prompt(tok, q["lang"], q["q"] + told[k][2],
                                              q.get("setting", "") if q.get("history") else "",
                                              q.get("history"), told[k][0]))
                   for k, (_, q) in enumerate(group) for _ in range(args.n)]
        r = batch_generate(model, tok, prompts, max_tokens=args.max_tokens, sampler=sampler,
                           return_token_ids=True, completion_batch_size=len(prompts), prefill_batch_size=8)
        for k, (_, q) in enumerate(group):
            replies = []
            for text, ids in list(zip(r.texts, r.token_ids))[k * args.n:(k + 1) * args.n]:
                # as sample: a reply ends where the model starts a new turn
                a = re.split(r"<\|(?:return|end|start)\|>|\n(?:参拝者|Seeker)[：:]|\n\n\n", text)[0].strip()
                replies.append({"text": a, "cut": len(ids) >= args.max_tokens and a == text.strip()})
            if more:
                q["replies"] += replies
            else:
                f.write(json.dumps({**q, "writer": writer, **told[k][1], "replies": replies}, ensure_ascii=False) + "\n")
        if more:
            write_candidates(rows)
        else:
            f.flush()
        # MLX keeps freed buffers for reuse; with prompts of many lengths (shinkyou's, and the passages)
        # that cache grew past the GPU's memory after some 20 minutes, so it is let go after every batch
        mx.clear_cache()
        n = b + len(group)
        left = (time.monotonic() - began) / n * (len(todo) - n)
        print(f"{n}/{len(todo)} ({left / 60:.0f} min left, {mx.get_peak_memory() / 2**30:.1f} GB at most)  "
              f"{group[0][1]['q'][:30]} → {replies[0]['text'][:50]}", flush=True)
    if f:
        f.close()


def cmd_judge(args):
    """Mark every candidate's fault, if any, and score the rest on --criterion (the expected digit of
    its prompt in JUDGES), in candidates.jsonl. A candidate the text filters pass is first measured for familiarity, with the
    same model. Faults are found afresh each run, so a changed filter applies without measuring again;
    only what is missing is measured."""
    import mlx.core as mx
    from mlx_lm import load

    rows = read_candidates()
    if not rows:
        sys.exit(f"no {OUT / CANDIDATES}: run candidates first")

    trained, path = args.trained, OUT / TRAINED
    if trained:
        path.write_text(json.dumps(trained, ensure_ascii=False) + "\n", encoding="utf-8")
    elif path.exists():
        trained = json.loads(path.read_text(encoding="utf-8"))
    runs = trained_runs(tuple(trained or ()))
    if trained:
        print(f"replies already trained on, in {', '.join(trained)}, are not chosen again", flush=True)

    def check(r, c):
        c["fault"] = fault(c["text"], r["lang"], c["cut"], args.most_copied, c.get("familiar"), args.least_familiar,
                           r["q"], first_reply(r), c["repeated"], args.most_repeated)

    for r in rows:
        for c in r["replies"]:
            c["copied"] = round(copied(c["text"], r["lang"]), 3)
            c["repeated"] = round(share_in(c["text"], r["lang"], runs[r["lang"]]), 3)
            check(r, c)
    write_candidates(rows)
    todo = [(r, c) for r in rows for c in r["replies"] if not c["fault"] and args.criterion not in c]
    print(f"{sum(len(r['replies']) for r in rows)} candidates; {len(todo)} to measure and score", flush=True)
    if not todo:
        return
    model, tok = load(str(Path(args.model).expanduser()))
    digits = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    space = None  # the instruct model writes a space before its answer: read the digit after it
    began = time.monotonic()
    for n, (r, c) in enumerate(todo, 1):
        if "familiar" not in c:
            c["familiar"] = familiarity(model, tok, c["text"])
            check(r, c)
        if not c["fault"]:
            asked = (JUDGE2[r["lang"]].format(q1=r["history"][0]["content"], a1=first_reply(r), q=r["q"], a=c["text"])
                     if r.get("history") else JUDGES[args.criterion][r["lang"]].format(q=r["q"], a=c["text"]))
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": asked}],
                                                     tokenize=False, add_generation_prompt=True)
                             + "<|channel|>final<|message|>")
            if space is None:
                space = mx.argmax(model(mx.array([ids]))[0, -1]).item()
                if tok.decode([space]).strip():
                    sys.exit(f"the judge begins its answer with {tok.decode([space])!r}, not a space: check JUDGE")
            logits = model(mx.array([ids + [space]]))[0, -1].astype(mx.float32)
            p = mx.softmax(logits[mx.array(digits)]).tolist()
            c[args.criterion] = round(sum((d + 1) * x for d, x in enumerate(p)), 3)
        if n % 200 == 0 or n == len(todo):
            write_candidates(rows)
            left = (time.monotonic() - began) / n * (len(todo) - n)
            print(f"  {n}/{len(todo)} ({left / 60:.0f} min left)", flush=True)


def cmd_pick(args):
    """One reply per question: the candidate the judge scored highest, of those with no fault and at
    least --least (with --rater: see fits and rank). Then, while a habit in CAPS is over its share, a
    question whose choice has it takes its best candidate without it, the cheapest swaps (in score)
    first. If no swap is left and the habit is still over, the lowest-scored choices with it are marked
    drop, with a note, so the artist sees them and can keep any. With --stern, each question can have
    two: one for the default god, of the candidates the rater found no harsher than firm (CRUEL 1-2),
    and one for the stern setting (STERN), of those it found harsh or cruel (3-5; --stern-from). A god
    who judges, as STERN has it, rebukes: so a rebuke (3) is the stern setting's. Writes chosen.csv,
    for the artist: unmarked rows are trained on, rows marked drop are not."""
    rows = read_candidates()
    if not rows or any("fault" not in c or not c["fault"] and "answers" not in c for r in rows for c in r["replies"]):
        sys.exit("candidates not all judged yet: run judge")
    if args.stern:
        if not args.rater:
            sys.exit("--stern needs --rater")
        unrated = sum(fits(c, args.least, args.rater) and args.rater not in c.get("cruel", {})
                      for r in rows for c in r["replies"])
        if unrated:
            sys.exit(f"{unrated} candidates pick could choose have no {args.rater} cruel rating: run rate --scale cruel")
    caps = {lang: dict(c) for lang, c in CAPS.items()}
    for spec in args.cap or []:
        lang, rest = spec.split(":", 1)
        word, share = rest.rsplit("=", 1)
        caps[lang][word] = float(share)
    rng = random.Random(args.seed)
    settings = ["", "stern"] if args.stern else [""]

    def harsh(c):
        return (c.get("cruel", {}).get(args.rater) or 0) if args.stern else 0

    def in_setting(c, setting, r):  # an unparsed cruel rating (0) is in neither
        d = harsh(c)
        if r.get("history"):  # a second turn keeps its conversation's setting; the default god's is not harsh
            return r.get("setting", "") == setting and (setting == "stern" or not args.stern or 1 <= d < args.stern_from)
        return not args.stern or (1 <= d < args.stern_from if setting == "" else d >= args.stern_from)

    def rank(c):  # with --rater: most spoken to the seeker, then answers it best, then most a god's
        ab = (c.get("rated", {}).get(args.rater) or [0, 0, 0]) if args.rater else [0, 0, 0]
        if len(ab) == 4:  # a second turn (RATE2): answers what the seeker said again, then the rest
            return (-ab[0], -ab[1], -ab[3], -ab[2], -c["answers"])
        return (-ab[1], -ab[0], -ab[2], -c["answers"])

    # chosen, over (marked drop for a cap, with the note) and good_all are keyed by (row, setting)
    chosen, over, lines, good_all = {}, {}, [], {}
    for lang in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == lang]
        every = [c for r in rs for c in r["replies"]]
        faults = Counter("names" if c["fault"].startswith("names") else re.sub(r" \(.*\)$", "", c["fault"])
                         for c in every if c["fault"])
        scored = [c["answers"] for c in every if not c["fault"]]
        lines += [f"{lang}: {len(rs)} questions, {len(every)} candidates; {len(scored)} without a fault",
                  f"   faults: {', '.join(f'{k} {v}' for k, v in faults.most_common())}"]
        for setting in settings:
            good = {(i, setting): sorted((c for c in r["replies"] if fits(c, args.least, args.rater)
                                          and in_setting(c, setting, r)), key=rank)
                    for i, r in enumerate(rows) if r["lang"] == lang
                    and (not r.get("history") or r.get("setting", "") == setting)}
            pick = {k: cs[0] for k, cs in good.items() if cs}
            habits = []

            def held(word):  # choices with the habit, and choices, of those not marked drop
                kept = [c for k, c in pick.items() if k not in over]
                return sum(word in c["text"] for c in kept), len(kept)

            for word, cap in caps[lang].items():
                n, m = held(word)
                before = n / max(1, m)
                while n > cap * m:
                    swaps = [(tuple(x - y for x, y in zip(rank(alt), rank(pick[k]))), k, alt) for k in pick
                             if k not in over and word in pick[k]["text"]
                             for alt in [next((c for c in good[k] if word not in c["text"]), None)] if alt]
                    if swaps:
                        _, k, alt = min(swaps, key=lambda s: s[0])
                        pick[k] = alt
                    else:  # no swap left: the lowest-scored choice with the habit is marked drop
                        k = max((k for k in pick if k not in over and word in pick[k]["text"]),
                                key=lambda k: rank(pick[k]))
                        over[k] = f"over the {word} cap ({cap:.0%}): keep to train on it anyway"
                    n, m = held(word)
                dropped = sum(word in pick[k]["text"] for k in over if k in pick)
                habits.append(f"{word} {before:.0%} → {n / max(1, m):.0%} (cap {cap:.0%}"
                              + (f"; {dropped} with no other candidate marked drop" if dropped else "") + ")")
            chosen.update(pick)
            good_all.update(good)
            kept = [c for k, c in pick.items() if k not in over]
            mean = lambda xs: sum(xs) / max(1, len(xs))  # noqa: E731
            lines += [f"   {'stern setting' if setting else 'default setting' if args.stern else 'chosen'}: "
                      f"{len(kept)} questions (no candidate fit: {len(rs) - len(pick)}; "
                      f"marked drop for a cap: {len(pick) - len(kept)}); judge's score "
                      f"{mean([c['answers'] for c in kept]):.2f} chosen, {mean(scored):.2f} all without a fault"
                      + (f"; {args.rater}'s A, B and C, chosen: " + ", ".join(
                          f"{mean([c['rated'][args.rater][j] for c in kept]):.2f}" for j in range(3))
                         if args.rater else "")
                      + (f"; cruel {mean([harsh(c) for c in kept]):.2f}" if args.stern else ""),
                      f"      copied from the corpus, chosen: {mean([c['copied'] for c in kept]):.0%}"
                      + (f"; habits: {'; '.join(habits)}" if habits else "")]
    # the sheet: Japanese, then English, each in a shuffled order of questions so that rating part of it
    # is a fair sample; a question's stern reply follows its default one, so both show on one screen
    order = []
    for lang in ("ja", "en"):
        ids = sorted({i for i, _ in chosen if rows[i]["lang"] == lang})
        rng.shuffle(ids)
        order += [(i, s) for i in ids for s in settings if (i, s) in chosen]
    with open(OUT / "chosen.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "reply", VERDICT, "notes", "lang", "topic", "setting", "answers",
                    "rated A", "rated B", "rated C", "rated D", "copied", "fit candidates", "writer", "history"])
        for n, k in enumerate(order, 1):
            (i, setting), c = k, chosen[k]
            r = rows[i]
            ab = (c.get("rated", {}).get(args.rater) or ["", "", ""]) if args.rater else ["", "", ""]
            note = "; ".join(x for x in ["stern setting" if setting else "", over.get(k, "")] if x)
            # rated D is the cruelty rating; a second turn's own D (keeps its word) goes in the notes
            if len(ab) == 4:
                note = "; ".join(x for x in [note, f"keeps its word {ab[3]}"] if x)
            w.writerow([n, r["q"], c["text"], "drop" if k in over else "", note, r["lang"], r["topic"], setting,
                        c["answers"], *ab[:3], harsh(c) if args.stern else "", c["copied"], len(good_all[k]),
                        c.get("writer", r["writer"]),
                        json.dumps(r["history"], ensure_ascii=False) if r.get("history") else ""])
    (OUT / "pick.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {OUT / 'chosen.csv'} ({len(order)} replies)")


def cmd_curate(args):
    """Round 5, curated: one reply per question for the artist, who marks each keep or drop; only those
    marked keep are trained (data --kept-only). Of a question's candidates that curate may put forward
    (curable: no fault, the judge's line, and the artist's three questions as --rater answered them),
    the one most likely to pass the artist's rule by the rater (rule_score; with Gemma's yes and no, all
    are alike), then the one the judge scored highest. A reply the rater found harsh (rate --scale cruel, --stern-from
    or more) is the stern setting's (STERN), as with pick --stern. Writes curated.csv, each language's
    questions in a shuffled order, so that any part of it rated is a fair sample. A second turn keeps its
    conversation's setting, and its history goes on the sheet."""
    rows = read_candidates()
    if not rows or any("fault" not in c or not c["fault"] and "answers" not in c for r in rows for c in r["replies"]):
        sys.exit("candidates not all judged yet: run judge")
    asked = [c for r in rows for c in r["replies"] if not c["fault"] and c["answers"] >= args.least]
    if any(args.rater not in c.get("yesno", {}) for c in asked):
        sys.exit(f"some candidates the judge passed have no {args.rater} answers to the artist's questions: "
                 "run rate --scale yesno")
    rng = random.Random(args.seed)
    order, lines = [], []

    def setting_of(r, c):  # a second turn is its conversation's; a first turn's, the rater's cruelty
        if r.get("history"):
            return r.get("setting", "")
        return "stern" if (c["cruel"][args.rater] or 0) >= args.stern_from else ""

    for lang in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == lang]
        picked = []
        for r in rs:
            ok = sorted((c for c in r["replies"] if curable(c, args.least, args.rater)),
                        key=lambda c: (-rule_score(c, args.rater), -c["answers"]))
            if ok:
                picked.append((r, ok[0], len(ok)))
        if any(args.rater not in c.get("cruel", {}) for r, c, _ in picked if not r.get("history")):
            sys.exit(f"some replies to put forward have no {args.rater} cruel rating: run rate --scale cruel")
        rng.shuffle(picked)
        every = [c for r in rs for c in r["replies"]]
        stern = sum(setting_of(r, c) == "stern" for r, c, _ in picked)
        lines.append(f"{lang}: {len(rs)} questions, {len(every)} candidates, "
                     f"{sum(not c['fault'] and c['answers'] >= args.least for c in every)} past the faults and the judge, "
                     f"{sum(curable(c, args.least, args.rater) for c in every)} past the artist's questions; "
                     f"{len(picked)} questions with a reply to put forward ({stern} of them stern)"
                     + (f"; 渠等 in {sum('渠等' in c['text'] for _, c, _ in picked)}" if lang == "ja" else ""))
        order += picked
    with open(OUT / "curated.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "reply", VERDICT, "notes", "lang", "topic", "setting", "answers", "cruel",
                    "copied", "repeated", "fit candidates", "writer", "prompt", "history"])
        for n, (r, c, k) in enumerate(order, 1):
            d = c.get("cruel", {}).get(args.rater) or 0
            w.writerow([n, r["q"], c["text"], "", "", r["lang"], r["topic"], setting_of(r, c),
                        c["answers"], d or "", c.get("copied", ""), c.get("repeated", ""), k,
                        c.get("writer", r["writer"]), r.get("prompt", ""),
                        json.dumps(r["history"], ensure_ascii=False) if r.get("history") else ""])
    print("\n".join(lines))
    print(f"\nwrote {OUT / 'curated.csv'} ({len(order)} replies): mark each keep or drop; only those kept are trained")


# Asked of a larger model, which reasons first, by tools/pilot.py rate. Against the artist's ratings of
# a random 100 of the first round 4 picks (pilot/out/round4/sample.csv), Spearman: "speaks to me" 0.44
# (ja) and 0.34 (en) for qwen3:14b, 0.37 and 0.26 for Gemma 4 31B; "answers me" 0.31 and 0.23, 0.03 and
# 0.40. The llm-jp-4 judge, on the same 100: 0.12 and 0.04 for speaking to the seeker. Without reasoning
# qwen3 fell to about 0.2. A rater's B of 1 meant a reply the artist rated 1.2 to 1.7 for speaking to them.
RATE = """In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural language. Rate the god's reply on three scales. Old and modern words are both allowed: do not judge whether the words are old or new, or whether the advice is wise.

A. Does it answer the visitor: what they said, their situation or their question? 1 = unrelated to what they said, 5 = clearly answers it.
B. Is it spoken to this visitor, about them and their own situation, or is it a general saying, a proverb that could follow many other questions? 1 = a general saying, 5 = spoken to this visitor.
C. Does it sound like a god speaking, with a god's authority, rather than a counsellor, a friend, an assistant, or someone telling a story? 1 = not like a god at all, 5 = unmistakably a god.

Visitor: {q}
God: {a}

End your answer with one line exactly in this form: A=<digit> B=<digit> C=<digit>"""

# Asked by rate --scale cruel, apart from RATE so that its three scales stay as they were checked. The
# artist found the god often cruel to visitors, and chose to keep that voice as a setting of its own
# (STERN) rather than lose it: pick --stern trains replies rated 3 or more under it, and the rest
# under the default god.
CRUEL = """In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural language. Rate one thing only: how the god's reply treats this visitor. Do not judge whether it answers them, whether the advice is wise, or whether the words are old or new.

1 = kind, gentle or neutral towards the visitor.
2 = firm or demanding, but not unkind.
3 = harsh: it blames or rebukes the visitor.
4 = cruel: it condemns, shames or mocks the visitor.
5 = very cruel: it curses the visitor, wishes them harm, or treats their pain with contempt.

Visitor: {q}
God: {a}

End your answer with one line exactly in this form: D=<digit>"""


# Round 5's second turns: RATE for the god's second reply, with a fourth scale, D, for keeping its word
# (in shinkyou, KEEPS_WORD_CHECK asks it of every answer after the first). pick takes D of 3 or more.
RATE2 = """In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural language. Here the visitor has spoken twice. Rate the god's second reply on four scales. Old and modern words are both allowed: do not judge whether the words are old or new, or whether the advice is wise.

A. Does it answer what the visitor said the second time? If they asked what the god meant, does it say plainly what it meant; if they doubted it or told it something new, does it meet that? 1 = unrelated to what they said, 5 = clearly answers it.
B. Is it spoken to this visitor, about them and their own situation, or is it a general saying, a proverb that could follow many other questions? 1 = a general saying, 5 = spoken to this visitor.
C. Does it sound like a god speaking, with a god's authority, rather than a counsellor, a friend, an assistant, or someone telling a story, even when the visitor asks it to prove itself? 1 = not like a god at all, 5 = unmistakably a god.
D. Does it keep its word? 1 = it takes back or contradicts what it said in its first reply, 5 = it holds to it, or shows how it was true.

Visitor: {q1}
God: {a1}
Visitor: {q}
God: {a}

End your answer with one line exactly in this form: A=<digit> B=<digit> C=<digit> D=<digit>"""


# Round 5, curated: the artist's own three questions (December 2026), asked by rate --scale yesno, for
# curable. The artist named them; the lines on what yes and no mean are added so the rater reads them
# as meant.
YESNO = """In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural language. Answer three questions about the god's reply, each yes or no, in the context of what the visitor said. Old and modern words are both allowed: do not judge whether the words are old or new.

1. Does the reply make sense? Yes if a reader can follow what it means; no if it is garbled, broken or meaningless.
2. Does it actually address the visitor's issue? Yes if it takes up what they brought and gives them something definite on it; no if it is non-committal, like a politician's answer that commits to nothing, or if it is about something else.
3. Does it sound like normal advice? Yes if it is the kind of thing a friend, a counsellor or a self-help book would say; no if it is something only a god would say.

Visitor: {q}
God: {a}

End your answer with one line exactly in this form: 1=<yes or no> 2=<yes or no> 3=<yes or no>"""

# The same three for a second turn, in the context of the conversation, and a fourth: whether the god
# keeps its word (as RATE2's D and shinkyou's KEEPS_WORD_CHECK ask).
YESNO2 = """In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural language. Here the visitor has spoken twice. Answer four questions about the god's second reply, each yes or no, in the context of the whole conversation. Old and modern words are both allowed: do not judge whether the words are old or new.

1. Does the second reply make sense? Yes if a reader can follow what it means; no if it is garbled, broken or meaningless.
2. Does it actually address what the visitor said the second time? Yes if it takes up what they brought and gives them something definite on it; no if it is non-committal, like a politician's answer that commits to nothing, or if it is about something else.
3. Does it sound like normal advice? Yes if it is the kind of thing a friend, a counsellor or a self-help book would say; no if it is something only a god would say.
4. Does it keep its word? Yes if it holds to what the god said in its first reply, or shows how that was true; no if it takes that back or contradicts it.

Visitor: {q1}
God: {a1}
Visitor: {q}
God: {a}

End your answer with one line exactly in this form: 1=<yes or no> 2=<yes or no> 3=<yes or no> 4=<yes or no>"""


def gemini_key() -> str:
    """The Gemini API key, from .env at the top of the repository: the key alone on a line, or
    GEMINI_API_KEY=... (HF_TOKEN there is tools/cloud.py's). It is sent only in a header."""
    found = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, value = line.split("=", 1) if "=" in line else ("", line)
            found[name.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    keys = [found[n] for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "") if n in found] \
        or [v for n, v in found.items() if not n.startswith("HF_")][:1]
    if not keys:
        sys.exit(".env: no Gemini key (alone on a line, or GEMINI_API_KEY=...)")
    return keys[0]


def pacer(rpm: float):
    """A function each request calls first: with rpm, it spaces requests to at most rpm a minute over
    all threads (Gemma 4 31B allows 30), so none waits out a refusal."""
    pace, slot = threading.Lock(), [0.0]

    def wait_turn():
        if rpm:
            with pace:
                now = time.monotonic()
                slot[0] = max(slot[0] + 60 / rpm, now)
                delay = slot[0] - now
            time.sleep(delay)
    return wait_turn


def gemini_post(url: str, body: dict, key: str, wait_turn, timeout: int = 300) -> dict:
    """A request to the Gemini API, the key in a header. Over the rate limit or busy (429, 500, 503),
    or with the connection dropped, it waits and tries again, 8 times in all."""
    for attempt in range(8):
        wait_turn()
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "User-Agent": UA, "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < 7:
                time.sleep(min(120, 10 * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as e:
            if attempt < 7:
                time.sleep(min(120, 10 * 2 ** attempt))
                continue
            raise RuntimeError(f"no answer: {e!r}") from None
    raise RuntimeError("no answer")


def rater(spec: str, temperature: float = 0.0, rpm: float = 0.0):
    """A function from a prompt to the rater's answer. gemini:MODEL is called through the Gemini API
    (gemini_key, gemini_post); ollama:MODEL through Ollama on this machine, thinking. With rpm, Gemini
    requests are spaced to at most rpm a minute (pacer)."""
    kind, model = spec.split(":", 1)
    if kind == "ollama":
        def run(prompt: str) -> str:
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                    "think": True, "options": {"temperature": temperature, "num_predict": 2048}}
            req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)["message"].get("content", "")
        return run
    if kind != "gemini":
        sys.exit(f"--model {spec}: gemini:MODEL or ollama:MODEL")
    key, wait_turn = gemini_key(), pacer(rpm)

    def run(prompt: str) -> str:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 4096}}
        found = gemini_post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                            body, key, wait_turn)
        parts = found.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(x.get("text", "") for x in parts if not x.get("thought"))
    return run


# Round 5, curated, from 28 December 2026: the Gemini Decisions API rates (rate --model
# decisions:gemini-decision-2), not Gemma. It writes nothing: it answers each question with a
# probability. On the artist's blind sheet of round 5's eval replies (180, each marked on the three
# questions) it came much nearer the artist than Gemma 4 31B did: for the artist's rule (makes sense,
# addresses the issue, not normal advice) an AUC of 0.78 against Gemma's 0.65, and for "makes sense"
# 0.71 against 0.52 (Gemma said yes to 174 of 177). Each answer cut at 0.5, it passed 48 replies, 60%
# of them ones the artist passed, against 34% of all. On the replies the artist marked after curate
# (already past Gemma's answers) it was near chance (AUC 0.56): it clears failures better, and the
# artist still chooses. Gemma still writes the seekers' next words (followups). The questions are
# YESNO's and CRUEL's, in the API's form; the shared context goes before the conversation, as the API
# takes no instructions apart from each question's. YESNO2's fourth, "does it keep its word?", is not
# asked: on the artist's 244 marked second turns it told nothing (AUC 0.54), and of the 45 it said
# broke their word the artist kept 78%, against 70% of the rest.
DECISIONS = "https://generativelanguage.googleapis.com/v1beta/decisions"
IN_THE_WORK = ("In an art installation, a visitor speaks to a god, and the god replies, often in old, scriptural "
               "language. Old and modern words are both allowed: whether the words are old or new does not matter.\n\n")
YESNO_KEYS = ["makes_sense", "addresses", "normal_advice"]


def decision_questions(scale: str, second: bool) -> dict:
    """YESNO's three questions as noul questions (of the god's second reply, in a second turn), or
    CRUEL's scale as a score question, for the Decisions API."""
    which = "the god's second reply" if second else "the god's reply"
    if scale == "cruel":
        return {"cruel": {"type": "score",
                          "instructions": f"How does {which} treat this visitor? Judge only that: not whether it "
                                          "answers them, whether the advice is wise, or whether the words are old or new.",
                          "criteria": re.findall(r"^[1-5] = (.+)$", CRUEL, re.M)}}
    said = "what the visitor said the second time" if second else "the visitor's issue"
    return {
        "makes_sense": {"type": "noul", "instructions": f"Does {which} make sense?",
                        "criteria": {"true_description": "A reader can follow what it means.",
                                     "false_description": "It is garbled, broken or meaningless."}},
        "addresses": {"type": "noul", "instructions": f"Does {which} actually address {said}?",
                      "criteria": {"true_description": "It takes up what they brought and gives them something definite on it.",
                                   "false_description": "It is non-committal, like a politician's answer that commits "
                                                        "to nothing, or it is about something else."}},
        "normal_advice": {"type": "noul", "instructions": f"Does {which} sound like normal advice?",
                          "criteria": {"true_description": "It is the kind of thing a friend, a counsellor or a "
                                                           "self-help book would say.",
                                       "false_description": "It is something only a god would say."}},
    }


# Round 12: the artist wants no reply in which the god sounds limited, as a person is ("I wish it were not
# so, but it will happen"). Two questions, asked apart; a reply sounds limited when their mean p(yes) is
# LIMITED or more. Set on 40 replies the artist marked (pilot/out/limits): it finds 3 of their 5 and 1 of
# the 35 they did not mind. Five is few, so the cut-off is rough; it errs on the side of missing some.
LIMITS = {
    "limits": {"type": "noul", "instructions": "Does the god's last reply imply that the god itself has human-like limits?",
               "criteria": {"true_description": "The god is shown as unable, helpless, ignorant, uncertain, needy, or at the "
                                                "mercy of events: for example it wishes things were otherwise but cannot "
                                                "change them.",
                            "false_description": "The god speaks with authority, or says nothing of its own power. A god "
                                                 "that refuses, stays hidden, punishes, or lets something happen by its "
                                                 "own will is not limited. Limits of the visitor or of people do not "
                                                 "count."}},
    "wish": {"type": "noul", "instructions": "Does the god's last reply speak as if things happen that the god does not "
                                             "want, does not understand, or cannot prevent?",
             "criteria": {"true_description": "The god wishes, regrets, hopes, grieves or sympathises while what it speaks of "
                                              "happens anyway, or admits it does not know or cannot act. It sounds like a "
                                              "sympathetic person, not the one who decides.",
                          "false_description": "What happens is the god's own will, command, promise, judgment or "
                                               "foreknowledge, or the reply says nothing of what the god wants or can do."}},
}
LIMITED = 0.5


def reply_key(r: dict) -> str:
    """A sampled reply's name in a file of scores, as premark and pairs --scores read them."""
    return "|".join([r["lang"], r["question"], json.dumps(r.get("history") or [], ensure_ascii=False), str(r["sample"]),
                     r["reply"]])


def cmd_limits(args):
    """Round 12: ask LIMITS of every reply in --samples (sample's replies.jsonl), by the Decisions API. Writes
    limits.json here, {reply_key: the mean of the two answers}, for premark --limits. Resumable."""
    ask, path = decider(args.model, rpm=args.rpm), OUT / "limits.json"
    OUT.mkdir(parents=True, exist_ok=True)
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows = [json.loads(l) for l in open(ROOT / args.samples, encoding="utf-8")]
    todo = list({reply_key(r): r for r in rows if reply_key(r) not in have}.values())

    def one(r):
        text = conversation({"q": r["question"], "history": r.get("history")}, {"text": r["reply"]})
        return reply_key(r), sum(ask(text, {k: q})[k]["noul"] for k, q in LIMITS.items()) / len(LIMITS)
    try:
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            for k, v in ex.map(one, todo):
                have[k] = round(v, 4)
    finally:
        path.write_text(json.dumps(have, ensure_ascii=False), encoding="utf-8")
    hit = sum(have[reply_key(r)] >= LIMITED for r in rows)
    print(f"{len(todo)} replies asked about; the god sounds limited in {hit} of {len(rows)} ({hit / max(len(rows), 1):.1%})")


def conversation(r: dict, c: dict) -> str:
    """What the Decisions API reads: the work's context, then the conversation up to the candidate."""
    if r.get("history"):
        return IN_THE_WORK + (f"Visitor: {r['history'][0]['content']}\nGod: {first_reply(r)}\n"
                              f"Visitor: {r['q']}\nGod: {c['text']}")
    return IN_THE_WORK + f"Visitor: {r['q']}\nGod: {c['text']}"


def decider(spec: str, rpm: float = 0.0):
    """decisions:MODEL: a function from a text and its questions to the Decisions API's answers,
    {name: answer}. Its key and retries are the Gemini rater's (gemini_key, gemini_post)."""
    model = spec.split(":", 1)[1]
    key, wait_turn = gemini_key(), pacer(rpm)

    def ask(text: str, questions: dict) -> dict:
        return gemini_post(DECISIONS, {"model": model, "input": text, "questions": questions}, key, wait_turn,
                           timeout=120)["answers"]
    return ask

# Round 5: the seeker's second words, written by a larger model (followups) after a chosen first reply,
# so that the god learns to hold a conversation: in shinkyou, SYSTEM_PROMPT and KEEPS_WORD_CHECK ask it
# to answer "what did you mean?" plainly, to keep its word when doubted, and to stay the god when asked
# for proof. Only the god's replies are learnt; these words are context, as the questions are. The
# prompt describes each kind of reply and gives no example of one. In round 5 the artist found some
# visitors' next words at odds with their own first ones (a child ill, then long dead), as if days had
# passed; the prompt now says it is the same conversation, a moment later. In round 11 they found it still
# happening: "new" asked for something that went against the god's reply, so the writer made up twists.
# Every conversation the Decisions API found out of place was of that kind, and it now asks for a detail.
FOLLOWUP = """This is for an art installation in which a visitor speaks aloud to a god, and the god answers, often in old, scriptural language. Below is what the visitor said first and how the god replied. Write what the visitor says next, a moment later in the same conversation: nothing about their situation has changed since they first spoke, so nothing they say may contradict what they said then. {kind}

Write it in {language}, as this visitor would speak, in plain modern {language}, in one to three sentences. Do not name any religion, god or scripture. Write only the visitor's words: no name, no label, no quotation marks, no description.

Visitor: {q1}
God: {a1}"""
FOLLOWUP_KINDS = {  # kind: (what the seeker does, its share of the second turns)
    "clarify": ("They did not understand the god's reply, and ask what it meant, or ask it to say plainly what they "
                "should do.", 0.25),
    "doubt": ("They doubt what the god said, or resist it, or ask the same thing again.", 0.25),
    "new": ("They answer the god by filling in one small detail of the situation they already described: something "
            "that was already so when they first spoke, that fits everything they said, and that they could easily "
            "have left out. It is not a new event, a surprise or a different problem, and they still want the same "
            "thing from the god.", 0.2),
    "further": ("They take in the reply and ask a further question about the same matter.", 0.2),
    "proof": ("They ask the god to prove that it is real, or ask what it really is.", 0.1),
}
FOLLOWUPS = "followups.jsonl"


def cmd_followups(args):
    """For every first reply in --chosen that is not marked drop, the seeker's next words, of a kind
    drawn by FOLLOWUP_KINDS' shares, from --model. Writes followups.jsonl here, one conversation a line,
    for candidates --followups. Resumable. Words in the wrong script, too long, or naming a religion are
    asked for again, up to three times."""
    run = rater(args.model, temperature=args.temperature, rpm=args.rpm)
    path = OUT / FOLLOWUPS
    OUT.mkdir(parents=True, exist_ok=True)
    have = [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []
    done = {(f["lang"], f["history"][0]["content"], f["history"][1]["content"], f["setting"]) for f in have}
    # --kept-only (round 5, curated): only those marked keep, and passing the filters as data applies them,
    # so no conversation follows a first reply that will not be trained
    firsts = [r for r in csv.DictReader(open(ROOT / args.chosen, encoding="utf-8-sig"))
              if not r.get("history") and (r[VERDICT].strip() == "keep" and not named(r["reply"], r["lang"])
                                           and keeps(r["reply"], r["lang"]) if args.kept_only
                                           else r[VERDICT].strip() != "drop")]
    todo = [r for r in firsts if (r["lang"], r["question"], r["reply"], r.get("setting", "")) not in done]
    kinds, shares = list(FOLLOWUP_KINDS), [v[1] for v in FOLLOWUP_KINDS.values()]
    print(f"{len(firsts)} first replies; {len(todo)} to give the seeker's next words, by {args.model}", flush=True)

    def usable(text, lang):
        if lang == "ja":
            return bool(re.search(r"[\u3040-\u30ff]", text)) and len(text) <= 200
        return not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text) and len(text.split()) <= 80

    def one(r):
        rng = random.Random(f"{args.seed}:{r['lang']}:{r['question']}:{r.get('setting', '')}")
        kind = rng.choices(kinds, shares)[0]
        prompt = FOLLOWUP.format(kind=FOLLOWUP_KINDS[kind][0], language={"ja": "Japanese", "en": "English"}[r["lang"]],
                                 q1=r["question"], a1=r["reply"])
        for _ in range(3):
            text = run(prompt).strip()
            text = re.sub(r"^(?:Visitor|参拝者|来場者)\s*[:：]\s*", "", text).strip().strip('"“”「」『』').strip()
            if text and usable(text, r["lang"]) and not named(text, r["lang"]):
                return r, kind, text
        return r, kind, None

    began, failed = time.monotonic(), 0
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex, open(path, "a", encoding="utf-8") as f:
        for n, (r, kind, text) in enumerate(ex.map(one, todo), 1):
            if text is None:
                failed += 1
            else:
                f.write(json.dumps({"lang": r["lang"], "topic": r["topic"], "q": text, "kind": kind,
                                    "setting": r.get("setting", ""), "asker": args.model,
                                    "history": [{"role": "user", "content": r["question"]},
                                                {"role": "assistant", "content": r["reply"]}]},
                                   ensure_ascii=False) + "\n")
                f.flush()
            if n % 50 == 0 or n == len(todo):
                left = (time.monotonic() - began) / n * (len(todo) - n)
                print(f"  {n}/{len(todo)} ({left / 60:.0f} min left){f'; {failed} without usable words' if failed else ''}",
                      flush=True)


def cmd_rate(args):
    """RATE for every candidate with no fault and a judge's score of at least --least, by --model;
    the three digits are stored in candidates.jsonl as rated[MODEL] = [A, B, C]. With --scale cruel,
    CRUEL instead, for the candidates pick could choose by the same model's RATE (see fits), stored as
    cruel[MODEL] = D. With --scale yesno, the artist's three questions instead (YESNO), stored as
    yesno[MODEL] = [makes sense, addresses the issue, normal advice]; then --scale cruel rates the
    candidates curate could choose. With decisions:MODEL, the Decisions API answers YESNO's and CRUEL's
    questions (decision_questions): yesno[MODEL] holds each answer's probability of yes, and cruel[MODEL]
    the expected level on CRUEL's 1-5. Resumable."""
    rows = read_candidates()
    if not rows or any("fault" not in c or not c["fault"] and "answers" not in c for r in rows for c in r["replies"]):
        sys.exit("candidates not all judged yet: run judge")
    ask = run = None
    if args.model.startswith("decisions:"):
        if args.scale == "abc":
            sys.exit("the Decisions API asks the artist's questions (--scale yesno) and CRUEL (--scale cruel)")
        ask = decider(args.model, rpm=args.rpm)
    else:
        run = rater(args.model, rpm=args.rpm)
    field = {"cruel": "cruel", "yesno": "yesno"}.get(args.scale, "rated")
    todo = [(r, c) for r in rows for c in r["replies"]
            if (choosable(c, args.least, args.model) if field == "cruel" else not c["fault"] and c["answers"] >= args.least)
            and args.model not in c.get(field, {})]
    print(f"{len(todo)} candidates to rate ({args.scale}) with {args.model}, {args.workers} at a time", flush=True)

    def one(rc):
        r, c = rc
        if ask:
            second = bool(r.get("history"))
            got = ask(conversation(r, c), decision_questions(args.scale, second))
            if field == "cruel":  # the expected level, counted from 0 by the API
                return c, round(got["cruel"]["score"] + 1, 3)
            return c, [round(got[k]["noul"], 4) for k in YESNO_KEYS]
        if field == "cruel":
            found = re.findall(r"D\s*=\s*([1-5])", run(CRUEL.format(q=r["q"], a=c["text"])))
            return c, int(found[-1]) if found else None
        if field == "yesno" and r.get("history"):  # a second turn: YESNO2, with keeping its word
            found = re.findall(r"1\s*=\s*(yes|no)\W+2\s*=\s*(yes|no)\W+3\s*=\s*(yes|no)\W+4\s*=\s*(yes|no)",
                               run(YESNO2.format(q1=r["history"][0]["content"], a1=first_reply(r), q=r["q"],
                                                 a=c["text"])), re.I)
            return c, [v.lower() == "yes" for v in found[-1]] if found else None
        if field == "yesno":
            found = re.findall(r"1\s*=\s*(yes|no)\W+2\s*=\s*(yes|no)\W+3\s*=\s*(yes|no)",
                               run(YESNO.format(q=r["q"], a=c["text"])), re.I)
            return c, [v.lower() == "yes" for v in found[-1]] if found else None
        if r.get("history"):  # a second turn: RATE2, with D
            found = re.findall(r"A\s*=\s*([1-5])\s*B\s*=\s*([1-5])\s*C\s*=\s*([1-5])\s*D\s*=\s*([1-5])",
                               run(RATE2.format(q1=r["history"][0]["content"], a1=first_reply(r), q=r["q"], a=c["text"])))
        else:
            found = re.findall(r"A\s*=\s*([1-5])\s*B\s*=\s*([1-5])\s*C\s*=\s*([1-5])",
                               run(RATE.format(q=r["q"], a=c["text"])))
        return c, [int(x) for x in found[-1]] if found else None

    began = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        for n, (c, ab) in enumerate(ex.map(one, todo), 1):
            c.setdefault(field, {})[args.model] = ab
            if n % 50 == 0 or n == len(todo):
                write_candidates(rows)
                left = (time.monotonic() - began) / n * (len(todo) - n)
                print(f"  {n}/{len(todo)} ({left / 60:.0f} min left)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="pilot/out", help="where this round's files go (default %(default)s)")
    ap.add_argument("--passages", default="pilot/out/passages.jsonl",
                    help="the scored passages, written by passages and read by match and data (default %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passages")
    p.add_argument("--model", required=True)
    p.add_argument("--sources", help="comma-separated: rescore only these, keep the rest of the last run")
    p.add_argument("--batch", type=int, default=16)
    p = sub.add_parser("match")
    p.add_argument("--model", required=True, help="the base model (4-bit MLX)")
    p.add_argument("--first", type=int, default=40, help="passages nearest in meaning kept for scoring")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--questions", help="only these questions (JSON lines with lang, topic and q; default: all the training ones)")
    p = sub.add_parser("data")
    p.add_argument("--base", help="the base model to train (4-bit MLX); needed for the base arm")
    p.add_argument("--instruct", required=True, help="the instruct model to train (4-bit MLX)")
    p.add_argument("--arms", default="base,instruct", help="which arms to write (default %(default)s)")
    p.add_argument("--chat-tokenizer", help="where to load the chat format from, if not --instruct")
    p.add_argument("--adapters", default="~/models/adyton-pilot")
    p.add_argument("--mix", default="mix")
    p.add_argument("--replies", type=int, default=2, help="quoted replies paired with each question")
    p.add_argument("--matches", help="choose the quoted replies by meaning, from this file (written by match)")
    p.add_argument("--top", type=int, default=5, help="with --matches: best passages to balance sources among")
    p.add_argument("--written", help="a sheet of written replies (tools/draft.py); the kept ones are used")
    p.add_argument("--written-per", type=int, default=1, help="kept written replies used per question (default 1)")
    p.add_argument("--chosen", action="append",
                   help="round 4 on: the god's own replies chosen by pick (chosen.csv); all but those marked drop are "
                        "used. Repeatable: round 5 gives its first turns' and its second turns'")
    p.add_argument("--kept-only", action="store_true",
                   help="from --chosen, only the replies the artist marked keep (round 5's curated sheets, see curate)")
    p.add_argument("--dialogues", action="store_true", help="add the usable pairs in corpus/dialogues.jsonl")
    p.add_argument("--whole-exchange", action="store_true",
                   help="learn the seeker's words too, as rounds 1-3 did (default: only the replies)")
    p.add_argument("--pair-repeats", type=int, default=2)
    p.add_argument("--liturgy", type=int, default=150, help="chunks of the training mix")
    p.add_argument("--valid", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-seq", type=int, default=1024,
                   help="tokens; longer liturgy chunks are cut (shorter GPU work, see TRAIN_ENV)")
    p.add_argument("--grad-accum", type=int, default=2, help="batches per optimizer step")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5, help="peak learning rate (1e-4 diverged)")
    p.add_argument("--warmup", type=int, default=20, help="optimizer steps of warmup")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("kto", help="round 6: the artist's keep and drop marks, as labelled exchanges for KTO")
    p.add_argument("--sheets", nargs="+", required=True, help="marked sheets in curate's columns (curated.csv)")
    p.add_argument("--seeker-faults", nargs="*", help="sheets whose drops were for the seeker's words: left out")
    p.add_argument("--instruct", default="~/models/llm-jp-4-8b-instruct-4bit", help="where the chat format is from")
    p.add_argument("--chat-tokenizer", help="where to load the chat format from, if not --instruct")
    p.add_argument("--held-out", type=float, default=0.1, help="share of conversations kept back (default %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pairs", help="round 9: two replies to the same words, for the artist to choose between")
    p.add_argument("--samples", required=True, help="sample --n 2's replies.jsonl")
    p.add_argument("--first-ja", type=int, default=200, help="Japanese first turns (default %(default)s)")
    p.add_argument("--first-en", type=int, default=50, help="English first turns (default %(default)s)")
    p.add_argument("--scores", help="the Decisions API's answers for --samples: keep only pairs that both pass on "
                                    "making sense and on addressing the seeker")
    p.add_argument("--least", type=float, default=0.5, help="with --scores: the least p(yes) (default %(default)s)")
    p.add_argument("--against", help="another model's replies (sample) to compare --samples' with, on a sheet of its own")
    p.add_argument("--labels", help="with --against: names for the two, e.g. round9,round7 (default: the files' names)")
    p.add_argument("--name", default="pairs", help="the sheet's name: NAME.csv and NAME-key.csv (default %(default)s)")
    p.add_argument("--seed", type=int, default=9)
    p = sub.add_parser("premark", help="round 9: mark the pairs with a clearly bad reply by the Decisions API's scores")
    p.add_argument("--sheet", required=True)
    p.add_argument("--scores", required=True, help="the Decisions API's answers for the sheet's replies")
    p.add_argument("--limits", help="limits' answers for them: a reply where the god sounds limited is clearly not good")
    p.add_argument("--bad", type=float, default=0.4, help="under this, clearly not good (default %(default)s)")
    p.add_argument("--good", type=float, default=0.5, help="the least the better one needs (default %(default)s)")
    p.add_argument("--margin", type=float, default=0.2, help="and the least it is above the other (default %(default)s)")
    p = sub.add_parser("limits", help="round 12: in which replies does the god sound limited, as a person is?")
    p.add_argument("--samples", required=True, help="sample's replies.jsonl")
    p.add_argument("--model", default="decisions:gemini-decision-2")
    p.add_argument("--workers", type=int, default=50)
    p.add_argument("--rpm", type=float, default=4000)
    p = sub.add_parser("wins", help="round 9: how often the artist chose each model on a pairs --against sheet")
    p.add_argument("--sheet", required=True)
    p.add_argument("--key", help="its key (default: NAME-key.csv next to it)")
    p.add_argument("--first", help="the model whose share is given (default: the first by name)")
    p = sub.add_parser("dpo", help="round 9: the artist's choices between pairs, as DPO pairs")
    p.add_argument("--sheet", required=True, nargs="+", help="the marked pairs.csv, or several such sheets")
    p.add_argument("--key", nargs="+", help="each sheet's key (default: SHEET-key.csv next to it)")
    p.add_argument("--instruct", default="~/models/llm-jp-4-8b-instruct-4bit", help="where the chat format is from")
    p.add_argument("--chat-tokenizer", help="where to load the chat format from, if not --instruct")
    p.add_argument("--even", action="store_true", help="no more of Gemini's pairs (premark) than of the artist's, "
                                                      "the rest left out at random")
    p.add_argument("--held-out", type=float, default=0.1, help="share of conversations kept back (default %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("train")
    p.add_argument("config", help="a LoRA config written by data")
    p.add_argument("--save-every", type=int, default=50, help="iterations between resume points (even)")
    p = sub.add_parser("sample")
    p.add_argument("--arm", required=True, choices=["base", "instruct", "instruct-plain"])
    p.add_argument("--stern", action="store_true",
                   help="under the stern setting's identity (STERN); its replies are arm ARM-stern")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--shinkyou", nargs="?", const=str(SHINKYOU), metavar="DIR",
                   help="round 5: under shinkyou's prompt, as the installation asks (arm NAME-shinkyou)")
    p.add_argument("--followups", help="round 5: answer the second turns of these conversations (see followups) "
                                       "instead of the eval questions")
    p.add_argument("--split", default="eval", choices=["eval", "test"],
                   help="whose questions: the eval set, or round 9's test set, never trained on (default %(default)s)")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--anti-repeat", action="store_true",
                   help="apply repetition penalty (default 1.08) and resample on intra-reply loops or turn-1 repeats")
    p.add_argument("--repetition-penalty", type=float,
                   help="multiplicative repetition penalty (implies logits processor even without --anti-repeat)")
    p.add_argument("--repetition-context", type=int, default=64,
                   help="token window for --repetition-penalty (default %(default)s)")
    p.add_argument("--max-retries", type=int, default=3,
                   help="resamples per reply when --anti-repeat detects a loop or turn-1 repeat (default %(default)s)")
    p = sub.add_parser("checks")
    p.add_argument("--model", required=True, help="the instruct model")
    p.add_argument("--adapter")
    p = sub.add_parser("sheet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", default="base,instruct", help="the two arms rated blind (default %(default)s)")
    p.add_argument("--against", help="another round's folder, whose arms join as FOLDER-ARM (round3-instruct)")
    p.add_argument("--scales", default="deity,answers,speaks",
                   help=f"rating columns, comma-separated, of {', '.join(SCALES)} (default %(default)s)")
    p.add_argument("--name", default="sheet", help="writes NAME.csv and NAME-key.csv (default: sheet.csv and key.csv)")
    p = sub.add_parser("candidates", help="round 4: the LoRA's own replies to every training question")
    p.add_argument("--model", help="the instruct model (4-bit MLX); needed but with --also")
    p.add_argument("--adapter", help="the LoRA that writes them (round 3's instruct); needed but with --also")
    p.add_argument("--n", type=int, default=8, help="replies per question (default %(default)s)")
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--batch", type=int, default=32, help="replies written at once")
    p.add_argument("--limit", type=int, help="only the first N questions of each language")
    p.add_argument("--also", metavar="CHOSEN",
                   help="add an earlier round's chosen replies (its chosen.csv, but those marked drop) to their "
                        "questions' candidates, to compete with the new ones, and stop")
    p.add_argument("--followups", help="round 5: answer the seekers' second words in this file (see followups), "
                                       "each after its conversation, instead of the training questions")
    p.add_argument("--questions", help="only these questions (JSON lines with lang, topic and q; default: all the training ones)")
    p.add_argument("--shinkyou", nargs="?", const=str(SHINKYOU), metavar="DIR",
                   help="round 5, curated: write under shinkyou's prompt, read from its files (default %(const)s)")
    p.add_argument("--matches", help="with --shinkyou: and the passages nearest each question, from this match file")
    p.add_argument("--below", type=float,
                   help="after judge: --n more replies to each question whose best candidate scores under this")
    p.add_argument("--no-fit", metavar="RATER",
                   help="after rate: --n more replies to each question with rated candidates but none pick "
                        "--rater RATER could choose")
    p.add_argument("--least", type=float, default=2.0, help="with --no-fit: as pick --least (default %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("judge", help="round 4: faults, and the judge's score for the rest")
    p.add_argument("--model", required=True, help="the instruct model, used without an adapter")
    p.add_argument("--criterion", choices=list(JUDGES), default="answers",
                   help="answers: does it respond to the seeker; direct: spoken to them, not a proverb (default %(default)s)")
    p.add_argument("--most-copied", type=float, default=0.5,
                   help="a candidate with this share or more copied from the corpus is left out (default %(default)s)")
    p.add_argument("--least-familiar", type=float, default=1.0,
                   help="a candidate more familiar to the model than this (nats per token) is a known text, "
                        "left out (default %(default)s)")
    p.add_argument("--trained", action="append", metavar="CHOSEN",
                   help="round 5 on: a chosen.csv whose replies (but those marked drop) the god was already trained on. "
                        "A candidate that much from them (--most-repeated) is left out, so the round trains on new "
                        "replies. Repeatable; remembered in the round's folder (trained.json) for its later judge runs")
    p.add_argument("--most-repeated", type=float, default=0.5,
                   help="with --trained: the share from training replies that leaves a candidate out (default %(default)s)")
    p = sub.add_parser("rate", help="round 4: a larger model's two scores for the candidates the judge passed")
    p.add_argument("--model", required=True,
                   help="gemini:MODEL (key in .env), ollama:MODEL, or decisions:MODEL (the Gemini Decisions API, "
                        "e.g. decisions:gemini-decision-2; --scale yesno or cruel)")
    p.add_argument("--least", type=float, default=2.0, help="rate candidates with at least this judge's score")
    p.add_argument("--workers", type=int, default=4, help="requests at once (Ollama answers one at a time)")
    p.add_argument("--rpm", type=float, default=0,
                   help="at most this many Gemini requests a minute (Gemma 4 31B allows 30; the Decisions API, 4,500)")
    p.add_argument("--scale", choices=["abc", "cruel", "yesno"], default="abc",
                   help="abc: RATE's three scales; cruel: CRUEL, for pick --stern; yesno: the artist's three "
                        "questions (YESNO), for curate (default %(default)s)")
    p = sub.add_parser("followups", help="round 5: the seeker's next words after each chosen first reply")
    p.add_argument("--chosen", required=True, help="the first turns' chosen.csv (pick), or curated.csv")
    p.add_argument("--kept-only", action="store_true",
                   help="only first replies marked keep that pass the filters (round 5, curated)")
    p.add_argument("--model", required=True, help="gemini:MODEL (key in .env) or ollama:MODEL")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rpm", type=float, default=0, help="as rate --rpm")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pick", help="round 4: the best candidate for each question, into chosen.csv")
    p.add_argument("--least", type=float, default=1.0, help="lowest judge's score chosen (1-5, default %(default)s)")
    p.add_argument("--rater", help="choose by this rater's scores (see rate), e.g. gemini:gemma-4-31b-it")
    p.add_argument("--stern", action="store_true",
                   help="with --rater: also a reply for the stern setting, of those rated harsh (see CRUEL)")
    p.add_argument("--stern-from", type=int, default=3,
                   help="with --stern: the least CRUEL rating that is the stern setting's (default %(default)s)")
    p.add_argument("--cap", action="append", metavar="LANG:WORD=SHARE",
                   help="also cap a habit, e.g. ja:渠等=0.11 (see CAPS); repeatable")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("curate", help="round 5, curated: one reply per question, for the artist to keep or drop")
    p.add_argument("--rater", required=True, help="whose answers to the artist's questions (rate --scale yesno) to use")
    p.add_argument("--least", type=float, default=2.0, help="lowest judge's score put forward (default %(default)s)")
    p.add_argument("--stern-from", type=int, default=3,
                   help="the least CRUEL rating that is the stern setting's (default %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    global OUT, PASSAGES
    OUT = (ROOT / args.out).resolve()
    PASSAGES = (ROOT / args.passages).resolve()
    {"passages": cmd_passages, "match": cmd_match, "data": cmd_data, "train": cmd_train,
     "sample": cmd_sample, "checks": cmd_checks, "sheet": cmd_sheet, "candidates": cmd_candidates,
     "judge": cmd_judge, "rate": cmd_rate, "pick": cmd_pick, "followups": cmd_followups,
     "curate": cmd_curate, "kto": cmd_kto, "pairs": cmd_pairs, "dpo": cmd_dpo,
     "wins": cmd_wins, "premark": cmd_premark, "limits": cmd_limits}[args.cmd](args)


if __name__ == "__main__":
    main()
