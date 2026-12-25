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
(tools/voice.py).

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
    python tools/pilot.py train pilot/out/lora-base.yaml       # train each arm (see TRAIN_ENV);
    python tools/pilot.py train pilot/out/lora-instruct.yaml   # rerun after a crash to resume
    python tools/pilot.py sample --arm base --model B --adapter A   # replies to the eval questions
    python tools/pilot.py sheet                       # blind rating sheet, key and phrase counts
    python tools/rate.py                              # rate the sheet in the browser
    python tools/pilot.py checks --model I [--adapter A]   # does it still follow plain instructions?

The seekers' questions are in pilot/questions.tsv. Output goes to pilot/out/ (not in git), or to
--out; the passages are read from pilot/out/passages.jsonl (rounds 1 and 2), or from --passages.
Needs mlx-lm.
"""

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
from names import named  # noqa: E402
from voice import keeps  # noqa: E402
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
        qs = [q for q in questions("train") if q["lang"] == lang]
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


def instruct_prompt(tok, lang: str, q: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, model_identity=IDENTITY[lang]) \
        + "<|channel|>final<|message|>"


def cmd_data(args):
    from mlx_lm.utils import load_tokenizer

    rng = random.Random(args.seed)
    tok = load_tokenizer(Path(args.chat_tokenizer or args.instruct).expanduser())
    passages = pool([json.loads(l) for l in open(PASSAGES, encoding="utf-8")])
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

    arms = {
        "base": [f"{LABELS[p['lang']][0]}{p['q']}\n{LABELS[p['lang']][1]}{p['a']}" for p in pairs],
        "instruct": [tok.apply_chat_template(
            [{"role": "user", "content": p["q"]}, {"role": "assistant", "content": p["a"]}],
            tokenize=False, model_identity=IDENTITY[p["lang"]]) for p in pairs],
    }
    order = list(range(len(liturgy) + len(pairs) * args.pair_repeats))
    rng.shuffle(order)
    for arm, texts in arms.items():
        records = liturgy + texts * args.pair_repeats
        d = OUT / f"data-{arm}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train.jsonl", "w", encoding="utf-8") as f:
            for i in order:
                f.write(json.dumps({"text": records[i]}, ensure_ascii=False) + "\n")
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
    print(f"{len(pairs)} pairs: {dict(Counter((p['kind'], p['lang']) for p in pairs))}")
    print(f"   by source: {dict(Counter(p['source'] for p in pairs))}")
    print(f"{len(liturgy)} liturgy chunks, {len(valid)} validation chunks; "
          f"{iters} iterations of {args.batch_size} per arm, an optimizer step every {args.grad_accum}")
    print(f"train with: {TRAIN_ENV} python tools/pilot.py train {OUT}/lora-ARM.yaml")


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
    from mlx_lm.tuner import trainer

    every = args.save_every
    plain_train, plain_batches = lora.train, trainer.iterate_batches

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
    sys.argv = ["mlx_lm.lora", "-c", args.config]
    lora.main()


# --- sample and sheet ---------------------------------------------------------------------

def cmd_sample(args):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(str(Path(args.model).expanduser()),
                      adapter_path=str(Path(args.adapter).expanduser()) if args.adapter else None)
    sampler = make_sampler(temp=args.temp, top_p=0.95)
    random.seed(args.seed)
    import mlx.core as mx
    mx.random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "replies.jsonl", "a", encoding="utf-8") as f:
        for qi, item in enumerate(questions("eval")):
            prompt = base_prompt(item["lang"], item["q"]) if args.arm == "base" \
                else instruct_prompt(tok, item["lang"], item["q"])
            for s in range(args.n):
                out = generate(model, tok, prompt, max_tokens=args.max_tokens, sampler=sampler, verbose=False)
                out = re.split(r"<\|(?:return|end|start)\|>|\n(?:参拝者|Seeker)[：:]|\n\n\n", out)[0].strip()
                f.write(json.dumps({"arm": args.arm, "lang": item["lang"], "qid": qi, "question": item["q"],
                                    "sample": s, "reply": out}, ensure_ascii=False) + "\n")
                print(f"[{args.arm} {qi}.{s}] {out[:80]!r}", flush=True)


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


def cmd_sheet(args):
    replies = [json.loads(l) for l in open(OUT / "replies.jsonl", encoding="utf-8")]
    rng = random.Random(args.seed)
    by = defaultdict(dict)
    for r in replies:
        if r["sample"] == 0 and r["arm"] in ("base", "instruct"):
            by[r["qid"]][r["arm"]] = r
    rows, key = [], []
    for qid in sorted(by):
        arms = [a for a in ("base", "instruct") if a in by[qid]]
        rng.shuffle(arms)
        for a in arms:
            rows.append(by[qid][a])
    with open(OUT / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f, \
            open(OUT / "key.csv", "w", encoding="utf-8", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "question", "reply", "deity-like (1-5)", "answers me (1-5)", "notes"])
        wk.writerow(["item", "arm"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["question"], r["reply"], "", "", ""])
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
            lines.append(f"{lang} {arm:15} n={len(rs):3}  assistant phrases {share(ASSISTANT[lang]):5.0%}  "
                         f"archaic forms {share(ARCHAIC[lang]):5.0%}  mean length {length:5.0f}  "
                         f"top: {', '.join(f'{m}×{n}' for m, n in hits.most_common(4))}")
    (OUT / "markers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {OUT / 'sheet.csv'} ({len(rows)} replies) and the key in {OUT / 'key.csv'}")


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
    p = sub.add_parser("data")
    p.add_argument("--base", required=True, help="the base model to train (4-bit MLX)")
    p.add_argument("--instruct", required=True, help="the instruct model to train (4-bit MLX)")
    p.add_argument("--chat-tokenizer", help="where to load the chat format from, if not --instruct")
    p.add_argument("--adapters", default="~/models/adyton-pilot")
    p.add_argument("--mix", default="mix")
    p.add_argument("--replies", type=int, default=2, help="quoted replies paired with each question")
    p.add_argument("--matches", help="choose the quoted replies by meaning, from this file (written by match)")
    p.add_argument("--top", type=int, default=5, help="with --matches: best passages to balance sources among")
    p.add_argument("--written", help="a sheet of written replies (tools/draft.py); the kept ones are used")
    p.add_argument("--written-per", type=int, default=1, help="kept written replies used per question (default 1)")
    p.add_argument("--dialogues", action="store_true", help="add the usable pairs in corpus/dialogues.jsonl")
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
    p = sub.add_parser("train")
    p.add_argument("config", help="a LoRA config written by data")
    p.add_argument("--save-every", type=int, default=50, help="iterations between resume points (even)")
    p = sub.add_parser("sample")
    p.add_argument("--arm", required=True, choices=["base", "instruct", "instruct-plain"])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("checks")
    p.add_argument("--model", required=True, help="the instruct model")
    p.add_argument("--adapter")
    p = sub.add_parser("sheet")
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    global OUT, PASSAGES
    OUT = (ROOT / args.out).resolve()
    PASSAGES = (ROOT / args.passages).resolve()
    {"passages": cmd_passages, "match": cmd_match, "data": cmd_data, "train": cmd_train,
     "sample": cmd_sample, "checks": cmd_checks, "sheet": cmd_sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
