#!/usr/bin/env python3
"""Build the LoRA training set from the corpus: balanced by tradition, tagged, split.

The corpus as gathered is lopsided: Abrahamic texts are over half of the English, and three
long OCR translations are over half of the Japanese. This draws a training set from it in which

  - English and Japanese each get a set share of the tokens (--ja-share, default 0.5);
  - within a language, each tradition's share is proportional to its size ** alpha
    (--alpha, default 0.3). alpha 1 keeps the corpus proportions; alpha 0 gives every
    tradition the same share;
  - within a tradition, each source's share is proportional to its size ** source_alpha
    (--source-alpha, default 0.5), so one long text does not stand for the whole tradition;
  - no text is repeated more than --cap times (default 5), so that small traditions are learnt
    rather than memorised. What a capped tradition cannot take goes to the others;
  - no tradition has more than --ceiling (default 1.5) times an equal share of its language's
    training tokens: with 14 Japanese traditions, 10.7%. One voice is not to outweigh the rest
    however long its books are. What a tradition cannot take goes to the others, as with --cap.
    --max-share TRADITION=FRACTION sets one tradition's ceiling apart from the rule;
  - passages of the texts of movements founded in 1800 or later (`founded` in sources.toml) are
    left out where a model marked them (tools/scrutiny.py: corpus/scrutiny.jsonl). The older
    texts are taken whole. Until every chunk of such a text has been read, only --dry-run runs;
  - every training example begins with a tag line naming its tradition in the example's
    language, 【神道】 or 【Shinto】, except a fraction (--untagged, default 0.1) left bare, so the
    model also learns an unlabelled, blended voice. Tag a prompt the same way to steer it;
  - a few chunks of every tradition are held out, before anything is repeated, for validation;
  - a chunk longer than --max-tokens (default 1000) is cut into pieces of about equal size at
    paragraph breaks, so that no text is lost to a training window of 1024 tokens. Most corpus
    chunks are longer (median about 1,360 tokens), and the pilot's windows cut the rest off.
    Pieces are ids CHUNK.1, CHUNK.2, …; a held-out chunk is held out whole.

Output, for mlx-lm (`mlx_lm.lora --train --data mix ...`):

  mix/train.jsonl     {"text": ...}
  mix/valid.jsonl     {"text": ..., "language": ..., "tradition": ..., "source": ...}
  mix/manifest.json   the settings, and what each tradition and source received

    python tools/mix.py                      # the default mix
    python tools/mix.py --dry-run            # print the allocation, write nothing
    python tools/mix.py --alpha 0 --cap 20 --out mix-equal
    python tools/mix.py --ceiling 2 --dry-run              # a looser ceiling
    python tools/mix.py --tokenizer ~/models/llm-jp-4-8b-instruct-4bit/tokenizer.json \
        --chunk-scores mix-full/chunk-scores.jsonl --out mix-full   # the full run's mix

Token counts are estimated at 1.37 tokens per English word and 0.83 per Japanese character
(the average over the candidate base models). Pass --tokenizer with the chosen model's
tokenizer.json to count exactly; that needs the `tokenizers` package. Otherwise standard
library only.

OCR noise: --chunk-scores takes a JSONL of {"id": piece id, "bpc": bits per character} from
scoring every piece with the base model (tools/score_chunks.py, with the same --max-tokens), and
--drop-noisiest drops that fraction of each OCR source's pieces, worst first. Ranking is within
each source, because some texts (the kanbun norito, say) are hard for any model without being
noisy. Where even a source's highest-scoring pieces are clean, --keep-whole SOURCE exempts it; by
default the Omoro Sōshi. --ocr-weight scales OCR sources' shares.
"""

import argparse
import json
import math
import random
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
import scrutiny  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"

TOKENS_PER = {"en": 1.37, "ja": 0.83}  # per English word, per Japanese character

# The ceiling on any tradition, as a multiple of an equal share of its language (January 2027, the
# artist's choice). It replaced two caps set by hand: Tenrikyo's 11% (the Osashizu alone would have
# made it 15% of the Japanese, one religion's voice in colloquial Meiji Yamato dialect), which the rule
# gives as 10.7%, and Ōmoto's 3%, which was about what its book says, not its size, and is now the
# work of tools/scrutiny.py. In English it brings the four largest traditions down to 7.5% each.
CEILING = 1.5
MAX_SHARE = []  # TRADITION=FRACTION exceptions to the ceiling; none

# OCR sources whose highest-scoring pieces are hard rather than noisy, so --drop-noisiest leaves
# them whole: the Omoro Sōshi's (old Ryukyuan songs) were read and found clean (December 2026).
KEEP_WHOLE = ["ja-omoro-soshi"]

TRADITION_JA = {
    "Ainu religion": "アイヌの信仰",
    "Ancient Egyptian religion": "古代エジプトの宗教",
    "Ancient Greek religion": "古代ギリシアの宗教",
    "Buddhism": "仏教",
    "Christianity": "キリスト教",
    "Confucianism": "儒教",
    "Hinduism": "ヒンドゥー教",
    "Islam": "イスラーム",
    "Jainism": "ジャイナ教",
    "Judaism": "ユダヤ教",
    "Konkokyo": "金光教",
    "Omoto": "大本",
    "Ryukyuan religion": "琉球の信仰",
    "Shinto": "神道",
    "Sikhism": "シク教",
    "Taoism": "道教",
    "Tenrikyo": "天理教",
    "Zoroastrianism": "ゾロアスター教",
}


def tag(chunk: dict) -> str:
    name = chunk["tradition"]
    if chunk["language"] == "ja":
        if name not in TRADITION_JA:
            sys.exit(f"no Japanese tag for tradition {name!r}: add it to TRADITION_JA in tools/mix.py")
        name = TRADITION_JA[name]
    return f"【{name}】\n"


def ocr_sources() -> set[str]:
    """Sources whose text is OCR: National Diet Library scans and archive.org djvu text."""
    manifest = tomllib.loads((CORPUS / "sources.toml").read_text(encoding="utf-8"))
    return {s["id"] for s in manifest["source"]
            if "ndl" in s or any(u.endswith(("_djvu.txt", "_djvu.xml")) for u in s.get("urls", []))}


def token_counter(tokenizer: str | None):
    if not tokenizer:
        def estimate(text: str, lang: str) -> float:
            n = len(text.split()) if lang == "en" else len("".join(text.split()))
            return n * TOKENS_PER[lang]
        return estimate
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    return lambda text, lang: len(tok.encode(text, add_special_tokens=False).ids)


def waterfill(budget: float, weights: dict, caps: dict) -> tuple[dict, float]:
    """Share budget in proportion to weights, no key above its cap; returns what is left over."""
    alloc = {k: 0.0 for k in weights}
    free = {k: w for k, w in weights.items() if w > 0}
    while free and budget > 1e-9:
        total = sum(free.values())
        share = {k: budget * w / total for k, w in free.items()}
        over = [k for k, v in share.items() if v >= caps[k]]
        if not over:
            alloc.update(share)
            return alloc, 0.0
        for k in over:
            alloc[k] = caps[k]
            budget -= caps[k]
            del free[k]
    return alloc, max(budget, 0.0)


def drop_noisiest(chunks: list[dict], scores: dict, frac: float, ocr: set) -> list[dict]:
    by_source = defaultdict(list)
    for c in chunks:
        by_source[c["source"]].append(c)
    dropped = set()
    for s, cs in by_source.items():
        scored = [c for c in cs if c["id"] in scores]
        if s not in ocr or not scored:
            continue
        scored.sort(key=lambda c: scores[c["id"]], reverse=True)
        dropped.update(c["id"] for c in scored[:int(frac * len(scored))])
    return [c for c in chunks if c["id"] not in dropped]


def leave_out(chunks: list[dict], texts: dict, read: dict, wanted: set, count) -> tuple[list[dict], dict, set]:
    """The pieces of sources read closely (tools/scrutiny.py) with the passages the model marked taken
    out, a piece left empty dropped; what was left out of each source; and the chunks not read yet, or
    changed since they were (kept as they are, for --dry-run only). texts: each chunk's whole text."""
    out, report, unread, where, cursor = [], {}, set(), {}, defaultdict(int)
    for c in chunks:
        parent = c.get("parent", c["id"])
        if c["source"] not in wanted:
            out.append(c)
            continue
        rec = read.get(parent)
        if rec is None or rec["sha"] != c["sha"]:
            unread.add(parent)
            out.append(c)
            continue
        r = report.setdefault(c["source"], {"chunks": 0, "marked": 0, "tokens_left_out": 0,
                                            "criteria": defaultdict(int)})
        if parent not in where:
            where[parent] = scrutiny.marked_spans(texts[parent], c["language"], rec)
            r["chunks"] += 1
            r["marked"] += len(rec["marked"])
            for m in rec["marked"]:
                r["criteria"][m["criterion"]] += 1
        offset = texts[parent].find(c["text"], cursor[parent])  # pieces are in order, each a part of the text
        if offset < 0:
            sys.exit(f"{c['id']}: not found in its chunk's text")
        cursor[parent] = offset + len(c["text"])
        text, taken = scrutiny.cut(c["text"], offset, where[parent])
        if taken:
            n = count(text, c["language"]) if text else 0
            r["tokens_left_out"] += c["n"] - n
            c = {**c, "text": text, "n": n}
        if c["text"]:
            out.append(c)
    for r in report.values():
        r["criteria"] = dict(sorted(r["criteria"].items()))
        r["tokens_left_out"] = round(r["tokens_left_out"])
    return out, report, unread


def split(c: dict, most: int, count) -> list[dict]:
    """A chunk of more than `most` tokens, cut into pieces of about equal size, each within `most`:
    at paragraph breaks, or inside a paragraph too long for one piece at line breaks, then at
    sentence ends, and only as a last resort mid-sentence. Each piece keeps the chunk's fields;
    its id is the chunk's with .1, .2, … added, and parent is the chunk's id."""
    lang = c["language"]
    if not most or c["n"] <= most:
        return [{**c, "parent": c["id"]}]

    def long(t):
        return count(t, lang) > most

    atoms = []  # the text in order, each ending at a break; joined, they give the text back
    for para in re.split(r"(?<=\n\n)", c["text"]):
        for line in (re.split(r"(?<=\n)", para) if long(para) else [para]):
            for sent in (re.split(r"(?<=[。！？!?；;])|(?<=\. )", line) if long(line) else [line]):
                if long(sent):  # no break at all: cut it into equal parts
                    k = math.ceil(count(sent, lang) / most) + 1
                    size = math.ceil(len(sent) / k)
                    atoms += [sent[i:i + size] for i in range(0, len(sent), size)]
                elif sent:
                    atoms.append(sent)
    ns = [count(a, lang) for a in atoms]

    def pack(limit):  # in order, a new piece whenever the next atom would take this one past limit
        out, cur, cur_n = [], [], 0
        for a, n in zip(atoms, ns):
            if cur and cur_n + n > limit:
                out.append("".join(cur))
                cur, cur_n = [], 0
            cur.append(a)
            cur_n += n
        return out + ["".join(cur)] if cur else out

    # the fewest pieces that fit, and of those the most even: the lowest limit that still gives
    # that many (else a chunk of 1,900 tokens could come out as 950 + 940 + a scrap of 10)
    k = math.ceil(sum(ns) / most)
    while len(pack(most)) > k:
        k += 1
    lo, hi = max(max(ns), sum(ns) / k), most
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(pack(mid)) <= k else (mid, hi)
    pieces = [t.strip() for t in pack(hi) if t.strip()]
    return [{**c, "id": f"{c['id']}.{k}", "parent": c["id"], "text": t, "n": count(t, lang)}
            for k, t in enumerate(pieces, 1)]


def hold_out(chunks: list[dict], frac: float, min_chunks: int, most: int, rng) -> tuple[list, list]:
    """A few chunks of each tradition for validation, never the only chunks of a small source.
    At most `most` per tradition, so the validation loss is not just the big traditions'. A chunk
    cut into pieces is held out whole, so no piece of it is trained on."""
    pieces = defaultdict(list)
    for c in chunks:
        pieces[c.get("parent", c["id"])].append(c)
    by_trad, per_source = defaultdict(list), defaultdict(int)
    for parent, ps in pieces.items():
        by_trad[ps[0]["tradition"]].append(parent)
        per_source[ps[0]["source"]] += 1
    valid_parents = set()
    for t, parents in sorted(by_trad.items()):
        if len(parents) < min_chunks:
            continue
        candidates = [p for p in parents if per_source[pieces[p][0]["source"]] >= 4]
        k = min(max(1, round(frac * len(parents))), most, len(candidates))
        valid_parents.update(rng.sample(candidates, k))
    return ([c for c in chunks if c.get("parent", c["id"]) not in valid_parents],
            [c for c in chunks if c.get("parent", c["id"]) in valid_parents])


def draw(chunks: list[dict], target: float, rng) -> list[dict]:
    """Whole repeats of every chunk, then a random part-repeat to reach the target."""
    n = sum(c["n"] for c in chunks)
    if not n or target <= 0:
        return []
    r = target / n
    out = [c for _ in range(int(r)) for c in chunks]
    rest, acc = (r - int(r)) * n, 0.0
    order = chunks[:]
    rng.shuffle(order)
    for c in order:
        if acc + c["n"] / 2 > rest:
            break
        out.append(c)
        acc += c["n"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=float, help="training tokens in all (default: the corpus size)")
    ap.add_argument("--ja-share", type=float, default=0.5, help="Japanese share of the tokens")
    ap.add_argument("--alpha", type=float, default=0.3, help="balance between traditions")
    ap.add_argument("--source-alpha", type=float, default=0.5, help="balance between sources")
    ap.add_argument("--cap", type=float, default=5.0, help="most times any text is repeated")
    ap.add_argument("--untagged", type=float, default=0.1, help="share of examples without a tag")
    ap.add_argument("--ocr-weight", type=float, default=1.0, help="multiplier on OCR sources' shares")
    ap.add_argument("--ceiling", type=float, default=CEILING,
                    help="most any tradition may have, as a multiple of an equal share of its language "
                         "(default %(default)s)")
    ap.add_argument("--max-share", action="append", metavar="TRADITION=FRACTION",
                    help="most of its language's training tokens one tradition may have, in place of the "
                         "ceiling (repeatable; default none)")
    ap.add_argument("--chunk-scores", help="JSONL of {id, bpc} for every chunk")
    ap.add_argument("--drop-noisiest", type=float, default=0.15,
                    help="with --chunk-scores: share of each OCR source's chunks to drop")
    ap.add_argument("--keep-whole", action="append", metavar="SOURCE",
                    help="an OCR source --drop-noisiest leaves whole "
                         f"(repeatable; default {' '.join(KEEP_WHOLE)}; 'none' for no exceptions)")
    ap.add_argument("--valid", type=float, default=0.05, help="share of each tradition held out")
    ap.add_argument("--valid-min", type=int, default=8,
                    help="traditions with fewer chunks than this are not held out from")
    ap.add_argument("--valid-max", type=int, default=6, help="most chunks held out per tradition")
    ap.add_argument("--tokenizer", help="tokenizer.json, to count tokens exactly")
    ap.add_argument("--max-tokens", type=int, default=1000,
                    help="cut longer chunks into pieces of at most this many tokens, at paragraph breaks "
                         "(0 keeps chunks whole; default %(default)s, for training windows of 1024)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="mix")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.max_share is None:
        args.max_share = MAX_SHARE
    max_share = {}
    for item in args.max_share:
        name, _, frac = item.rpartition("=")
        if not name or not 0 < float(frac) <= 1:
            sys.exit(f"--max-share wants TRADITION=FRACTION, such as Tenrikyo=0.11, not {item!r}")
    if args.ceiling < 1:
        sys.exit("--ceiling below 1 leaves part of the budget with nowhere to go")
        max_share[name] = float(frac)
    if args.keep_whole is None:
        args.keep_whole = KEEP_WHOLE
    args.keep_whole = [s for s in args.keep_whole if s != "none"]
    unknown = set(args.keep_whole) - ocr_sources()
    if unknown:
        sys.exit(f"--keep-whole: not an OCR source: {', '.join(sorted(unknown))}")

    rng = random.Random(args.seed)
    count = token_counter(args.tokenizer)
    ocr = ocr_sources()
    scores = {}
    if args.chunk_scores:
        for line in open(args.chunk_scores, encoding="utf-8"):
            r = json.loads(line)
            scores[r["id"]] = r["bpc"]

    read, wanted = scrutiny.load(), scrutiny.scrutinised()
    pools, valid, corpus_tokens, left_out, unread = {}, [], {}, {}, set()
    for lang in ("en", "ja"):
        chunks = [json.loads(l) for l in open(CORPUS / f"corpus.{lang}.jsonl", encoding="utf-8")]
        for c in chunks:
            c["n"] = count(c["text"], lang)
            c["sha"] = scrutiny.digest(c["text"])
        texts = {c["id"]: c["text"] for c in chunks}
        chunks = [p for c in chunks for p in split(c, args.max_tokens, count)]
        corpus_tokens[lang] = sum(c["n"] for c in chunks)
        chunks, left_out[lang], not_read = leave_out(chunks, texts, read, wanted, count)
        unread |= not_read
        if scores:
            chunks = drop_noisiest(chunks, scores, args.drop_noisiest, ocr - set(args.keep_whole))
        train, held = hold_out(chunks, args.valid, args.valid_min, args.valid_max, rng)
        pools[lang] = train
        valid += held

    if unread:
        msg = (f"{len(unread)} chunks of texts of movements founded in {scrutiny.SINCE} or later are not read yet "
               "(or changed since): run tools/scrutiny.py")
        if not args.dry_run:
            sys.exit(msg)
        print(f"warning: {msg}; this dry run takes them whole", file=sys.stderr)

    total = args.tokens or sum(corpus_tokens.values())
    budget = {"ja": total * args.ja_share, "en": total * (1 - args.ja_share)}

    unknown = set(max_share) - {c["tradition"] for pool in pools.values() for c in pool}
    if unknown:
        sys.exit(f"--max-share: no tradition named {', '.join(sorted(unknown))} in the corpus")

    examples, report = [], {}
    for lang, pool in pools.items():
        src_n, src_trad, by_src = defaultdict(float), {}, defaultdict(list)
        for c in pool:
            src_n[c["source"]] += c["n"]
            src_trad[c["source"]] = c["tradition"]
            by_src[c["source"]].append(c)
        q = {s: args.ocr_weight if s in ocr else 1.0 for s in src_n}
        trad_n = defaultdict(float)
        for s, n in src_n.items():
            trad_n[src_trad[s]] += n
        # tempered size, scaled by how much of the tradition is OCR when --ocr-weight < 1
        trad_w = {t: n ** args.alpha * sum(src_n[s] * q[s] for s in src_n if src_trad[s] == t) / n
                  for t, n in trad_n.items()}
        ceiling = args.ceiling / len(trad_n)
        trad_cap = {t: min(args.cap * n, max_share.get(t, ceiling) * budget[lang]) for t, n in trad_n.items()}
        trad_alloc, short = waterfill(budget[lang], trad_w, trad_cap)
        if short:
            print(f"warning: {lang}: {short:,.0f} tokens of the budget cannot be placed without "
                  f"repeating some text more than {args.cap:g} times", file=sys.stderr)
        lang_report = {}
        for t in sorted(trad_n, key=trad_n.get, reverse=True):
            srcs = [s for s in src_n if src_trad[s] == t]
            src_alloc, _ = waterfill(trad_alloc[t], {s: src_n[s] ** args.source_alpha * q[s] for s in srcs},
                                     {s: args.cap * src_n[s] for s in srcs})
            got_t = 0.0
            sources = {}
            for s in sorted(srcs, key=src_n.get, reverse=True):
                drawn = draw(by_src[s], src_alloc[s], rng)
                examples += drawn
                got = sum(c["n"] for c in drawn)
                got_t += got
                sources[s] = {"corpus": round(src_n[s]), "train": round(got),
                              "repeats": round(got / src_n[s], 2), "ocr": s in ocr}
            lang_report[t] = {"corpus": round(trad_n[t]), "train": round(got_t),
                              "repeats": round(got_t / trad_n[t], 2), "sources": sources}
        report[lang] = lang_report

    # print the allocation
    for lang, lr in report.items():
        c_tot = sum(v["corpus"] for v in lr.values())
        t_tot = sum(v["train"] for v in lr.values())
        print(f"\n{lang}: {c_tot:,} tokens in the corpus (after hold-out) -> {t_tot:,} in training")
        for s, r in left_out[lang].items():
            print(f"  left out of {s}: {r['marked']} passages marked in {r['chunks']} chunks "
                  f"({', '.join(f'{k} {v}' for k, v in r['criteria'].items()) or 'none'}), "
                  f"{r['tokens_left_out']:,} tokens")
        print(f"  {'tradition':28} {'corpus':>7} {'train':>7} {'repeats':>8}")
        for t, v in lr.items():
            print(f"  {t:28} {100 * v['corpus'] / c_tot:6.1f}% {100 * v['train'] / t_tot:6.1f}% "
                  f"{v['repeats']:7.2f}x")
    t_all = len(examples)
    print(f"\n{t_all:,} training examples, {len(valid):,} held out for validation"
          + (f", in pieces of at most {args.max_tokens} tokens" if args.max_tokens else "")
          + (" (estimated tokens)" if not args.tokenizer else ""))
    if args.dry_run:
        return

    rng.shuffle(examples)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for c in examples:
            text = c["text"] if rng.random() < args.untagged else tag(c) + c["text"]
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    with open(out / "valid.jsonl", "w", encoding="utf-8") as f:
        for c in valid:
            f.write(json.dumps({"text": tag(c) + c["text"], "language": c["language"],
                                "tradition": c["tradition"], "source": c["source"]},
                               ensure_ascii=False) + "\n")
    settings = {k: v for k, v in vars(args).items() if k != "dry_run"}
    settings["tokens"] = round(total)
    (out / "manifest.json").write_text(json.dumps(
        {"settings": settings, "token_counts": "exact" if args.tokenizer else "estimated",
         "valid": sorted(c["id"] for c in valid), "left_out": left_out, "allocation": report},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/"
          "train.jsonl, valid.jsonl, manifest.json")


if __name__ == "__main__":
    main()
