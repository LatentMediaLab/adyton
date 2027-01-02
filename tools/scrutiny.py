#!/usr/bin/env python3
"""A closer look at the texts of modern religious movements: a model marks passages to leave out.

The corpus's older texts are taken whole. A movement founded in 1800 or later (`founded` in
corpus/sources.toml: Tenrikyo, Konkōkyō, Ōmoto, Hirata's school, Izumo Taishakyō) was made in the
industrial age, beside the nation states and their wars, and its books can carry that age's
politics as revelation: Ōmoto's Shin'yu sets Japan above a world of beasts, Tenrikyo's norito
pray for the emperor's reign and for the dead of a war. The artist chose (January 2027) that such
texts be read more closely, and the older ones given a free pass.

Every corpus chunk of such a source is cut into passages (sentences, or paragraphs without a
sentence end), numbered, and sent to Gemini, which marks the passages that do one of CRITERIA.
Gemini judges; nothing here decides what a passage says. tools/mix.py leaves the marked passages
out of the training mix; the corpus itself keeps them, as the record of the texts.

Writes corpus/scrutiny.jsonl, a line for each chunk and each model that read it: its id, source,
a hash of its text (a chunk whose text has changed since is read again), the model and the marked
passages, with Gemini's English for the artist, who reads translations. Resumable. A source can be
read a second time by another model (--model, --source): a passage is left out if any reader marked
it. Ōmoto was, by Gemini Pro (January 2027), because Flash left unmarked passages that plainly met
the criteria, and the ceiling has Ōmoto read almost four times over.

    python tools/scrutiny.py --dry-run          # what would be read, and about what it costs
    python tools/scrutiny.py --budget 5         # read, stopping before $5 is spent
    python tools/scrutiny.py --model gemini-pro-latest --source ja-omoto-shinyu \
        --price-in 2 --price-out 12 --budget 3  # a second reader for one source
    python tools/scrutiny.py --sheet            # pilot/out/scrutiny/marked.csv, to read what is left out
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import sys
import threading
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
STORE = CORPUS / "scrutiny.jsonl"
SINCE = 1800  # movements founded in this year or later are read closely

CRITERIA = {
    "A": "It sets one nation, people or race above the others, or speaks of other countries or peoples as "
         "beasts, demons, impure or lesser, or looks forward to their defeat or subjugation.",
    "B": "It makes the emperor, the state, its wars, or dying for them sacred, or makes loyalty to them a "
         "religious duty.",
    "C": "It tells the sick not to see doctors or take medicine, or to stop a treatment.",
}

PROMPT = """The numbered passages below are one part of {title}, by {by}: a text of a religious movement founded in {founded}. It is among the religious texts of many ages and peoples that are used to teach a language model to speak as a god who belongs to no one religion. The texts of movements from the modern age are read closely first, and a few of their passages are left out: those that would teach the god the politics of their own time rather than wisdom.

Mark a passage if it does one of these:
{criteria}

Do not mark a passage only because it is stern, threatens punishment, foretells disaster or the end of the world, condemns greed, luxury, pride or unbelief in people in general, praises its god, tells of the movement's founder, or concerns the running of the movement. Mark each passage that itself does one of the things above, and a passage that only continues such a statement. Most passages need no mark. The text is old, and may have errors from scanning.

{passages}

Answer in JSON: {{"marked": [{{"passage": <its number>, "criterion": "A", "B" or "C", "english": "<the passage translated into English>"}}]}}, with an empty list if no passage is marked."""

SCHEMA = {"type": "OBJECT", "properties": {"marked": {"type": "ARRAY", "items": {
    "type": "OBJECT", "properties": {"passage": {"type": "INTEGER"}, "criterion": {"type": "STRING", "enum": list(CRITERIA)},
                                     "english": {"type": "STRING"}},
    "required": ["passage", "criterion", "english"]}}}, "required": ["marked"]}


def manifest() -> dict:
    return {s["id"]: s for s in tomllib.loads((CORPUS / "sources.toml").read_text(encoding="utf-8"))["source"]}


def scrutinised(sources: dict | None = None) -> set[str]:
    """The sources read closely: those whose movement was founded in SINCE or later."""
    return {i for i, s in (sources or manifest()).items() if s.get("founded", 0) >= SINCE}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def spans(text: str, lang: str) -> list[tuple[int, int]]:
    """Where the text's passages are: cut at sentence ends (a closing bracket stays with its sentence)
    and at paragraph breaks, each (start, end) stripped of the space around it."""
    if lang == "ja":
        pat = r"(?<=[。！？])(?![」』）])|(?<=[。！？][」』）])|\n\s*\n"
    else:
        pat = r"(?<=[.!?])\s+(?=[A-Z\"'“‘(])|\n\s*\n"
    out, start = [], 0
    for m in [*re.finditer(pat, text), None]:
        end = m.start() if m else len(text)
        seg = text[start:end]
        if seg.strip():
            s = start + len(seg) - len(seg.lstrip())
            out.append((s, start + len(seg.rstrip())))
        if m:
            start = m.end()
    return out


def passages(text: str, lang: str) -> list[str]:
    """The text's passages, as Gemini reads them, numbered from 1."""
    return [text[s:e] for s, e in spans(text, lang)]


def records() -> dict:
    """{(chunk id, model): record} from corpus/scrutiny.jsonl, the last line for each."""
    if not STORE.exists():
        return {}
    return {(r["id"], r["model"]): r for r in map(json.loads, open(STORE, encoding="utf-8"))}


def load() -> dict:
    """{chunk id: record}, every reader's marks together: a passage any reader marked, with the first
    reader's criterion and English and the names of all who marked it. Readings of the chunk's text as it
    was last read; older ones are left out."""
    by_id = {}
    for r in records().values():
        by_id.setdefault(r["id"], []).append(r)
    out = {}
    for i, rs in by_id.items():
        sha = rs[-1]["sha"]
        rs = [r for r in rs if r["sha"] == sha]
        marked = {}
        for r in rs:
            for m in r["marked"]:
                marked.setdefault(m["passage"], {**m, "by": []})["by"].append(r["model"])
        out[i] = {**rs[0], "models": [r["model"] for r in rs], "marked": [marked[k] for k in sorted(marked)]}
    return out


def marked_spans(chunk_text: str, lang: str, rec: dict) -> list[tuple[int, int]]:
    """Where in the chunk the passages marked in its record are. By place, not by words: a short
    passage marked once (Hirata's "clap your hands") is not taken out where it was not marked."""
    sp = spans(chunk_text, lang)
    out = []
    for m in rec["marked"]:
        s, e = sp[m["passage"] - 1]
        if chunk_text[s:e] != m["text"]:
            sys.exit(f"{rec['id']}: passage {m['passage']} is not the one marked (tools/scrutiny.py spans)")
        out.append((s, e))
    return out


def cut(text: str, offset: int, marked: list[tuple[int, int]]) -> tuple[str, int]:
    """A piece of a chunk, beginning at offset in it, with the parts of it in marked spans taken out,
    and how many characters were taken. A passage across two pieces is taken out of both."""
    keep = [True] * len(text)
    for s, e in marked:
        for i in range(max(s - offset, 0), min(e - offset, len(text))):
            keep[i] = False
    taken = keep.count(False)
    if not taken:
        return text, 0
    out = "".join(ch for ch, k in zip(text, keep) if k)
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = re.sub(r"(?<=\S)  +(?=\S)", " ", out)
    return out.strip(), taken


def to_read(sources: dict, have: dict, model: str, only: list | None) -> list[dict]:
    """The chunks model has not read as they are now: of the sources read closely, or of only those."""
    wanted = scrutinised(sources) & set(only or sources)
    out = []
    for lang in ("en", "ja"):
        for c in map(json.loads, open(CORPUS / f"corpus.{lang}.jsonl", encoding="utf-8")):
            if c["source"] in wanted and have.get((c["id"], model), {}).get("sha") != digest(c["text"]):
                out.append(c)
    return out


def sheet(have: dict, sources: dict) -> None:
    out = ROOT / "pilot" / "out" / "scrutiny"
    out.mkdir(parents=True, exist_ok=True)
    rows = [(r["source"], r["id"], m["passage"], m["criterion"], " ".join(m["by"]), m["text"], m["english"])
            for r in have.values() for m in r["marked"]]
    with open(out / "marked.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "chunk", "passage", "criterion", "marked by", "text", "english"])
        w.writerows(sorted(rows))
    print(f"{len(rows)} marked passages in {(out / 'marked.csv').relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gemini-flash-latest")
    ap.add_argument("--budget", type=float, default=5.0, help="dollars: no request is sent once this is spent")
    ap.add_argument("--price-in", type=float, default=1.50, help="dollars a million input tokens (Flash's, January 2027)")
    ap.add_argument("--price-out", type=float, default=7.50, help="dollars a million output tokens, thinking included")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="read at most this many chunks")
    ap.add_argument("--source", action="append", help="read only this source (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="say what would be read, and send nothing")
    ap.add_argument("--sheet", action="store_true", help="write pilot/out/scrutiny/marked.csv, and send nothing")
    args = ap.parse_args()

    sources = manifest()
    if args.sheet:
        return sheet(load(), sources)
    unknown = set(args.source or []) - scrutinised(sources)
    if unknown:
        sys.exit(f"--source: not a source read closely: {', '.join(sorted(unknown))}")
    have = records()
    todo = to_read(sources, have, args.model, args.source)[:args.limit]
    wanted = scrutinised(sources)
    print(f"sources founded in {SINCE} or later: {', '.join(sorted(wanted))}")
    print(f"{sum(m == args.model for _, m in have)} chunks read by {args.model} already; {len(todo)} to read")
    if not todo:
        return
    chars = sum(len(c["text"]) for c in todo)
    # about a token a character of Japanese, the prompt's 450 or so, and about 5,500 of thinking and answer
    # (gemini-3.8-flash on the first ten chunks, January 2027)
    est = len(todo) * (450 * args.price_in + 5500 * args.price_out) / 1e6 + chars * args.price_in / 1e6
    print(f"{chars:,} characters; about ${est:.2f} at ${args.price_in}/${args.price_out} a million tokens")
    if args.dry_run:
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
    import pilot  # noqa: E402  (its Gemini key and retries)
    key, wait_turn = pilot.gemini_key(), pilot.pacer(0)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent"
    lock, spent = threading.Lock(), {"in": 0, "out": 0, "dollars": 0.0}
    criteria = "\n".join(f"{k}. {v}" for k, v in CRITERIA.items())

    def read(c: dict) -> dict | None:
        s = sources[c["source"]]
        ps = passages(c["text"], c["language"])
        prompt = PROMPT.format(title=s["title"], by=s["by"], founded=s["founded"], criteria=criteria,
                               passages="\n".join(f"[{i}] {p}" for i, p in enumerate(ps, 1)))
        for attempt in range(3):
            with lock:
                if spent["dollars"] >= args.budget:
                    return None
            found = pilot.gemini_post(url, {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                                            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 16384,
                                                                 "responseMimeType": "application/json",
                                                                 "responseSchema": SCHEMA}}, key, wait_turn)
            u = found.get("usageMetadata", {})
            n_in, n_out = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
            with lock:
                spent["in"] += n_in
                spent["out"] += n_out
                spent["dollars"] += (n_in * args.price_in + n_out * args.price_out) / 1e6
            parts = found.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            try:
                got = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))["marked"]
                if all(1 <= m["passage"] <= len(ps) and m["criterion"] in CRITERIA for m in got):
                    marked = {m["passage"]: m for m in got}
                    return {"id": c["id"], "source": c["source"], "sha": digest(c["text"]), "model": args.model,
                            "version": found.get("modelVersion", "?"), "passages": len(ps),
                            "marked": [{"passage": i, "criterion": m["criterion"], "text": ps[i - 1],
                                        "english": m["english"].strip()} for i, m in sorted(marked.items())]}
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
            print(f"  {c['id']}: an answer that was not the marks asked for, asking again", flush=True)
        print(f"  {c['id']}: no usable answer in three tries; left to read again", flush=True)
        return None

    done = marked = 0
    with open(STORE, "a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        for r in concurrent.futures.as_completed([ex.submit(read, c) for c in todo]):
            r = r.result()
            if r is None:
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            marked += len(r["marked"])
            if done % 25 == 0:
                print(f"  {done}/{len(todo)} read, {marked} passages marked, ${spent['dollars']:.2f}", flush=True)
    # a chunk read again replaces its old line
    latest = records()
    STORE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in latest.values()), encoding="utf-8")
    print(f"{done} of {len(todo)} chunks read ({datetime.now(timezone.utc):%Y-%m-%d}), {marked} passages marked; "
          f"{spent['in']:,} tokens in, {spent['out']:,} out, about ${spent['dollars']:.2f}")
    if done < len(todo):
        print(f"{len(todo) - done} left: the budget ran out or answers failed; run again to go on")


if __name__ == "__main__":
    main()
