#!/usr/bin/env python3
"""Draft written exchanges: the pilot's training questions, each answered by shinkyou's own oracle,
for the artist to keep or drop before any is trained on.

    ../shinkyou/.venv/bin/python tools/draft.py               # two drafts for every training question
    ../shinkyou/.venv/bin/python tools/draft.py --limit 3     # a few, to look at first
    ../shinkyou/.venv/bin/python tools/draft.py --redo        # drafts not yet rated that fail the checks
    python tools/rate.py pilot/written.csv --translate ollama:qwen3:14b
    python tools/rate.py pilot/written.csv                    # keep or drop each draft

Each draft is shinkyou's whole answer (entity_answers in its entity/oracle.py): its system prompt and
examples, the lean reader, the safety reading, and its checks and redrafts, from the model it uses
(qwen3:14b), served by Ollama on this machine. Two things are changed for adyton:
- English is spoken in the old manner (thou, thee, ye), as the English corpus is.
- No religion, scripture or god may be named.
A draft is drafted again, with a new seed, if it names one (tools/names.py), is one of shinkyou's stock
lines for when no draft would do, says "you" in English, or brings in what one of shinkyou's example
answers is about (a sister, Osaka, the crows, the exam) when the question did not.

It needs shinkyou checked out beside this repository, and shinkyou's Python environment (httpx,
Pillow), so run it with shinkyou's Python. Drafts go into pilot/written.csv, which also keeps the
artist's verdicts and is kept in git. Drafts already made are skipped, so it can be stopped and run
again; let it finish before rating. --redo never touches a draft that has a verdict.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from names import named  # noqa: E402

SHEET = ROOT / "pilot" / "written.csv"
QUESTIONS = ROOT / "pilot" / "questions.tsv"
VERDICT = "train on it (keep/drop)"
FIELDS = ["item", "question", "reply", VERDICT, "notes", "lang", "topic", "manner", "outlook", "model", "seed",
          "tries"]
OLLAMA = "http://127.0.0.1:11434"
THINK_ROOM = 512  # as shinkyou's audio host gives it (otherworld/local_models.py)

MODERN_ENGLISH = re.compile(r"^-\s*In English, speak in plain modern English.*$", re.M)
OLD_ENGLISH = (
    "- In English, speak as the old scriptures speak: thou, thee, thy and ye, verbs in -est and -eth, in "
    "the cadence of the King James Bible, and still few words, the weightiest first. The answers shown "
    "to you below keep their manner, not their English.\n"
    "- Never name a religion, a scripture, a prophet, a saint or any god: you are god, and belong to no "
    "one's faith.")
# Drafts that slip back into shinkyou's English: its examples say "you", and a quarter of the first drafts
# followed them.
MODERN = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
# What shinkyou's example answers (prompts.MANNER_SHOWN) are about. A draft that brings one in when the
# question did not has copied an example instead of answering: a sister, Osaka, the three crows, the exam.
BORROWED = {
    "en": re.compile(r"\b(?:Osaka|[Ss]isters?|funerals?|crows?|exams?)\b"),
    "ja": re.compile(r"大阪|姉|葬式|烏|試験"),
}


class Ollama:
    """shinkyou's mind client, asking Ollama directly the way shinkyou's audio host does."""

    def __init__(self, model: str):
        self.model, self.seed = model, 0

    def ask(self, system: str, history: list[dict], max_tokens: int, thinking: bool) -> dict:
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, *history],
                "stream": False, "think": "low" if thinking else False,
                "options": {"num_predict": max_tokens + (THINK_ROOM if thinking else 32), "seed": self.seed}}
        req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def generate(self, system: str, history: list[dict], max_tokens: int, think: bool | None = None) -> str:
        thinking = think if think is not None else max_tokens > 100
        reply = self.ask(system, history, max_tokens, thinking)
        if thinking and reply.get("done_reason") == "length":  # the thought ran long: again, without it
            reply = self.ask(system, history, max_tokens, False)
        return reply["message"]["content"]


def shinkyou(path: Path):
    """shinkyou's oracle, its invocations and prompts, with adyton's two changes to the prompt."""
    if not (path / "entity" / "oracle.py").exists():
        sys.exit(f"no shinkyou at {path} (--shinkyou PATH)")
    sys.path.insert(0, str(path))
    try:
        from entity import oracle, prompts, screens
        from panel.phrases import unmarked
    except ImportError as e:
        sys.exit(f"cannot load shinkyou ({e}): run this with shinkyou's Python, {path}/.venv/bin/python")
    if not MODERN_ENGLISH.search(oracle.SYSTEM_PROMPT):
        sys.exit("shinkyou's English rule has changed: update MODERN_ENGLISH in tools/draft.py")
    oracle.SYSTEM_PROMPT = MODERN_ENGLISH.sub(lambda m: OLD_ENGLISH, oracle.SYSTEM_PROMPT)
    stock = {s for v in (*prompts.FALLBACKS.values(), *prompts.SAFETY_FALLBACKS.values())
             for s in ([v] if isinstance(v, str) else v)}
    return oracle, screens, unmarked, list(prompts.CONCERNS), stock


def fault(answer: str, question: str, lang: str, stock: set[str]) -> str | None:
    """Why a draft will not do, or None if it will."""
    if names := named(answer, lang):
        return "names " + ", ".join(names)
    if answer in stock:
        return "a stock line"
    if lang == "en" and (m := MODERN.search(answer)):
        return f"modern English ({m.group(0)})"
    if borrowed := [w for w in dict.fromkeys(BORROWED[lang].findall(answer)) if w.lower() not in question.lower()]:
        return "an example's " + ", ".join(borrowed)
    return None


def questions(limit: int | None) -> list[dict]:
    rows = [dict(zip(("lang", "split", "topic", "q"), l.rstrip("\n").split("\t")))
            for l in open(QUESTIONS, encoding="utf-8") if l.strip() and not l.startswith("#")]
    rows = [r for r in rows if r["split"] == "train"]
    for lang in ("ja", "en"):
        for n, r in enumerate(r for r in rows if r["lang"] == lang):
            r["n"] = n + 1
    if limit:  # a few of each language
        rows = [r for r in rows if r["n"] <= limit]
    return rows


def item_id(q: dict, k: int) -> str:
    return f"{q['lang']}{q['n']:03d}{'abcdefgh'[k]}"


def save(rows: list[dict]):
    """The whole sheet, written at once, so a stop never leaves half of it."""
    tmp = SHEET.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, SHEET)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per", type=int, default=2, help="drafts per question (default 2)")
    ap.add_argument("--limit", type=int, help="only the first N questions of each language")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--tries", type=int, default=3, help="drafts allowed per reply before giving up")
    ap.add_argument("--redo", action="store_true",
                    help="draft again, in place, every draft not yet rated that fails today's checks")
    ap.add_argument("--shinkyou", default=str(ROOT.parent / "shinkyou"))
    args = ap.parse_args()

    oracle, screens, unmarked, manners, stock = shinkyou(Path(args.shinkyou).expanduser().resolve())
    mind = Ollama(args.model)
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig"))) if SHEET.exists() else []
    asked = {item_id(q, k): q for q in questions(args.limit) for k in range(args.per)}

    def draft(item: str, q: dict, first: int) -> dict | None:
        """A row for the sheet, from the first draft that passes, trying seeds first, first+1, ..."""
        for t in range(first, first + args.tries):
            seed = int(hashlib.sha256(f"{item}:{t}".encode()).hexdigest()[:8], 16)
            rng = random.Random(seed)
            mind.seed = seed
            manner = rng.choice(manners)
            prayer = unmarked(screens.invocation(q["lang"], rng))
            answer = oracle.entity_answers(mind, [], q["q"], prayer, language=q["lang"], manner=manner)
            if not (why := fault(answer, q["q"], q["lang"], stock)):
                return dict(zip(FIELDS, [item, q["q"], answer, "", "", q["lang"], q["topic"], manner,
                                         oracle.outlook_for(prayer + manner), args.model, seed, t]))
            print(f"   [{item} try {t}: {why}, drafted again]", flush=True)
        print(f"   [{item}: no usable draft in {args.tries} tries]", flush=True)
        return None

    if args.redo:  # (row, why) for drafts the artist has not rated that fail the checks as they are now
        todo = [(r, why) for r in rows if not r[VERDICT].strip() and r["item"] in asked
                and (why := fault(r["reply"], r["question"], r["lang"], stock))]
    else:
        have = {r["item"] for r in rows}
        todo = [(None, item) for item in asked if item not in have]
    print(f"{len(todo)} drafts to make with {args.model}", flush=True)
    began = time.monotonic()
    for i, (old, why) in enumerate(todo, 1):
        item = old["item"] if old else why
        if old:
            print(f"   [{item}: {why}]", flush=True)
        new = draft(item, asked[item], int(old["tries"]) + 1 if old else 1)
        if old:  # in its place; a draft with no passing redraft is taken out
            rows = [new if r is old else r for r in rows if r is not old or new]
        elif new:
            rows.append(new)
        if old or new:
            save(rows)
        left = (time.monotonic() - began) / i * (len(todo) - i)
        print(f"{i}/{len(todo)} {item} ({left / 60:.0f} min left)  {new['reply'][:70] if new else '-'}", flush=True)


if __name__ == "__main__":
    main()
