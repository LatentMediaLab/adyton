#!/usr/bin/env python3
"""Who speaks in a passage, and is a god spoken to or spoken of? The god of the series speaks as
itself: "I" of itself and "you" to the seeker, never "God" in the third person, and never as a
person at prayer.

    python tools/voice.py sample     # draw passages for the artist to mark keep or drop
    python tools/rate.py pilot/voice.csv
    python tools/voice.py check      # how often the rules agree with those marks

voice(text, lang) tags a text by the first rule that matches, in this order:

    narrative   tells what others said ("they said:", "Say:", いへり, 答へき): a story, not the god
    prayer      speaks to a god ("O LORD", "my God", a capital Thou mid-sentence, 主よ)
    about       speaks of a god in the third person ("God gives", a capital He mid-sentence, 神は);
                "your Lord" and "thy Lord" are the god speaking of itself, and do not count
    first       speaks as I or We, which may be a god or a sage
    people      speaks as a lowercase "we" (English): people, where the god's We has a capital
    second      speaks to someone as you, with no I
    impersonal  none of these

keeps(text, lang) is the filter: first, second and impersonal are kept. The rules are rough on
purpose; `check` says how rough, against the artist's marks. Against the 98 marked in December
2026 they agree 76% of the time, and 75% of what they keep the artist kept too. What they miss is
mostly content rather than voice: law, lists of peoples, fragments that need their context.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from names import named  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "pilot" / "out" / "passages.jsonl"
SHEET = ROOT / "pilot" / "voice.csv"
COLUMN = "voice (keep/drop)"

RULES = {
    "en": {
        # Parker's Code of Handsome Lake sets a space before the colon ("They said :") and opens
        # speech with a quote mark after a comma ("And the prophet answering said, ' They ...")
        "narrative": r"\b(?:said|say|saith|says|answered|asked|ask them)\b(?: unto [^:.!?]{1,40})? ?:"
                     r"|\b(?:said|saith|says|answered|asked|replied|shouted|cried)\b,? ?[\"'“‘]|\bit was said\b",
        "prayer": r"\b(?:O|Oh|my|our|Our|My) (?:Lord|LORD|God)\b|[a-z,;:] (?:Thou|Thee|Thy|Thine)\b",
        "about": r"(?<!I am )(?<!I am the )(?<!your )(?<!thy )\b(?:God|Lord|LORD)\b"
                 r"|[a-z,;:] (?:He|Him|His|Himself)\b",
        "first": r"\b(?:I|me|my|mine|myself)\b|[a-z,;:] (?:We|Us|Our)\b",
        "people": r"\b(?:we|us|our|ourselves)\b",
        "second": r"\b(?:you|your|yours|ye|thou|thee|thy|thine)\b",
    },
    "ja": {
        "narrative": r"いへり|いへば|答へき|答へて|といふ|と問",
        "prayer": r"(?:主|神|ヱホバ|エホバ|佛|仏|上帝)よ(?=[、。！!\s]|$)",  # not 神より (from God)
        "about": r"(?<![精鬼])神(?![聖道社殿經経])|(?<![天君])主(?:は|の|に|を|が)|ヱホバ|エホバ|上帝|天帝",
        "first": r"(?<!自)[我吾]|[余予朕]|われ|わが|わたし",
        "second": r"[汝爾卿]|なんぢ|なんじ|そなた",
    },
}
KEPT = {"first", "second", "impersonal"}


def voice(text: str, lang: str) -> str:
    return next((tag for tag, rx in RULES[lang].items() if re.search(rx, text)), "impersonal")


def keeps(text: str, lang: str) -> bool:
    return voice(text, lang) in KEPT


def pool() -> list[dict]:
    """The pilot's passages that could become replies: clean enough, and naming no religion."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pilot import mark_kept
    ps = mark_kept([json.loads(l) for l in open(PASSAGES, encoding="utf-8")])
    return [p for p in ps if p["keep"] and not named(p["text"], p["lang"])]


def cmd_sample(args):
    if SHEET.exists() and not args.force:
        sys.exit(f"{SHEET} exists (it may hold your marks); --force to draw again")
    rng = random.Random(args.seed)
    by = {}
    for p in pool():
        by.setdefault((p["lang"], voice(p["text"], p["lang"])), []).append(p)
    # the same number from every tag in each language, so every rule's errors show
    picked = [p for key in sorted(by) for p in rng.sample(by[key], min(args.each, len(by[key])))]
    rng.shuffle(picked)
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "reply", COLUMN, "notes", "id", "lang", "source"])
        for i, p in enumerate(picked):
            start = i // args.screen * args.screen
            label = f"Passages {start + 1}–{min(start + args.screen, len(picked))} of {len(picked)}"
            w.writerow([i + 1, label, p["text"], "", "", p["id"], p["lang"], p["source"]])
    print(f"{len(picked)} passages → {SHEET}")
    print(dict(Counter((l, t) for (l, t), ps in by.items() for _ in range(min(args.each, len(ps))))))


def cmd_check(args):
    rows = [r for r in csv.DictReader(open(SHEET, encoding="utf-8-sig")) if r[COLUMN].strip()]
    if not rows:
        sys.exit(f"no marks in {SHEET} yet")
    for lang in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        agree = sum(keeps(r["reply"], lang) == (r[COLUMN] == "keep") for r in rs)
        print(f"\n{lang}: {len(rs)} marked, the rules agree on {agree} ({agree / len(rs):.0%})")
        for tag in (*RULES[lang], "impersonal"):
            t = [r for r in rs if voice(r["reply"], lang) == tag]
            if t:
                kept = sum(r[COLUMN] == "keep" for r in t)
                print(f"   {tag:<11} {'kept' if tag in KEPT else 'left out'} by the rules · you kept {kept} of {len(t)}")
        if args.show:
            for r in rs:
                if keeps(r["reply"], lang) != (r[COLUMN] == "keep"):
                    print(f"   ✗ {r['item']:>3} {voice(r['reply'], lang):<10} you: {r[COLUMN]:<4} "
                          f"{r['source']}: {' '.join(r['reply'].split())[:110]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw passages to mark into pilot/voice.csv")
    s.add_argument("--each", type=int, default=10, help="passages per tag per language (default 10)")
    s.add_argument("--screen", type=int, default=5, help="passages shown together (default 5)")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--force", action="store_true")
    c = sub.add_parser("check", help="compare the rules with the marks")
    c.add_argument("--show", action="store_true", help="list every passage where they disagree")
    args = ap.parse_args()
    {"sample": cmd_sample, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
