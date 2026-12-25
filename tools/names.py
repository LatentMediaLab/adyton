#!/usr/bin/env python3
"""Find the words that tie a text to one religion (the lists are in corpus/names.toml).

    python tools/names.py FILE.jsonl --field reply   # how many records name a religion, and which words

From another tool (scripts run with python -I do not see their own folder, so add it first):

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from names import named
    named("Lo! Allah is with those who do good.", "en")   # ['Allah']
"""

import argparse
import json
import re
import tomllib
from collections import Counter
from functools import cache
from pathlib import Path

LIST = Path(__file__).resolve().parent.parent / "corpus" / "names.toml"


@cache
def patterns(lang: str) -> list[tuple[str, re.Pattern]]:
    groups = tomllib.loads(LIST.read_text(encoding="utf-8"))[lang]
    cased = set(groups.get("cased", []))
    words = {w for group in groups.values() for w in group}
    out = []
    for w in sorted(words, key=len, reverse=True):
        if lang == "ja":  # a katakana name only as a whole word: ラビ is not in アラビヤ
            kata = all("ァ" <= c <= "ヺ" or c in "ー=＝" for c in w)
            out.append((w, re.compile(rf"(?<![ァ-ヺー]){re.escape(w)}(?![ァ-ヺー])" if kata else re.escape(w))))
        else:  # whole words; case matters only for entries like LORD, and for the cased group (Lot, not lot)
            flags = 0 if w in cased or any(c.isupper() for c in w[1:]) else re.IGNORECASE
            body = re.sub(r"['’]", "['’]", re.escape(w))  # Dhu'l-Qarneyn is also Dhu’l-Qarneyn
            out.append((w, re.compile(rf"(?<![\w'’-]){body}(?![\w-])", flags)))
    return out


def named(text: str, lang: str) -> list[str]:
    """The listed words that occur in text, longest first, each once."""
    found = []
    for w, p in patterns(lang):
        if p.search(text) and not any(w in f for f in found):  # 阿彌陀 is enough, not also 彌陀
            found.append(w)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="a JSONL file")
    ap.add_argument("--field", required=True, help="the text field to check")
    ap.add_argument("--lang-field", default="lang", help="the field holding en or ja (default: %(default)s)")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.file, encoding="utf-8")]
    for lang in ("ja", "en"):
        rs = [r for r in rows if r.get(args.lang_field, r.get("language")) == lang]
        if not rs:
            continue
        hits = [named(r[args.field], lang) for r in rs]
        words = Counter(w for h in hits for w in h)
        print(f"{lang}: {sum(map(bool, hits))} of {len(rs)} name a religion  "
              f"({', '.join(f'{w}×{n}' for w, n in words.most_common(12))})")


if __name__ == "__main__":
    main()
