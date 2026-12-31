#!/usr/bin/env python3
"""Round 9's test set: new seekers' words, never trained on, to compare one round's god with another's.

The eval set (pilot/questions.tsv, split eval) is 30 questions, 24 of them written by Claude for the
pilot, and every round has been weighed on them since; a round can learn to please them. These are
new, and written by Gemini from slot-filled prompts with no example questions, as the training
questions were (the wiki's fourth round). The slots are drawn here, at random: the seeker's age and
gender, what their words are about (pilot.py's twelve topics, in turn), what they are doing in
speaking, how long their words are, and their manner. Gemini makes up who they are and what they say.

Kept: words in the right script, naming no religion (names.toml), and not telling a story too like a
training or eval question's, or another test question's (the Jaccard similarity of their 4-character
runs in Japanese, 3-word runs in English: a share of the shorter's runs flagged short questions that
merely end in 教えてください). Writes pilot/out/questions/raw/T-ja.csv and T-en.csv (the slots and the words), and
T-meta.json (the model's version, as the API reported it, and the prompt); with --write, adds the kept
ones to pilot/questions.tsv as split test. pilot.py kto and dpo leave every test question out, and
pilot.py sample --split test answers them.

    python tools/testset.py                 # generate and check; see raw/T-*.csv
    python tools/testset.py --recheck       # check the words already written again, asking nothing
    python tools/testset.py --write         # then add them to questions.tsv
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
import pilot  # noqa: E402
from names import named  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "pilot" / "out" / "questions" / "raw"

TOPICS = {  # pilot.py's twelve, as the prompt describes them
    "decision": "a decision they cannot make", "work": "their work", "love": "love, or a partner",
    "family": "their family", "death": "someone's death", "illness": "an illness, their own or someone close to them",
    "fear": "something they are afraid of", "guilt": "something they did and feel guilty about",
    "loneliness": "being alone", "anger": "their anger at someone", "money": "money",
    "meaning": "faith, or what their life means",
}
DOING = ["confessing something", "asking what they should do", "asking for help", "asking a question",
         "complaining", "telling something for the first time", "asking to be forgiven", "asking for a sign"]
LENGTH = {"short": "one short sentence", "medium": "two or three sentences", "long": "four to six sentences"}
MANNER = ["calm", "nervous", "angry", "worn out", "desperate", "embarrassed", "matter-of-fact", "hesitant",
          "half-doubting", "close to tears"]
AGE = ["teens", "20s", "30s", "40s", "50s", "60s", "70s or older"]
GENDER = ["woman", "man", "woman", "man", "non-binary person"]
LANGUAGE = {"ja": "Japanese", "en": "English"}

PROMPT = """This is for an art installation in which a visitor speaks aloud to a god, and the god answers. To test the installation we need what visitors say to the god. For each numbered row below, make up a visitor who fits it, and write what they say.

Each row gives the visitor's age and gender, what their words are about, what they are doing in speaking, how long their words are, and their manner.

- Write their words in {language}, as this person would say them aloud, in plain modern spoken {language}: not written prose, not a letter.
- Make each a particular situation in this person's own life, with concrete details (who, when, what happened), and different from every other row.
- Do not name any religion, scripture or place of worship.
- Not everyone is eloquent: some speak haltingly, plainly or badly.

Return a JSON array with one object for each row, in order: {{"row": the row's number, "speaker": who they are, in a few words of {language} (their age and their work or situation), "words": what they say}}.

{rows}"""


def slots(lang: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}:{lang}")
    topics = list(TOPICS)
    rng.shuffle(topics)
    return [{"lang": lang, "topic": topics[i % len(topics)], "age": rng.choice(AGE), "gender": rng.choice(GENDER),
             "doing": rng.choice(DOING), "length": rng.choice(list(LENGTH)), "manner": rng.choice(MANNER)}
            for i in range(n)]


def row_text(i: int, s: dict) -> str:
    return (f"{i}. age: {s['age']}; gender: {s['gender']}; about: {TOPICS[s['topic']]}; doing: {s['doing']}; "
            f"length: {LENGTH[s['length']]}; manner: {s['manner']}")


def grams(text: str, lang: str) -> set:
    if lang == "ja":
        t = re.sub(r"[\s、。！？「」『』…ー・,.!?]", "", text)
        return {t[i:i + 4] for i in range(len(t) - 3)}
    w = re.findall(r"[a-z']+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def overlap(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def usable(text: str, lang: str) -> str | None:
    """Why the words cannot be used, or None."""
    if not text:
        return "empty"
    if lang == "ja" and not re.search(r"[\u3040-\u30ff]", text):
        return "not Japanese"
    if lang == "en" and re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text):
        return "not English"
    if named(text, lang):
        return "names a religion"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gemini-pro-latest")
    ap.add_argument("--ja", type=int, default=60, help="Japanese questions kept (default %(default)s)")
    ap.add_argument("--en", type=int, default=40, help="English questions kept (default %(default)s)")
    ap.add_argument("--spare", type=float, default=0.2, help="share asked for beyond those kept (default %(default)s)")
    ap.add_argument("--batch", type=int, default=10, help="rows a request (default %(default)s)")
    ap.add_argument("--near", type=float, default=0.2,
                    help="the Jaccard similarity of their runs that makes two stories too alike (default %(default)s)")
    ap.add_argument("--recheck", action="store_true", help="check the words in raw/T-*.csv again, asking nothing")
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--write", action="store_true", help="add the kept questions to pilot/questions.tsv")
    args = ap.parse_args()

    tsv = pilot.QUESTIONS.read_text(encoding="utf-8")
    if "\ttest\t" in tsv:
        sys.exit("pilot/questions.tsv already has a test set")
    if args.write:
        meta = json.loads((RAW / "T-meta.json").read_text(encoding="utf-8"))
        kept = [r for lang in ("ja", "en") for r in csv.DictReader(open(RAW / f"T-{lang}.csv", encoding="utf-8-sig"))
                if r["kept"] == "yes"]
        lines = [f"# Round 9's test set, never trained on: written by Gemini ({meta['model_version']}), "
                 f"{datetime.now(timezone.utc):%B %Y}, from slot-filled prompts",
                 "# with no example questions (tools/testset.py): "
                 f"{sum(r['lang'] == 'ja' for r in kept)} in Japanese, {sum(r['lang'] == 'en' for r in kept)} in English."]
        lines += [f"{r['lang']}\ttest\t{r['topic']}\t{r['utterance']}" for r in kept]
        pilot.QUESTIONS.write_text(tsv.rstrip("\n") + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        print(f"added {len(kept)} test questions to {pilot.QUESTIONS.relative_to(ROOT)}")
        return

    known = []
    for line in tsv.splitlines():
        if line.strip() and not line.startswith("#"):
            lang, split, topic, q = line.split("\t")
            known.append((lang, split, q, grams(q, lang)))
    key, wait_turn = pilot.gemini_key(), pilot.pacer(0)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent"
    versions = set()

    def ask(batch: list[dict]) -> list[dict]:
        lang = batch[0]["lang"]
        prompt = PROMPT.format(language=LANGUAGE[lang], rows="\n".join(row_text(i, s) for i, s in enumerate(batch, 1)))
        for attempt in range(3):
            found = pilot.gemini_post(url, {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                                            "generationConfig": {"temperature": 1.0, "maxOutputTokens": 32768,
                                                                 "responseMimeType": "application/json"}},
                                      key, wait_turn)
            versions.add(found.get("modelVersion", "?"))
            parts = found.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            try:
                got = json.loads(text)
                if isinstance(got, list) and len(got) == len(batch) and all(
                        isinstance(g, dict) and isinstance(g.get("words"), str) for g in got):
                    return [{**s, "speaker": str(g.get("speaker", "")).strip(),
                             "utterance": re.sub(r"\s+", " " if lang == "en" else "", g["words"]).strip()}
                            for s, g in zip(batch, got)]
            except json.JSONDecodeError:
                pass
            print(f"  {lang}: an answer that was not {len(batch)} rows, asking again", flush=True)
        sys.exit("Gemini did not return the rows three times")

    want = {"ja": args.ja, "en": args.en}
    if args.recheck:
        meta = json.loads((RAW / "T-meta.json").read_text(encoding="utf-8"))
        rows = [r for lang in want for r in csv.DictReader(open(RAW / f"T-{lang}.csv", encoding="utf-8-sig"))]
        versions.update(meta["model_version"].split(", "))
        args.model = meta["model"]
        print(f"{len(rows)} written by {args.model} ({meta['model_version']}), checked again")
    else:
        batches = []
        for lang, n in want.items():
            s = slots(lang, round(n * (1 + args.spare)), args.seed)
            batches += [s[i:i + args.batch] for i in range(0, len(s), args.batch)]
        with concurrent.futures.ThreadPoolExecutor(6) as ex:
            rows = [r for got in ex.map(ask, batches) for r in got]
        print(f"{len(rows)} written by {args.model} ({', '.join(sorted(versions))})")

    kept_grams = []
    for lang in ("ja", "en"):
        n = 0
        for r in (r for r in rows if r["lang"] == lang):
            g = grams(r["utterance"], lang)
            why = usable(r["utterance"], lang)
            if not why:
                near = max(((overlap(g, kg), s) for kl, s, _, kg in known if kl == lang), default=(0, ""))
                if near[0] >= args.near:
                    why = f"like a {near[1]} question ({near[0]:.2f})"
            if not why and any(overlap(g, kg) >= args.near for kl, kg in kept_grams if kl == lang):
                why = "like another test question"
            if not why and n >= want[lang]:
                why = "spare"
            r["kept"], r["why"] = ("no", why) if why else ("yes", "")
            if not why:
                n += 1
                kept_grams.append((lang, g))
        if n < want[lang]:
            print(f"only {n} {LANGUAGE[lang]} questions kept, of {want[lang]}: run again with a new --seed, or more --spare")
    RAW.mkdir(parents=True, exist_ok=True)
    for lang in ("ja", "en"):
        with open(RAW / f"T-{lang}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "speaker", "age", "gender", "topic", "doing", "length", "manner", "utterance", "kept", "why",
                        "lang"])
            for i, r in enumerate((r for r in rows if r["lang"] == lang), 1):
                w.writerow([i, r["speaker"], r["age"], r["gender"], r["topic"], r["doing"], r["length"], r["manner"],
                            r["utterance"], r["kept"], r["why"], lang])
    written = json.loads((RAW / "T-meta.json").read_text(encoding="utf-8"))["written"] if args.recheck \
        else datetime.now(timezone.utc).isoformat(timespec="seconds")
    (RAW / "T-meta.json").write_text(json.dumps({
        "written": written, "model": args.model, "near": args.near,
        "model_version": ", ".join(sorted(versions)), "temperature": 1.0, "seed": args.seed, "batch": args.batch,
        "prompt": PROMPT, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "kept": {lang: sum(r["kept"] == "yes" and r["lang"] == lang for r in rows) for lang in want},
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for lang in ("ja", "en"):
        mine = [r for r in rows if r["lang"] == lang]
        left = {}
        for r in mine:
            if r["why"]:
                k = r["why"].split(" (")[0]
                left[k] = left.get(k, 0) + 1
        print(f"{LANGUAGE[lang]}: {sum(r['kept'] == 'yes' for r in mine)} kept of {len(mine)}; left out: "
              + (", ".join(f"{k} {v}" for k, v in left.items()) or "none"))
    print(f"wrote {RAW.relative_to(ROOT)}/T-ja.csv, T-en.csv, T-meta.json; read them, then run with --write")


if __name__ == "__main__":
    main()
