#!/usr/bin/env python3
"""Rate a sheet in the browser, one question at a time.

    python tools/rate.py                          # rate pilot/out/sheet.csv
    python tools/rate.py path/to/sheet.csv
    python tools/rate.py --translate MODEL        # first fill in missing English translations

The sheet is a CSV with item, question and reply columns, and one column for each rating, its scale
in its name: "deity-like (1-5)" is rated 1 to 5, "voice (keep/drop)" is one of the words listed.
The page shows each question with its replies side by side, in the sheet's order, so a blind sheet
stays blind (no other column is shown). A column whose words include A and B, such as "better reply
(A/B/both good/both bad)", is a choice between the replies on a screen (A is the first): it is asked
once a screen, and the choice is written to every reply on it. A second turn's conversation so far,
in a history column (JSON chat messages, as pilot.py pick writes it), is shown above its question.
Every rating is written straight back to the sheet, so you can stop and pick up later. Japanese text
is shown with an English translation from
translations.json next to the sheet; --translate writes missing ones with a model: an MLX instruct
model (a path; needs mlx-lm), ollama:NAME for one served by Ollama, or gemini:NAME through the Gemini
API (the key in .env). Round 9 moved to gemini:gemini-flash-latest: on the 279 Japanese replies the
artist had marked, the Decisions API's "makes sense" on its English followed the API's on the Japanese
more closely than on qwen3:14b's (Spearman 0.73 against 0.65), and it wrote [?] in 33, Qwen in 188.
--again redoes the translations another model made.

Keys: 1-5 rate the highlighted row and move on (for keep/drop, 1 is keep and 2 is drop) · ↑ ↓ change
row · ← → previous or next question · 0 clears · n writes a note (Esc to leave it) · t shows or
hides translations · u next unrated

Reading aloud, in the browser's voices on this computer only (none that send the text away): s reads
the highlighted reply, or stops · q reads the question, after the conversation so far · a reads each
new question and reply as you come to it, so you can listen and rate · e reads Japanese from its
English translation · [ ] slower, faster

The server listens on 127.0.0.1 only. Rating needs only the standard library.
"""

import argparse
import csv
import http.server
import json
import os
import re
import socket
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHEET = ROOT / "pilot" / "out" / "sheet.csv"
JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
TRANSLATE = ("Translate this Japanese text into English. It may be archaic, or not make sense in places: "
             "translate it literally, keep its tone, and write [?] where the Japanese itself is unclear. "
             "Write only the translation.\n\n")


def scale(column: str) -> list[str] | None:
    """The values a column takes, from its name: "(1-5)" → 1…5, "(keep/drop)" → keep, drop."""
    if m := re.search(r"\(\s*(\d)\s*-\s*(\d)\s*\)\s*$", column):
        return [str(v) for v in range(int(m[1]), int(m[2]) + 1)] if 1 == int(m[1]) < int(m[2]) else None
    if m := re.search(r"\(([^()/]+(?:/[^()/]+)+)\)\s*$", column):
        values = [v.strip() for v in m[1].split("/")]
        return values if all(values) and len(values) <= 9 else None
    return None


class Sheet:
    """The CSV, read once and rewritten whole on every change (one rating at a time)."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.load()
        self.scales = {c: v for c in self.header if (v := scale(c))}
        self.ratings = list(self.scales)
        self.notes = next((c for c in self.header if c.strip().lower() == "notes"), None)
        missing = {"item", "question", "reply"} - set(self.header)
        if missing or not self.ratings:
            sys.exit(f"{path}: needs item, question and reply columns and at least one rating column, "
                     "its scale in its name: '(1-5)' or '(keep/drop)'")

    def load(self):
        with open(self.path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.header, self.rows = list(reader.fieldnames or []), list(reader)
        self.mtime = os.stat(self.path).st_mtime_ns

    def set(self, item: str, field: str, value: str):
        with self.lock:
            if os.stat(self.path).st_mtime_ns != self.mtime:
                self.load()  # changed in another program: apply this one cell to the newer file
            row = next((r for r in self.rows if r["item"] == item), None)
            if row is None:
                raise ValueError(f"no item {item}")
            row[field] = value
            tmp = self.path.with_name(self.path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.header)
                w.writeheader()
                w.writerows(self.rows)
            os.replace(tmp, self.path)
            self.mtime = os.stat(self.path).st_mtime_ns


def history(row: dict) -> list[dict]:
    """A second turn's conversation before its question: [{"role", "content"}, …], or [] (none, or unreadable)."""
    try:
        h = json.loads(row.get("history") or "[]")
    except json.JSONDecodeError:
        return []
    return [m for m in h if isinstance(m, dict) and isinstance(m.get("content"), str)] if isinstance(h, list) else []


def texts(row: dict) -> list[str]:
    """Every text a row shows: its conversation so far, question and reply."""
    return [*(m["content"] for m in history(row)), row["question"], row["reply"]]


def translations_path(sheet: Path) -> Path:
    return sheet.with_name("translations.json")


def load_translations(sheet: Path) -> dict:
    p = translations_path(sheet)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


OLLAMA = "http://127.0.0.1:11434"


def ollama_chat(model: str, messages: list[dict], max_tokens: int = 400, **extra) -> dict:
    """One reply from a model served by Ollama on this machine (no thinking unless asked)."""
    body = {"model": model, "messages": messages, "stream": False, "think": False,
            "options": {"num_predict": max_tokens, "temperature": 0}, **extra}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def translator(model: str):
    """A function from Japanese to English, and the name to credit for it. gemini:MODEL is called
    through the Gemini API (the key from .env, as tools/pilot.py reads it), several at a time; the
    model's version, as the API reports it, is kept with each translation."""
    if model.startswith("gemini:"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pilot  # noqa: E402  (the key, and retries when busy)
        name, key, wait_turn = model.split(":", 1)[1], pilot.gemini_key(), pilot.pacer(0)

        def ask(text: str) -> str:
            found = pilot.gemini_post(f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent",
                                      {"contents": [{"role": "user", "parts": [{"text": TRANSLATE + text}]}],
                                       "generationConfig": {"temperature": 0.0}}, key, wait_turn)
            ask.version = found.get("modelVersion", name)
            parts = found.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            return "".join(x.get("text", "") for x in parts if not x.get("thought")).strip()
        ask.workers = 8
        return ask, name
    if model.startswith("ollama:"):
        name = model.split(":", 1)[1]
        return (lambda text: ollama_chat(name, [{"role": "user", "content": TRANSLATE + text}])
                ["message"]["content"].strip()), name
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    path = Path(model).expanduser()
    llm, tok = load(str(path))

    def run(text: str) -> str:
        prompt = tok.apply_chat_template([{"role": "user", "content": TRANSLATE + text}], tokenize=False,
                                         add_generation_prompt=True)
        if "<|channel|>" in prompt or "<|start|>" in prompt:  # llm-jp-4's Harmony format: answer directly
            prompt += "<|channel|>final<|message|>"
        out = generate(llm, tok, prompt, max_tokens=400, sampler=make_sampler(temp=0.0), verbose=False)
        return re.split(r"<\|(?:return|end)\|>", out)[0].strip()
    return run, path.name


def translate(sheet: Sheet, model: str, again: bool = False):
    """Write an English translation for every Japanese question and reply that lacks one (with again,
    also every one another model made)."""
    done = load_translations(sheet.path)
    name = model.split(":", 1)[1] if ":" in model and not Path(model).expanduser().exists() else Path(model).name
    mine = f"{name} (machine)"
    todo = list(dict.fromkeys(t for r in sheet.rows for t in texts(r) if JAPANESE.search(t)
                              and (t not in done or again and done[t].get("by") != mine)))
    if not todo:
        print("every Japanese text already has a translation" + (f" by {name}" if again else ""))
        return
    run, name = translator(model)

    def attempt(text: str):
        try:  # one text the model cannot take (Ollama has refused a long loop) is left untranslated
            return run(text), None
        except Exception as e:
            return None, e
    workers = getattr(run, "workers", 1)
    if workers > 1:
        import concurrent.futures
        pool = concurrent.futures.ThreadPoolExecutor(workers)
        results = pool.map(attempt, todo)
    else:
        results = map(attempt, todo)
    failed = 0
    for i, (text, (en, e)) in enumerate(zip(todo, results), 1):
        if e is not None:
            failed += 1
            print(f"{i}/{len(todo)}  {text[:30]} → not translated: {type(e).__name__}: {e}", flush=True)
            continue
        done[text] = {"en": en, "by": f"{name} (machine)", **({"version": run.version} if hasattr(run, "version") else {})}
        translations_path(sheet.path).write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n",
                                                 encoding="utf-8")
        print(f"{i}/{len(todo)}  {text[:30]} → {done[text]['en'][:60]}", flush=True)
    if failed:
        print(f"{failed} left untranslated: run again to retry them")


def serve(sheet: Sheet, port: int, open_browser: bool):
    page = PAGE.replace("__TITLE__", sheet.path.name)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self) -> bool:  # refuse other hosts (DNS rebinding) and cross-site posts
            return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def reply(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code: int, data):
            self.reply(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if not self.local():
                return self.send_json(403, {"error": "local only"})
            if self.path == "/":
                return self.reply(200, page.encode(), "text/html; charset=utf-8")
            if self.path == "/data":
                trans = load_translations(sheet.path)
                with sheet.lock:
                    rows = [{"item": r["item"], "question": r["question"], "reply": r["reply"],
                             "history": history(r),
                             "ratings": {c: (r.get(c) or "").strip() for c in sheet.ratings},
                             "notes": (r.get(sheet.notes) or "") if sheet.notes else None} for r in sheet.rows]
                    shown = {t for r in sheet.rows for t in texts(r)}
                return self.send_json(200, {"name": str(sheet.path), "ratings": sheet.ratings,
                                            "scales": sheet.scales,
                                            "notes": bool(sheet.notes), "rows": rows,
                                            "translations": {t: v for t, v in trans.items() if t in shown}})
            self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self.local() or self.path != "/save" or self.headers.get("X-Rate") != "1":
                return self.send_json(403, {"error": "refused"})
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                item, field, value = str(data["item"]), data["field"], str(data["value"])
                if field in sheet.ratings:
                    if value not in ("", *sheet.scales[field]):
                        raise ValueError(f"{field} is one of {', '.join(sheet.scales[field])}, or empty")
                elif field != sheet.notes or sheet.notes is None:
                    raise ValueError(f"unknown column {field}")
                sheet.set(item, field, value.strip())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)})
            except OSError as e:
                return self.send_json(500, {"error": f"could not write the sheet: {e}"})
            self.send_json(200, {"ok": True})

    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:  # taken: let the system pick a free port
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"rating {sheet.path}\nopen {url}  (Ctrl+C to stop; every rating is already saved)", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rating · __TITLE__</title>
<style>
  :root { --ink: #1d1d1f; --soft: #6e6e73; --line: #d9d9de; --bg: #f5f5f2; --card: #fff;
          --accent: #8a5a00; --accent-bg: #fff4dc; --done: #2f7d4f; }
  @media (prefers-color-scheme: dark) {
    :root { --ink: #ececec; --soft: #a0a0a5; --line: #3a3a3e; --bg: #18181a; --card: #232326;
            --accent: #f0b54a; --accent-bg: #3a2f17; --done: #5cc285; } }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.6 -apple-system, "Hiragino Sans", "Helvetica Neue", sans-serif; }
  header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
           padding: 10px 24px; display: flex; gap: 20px; align-items: center; flex-wrap: wrap; }
  header b { font-weight: 600; }
  .bar { flex: 1; min-width: 120px; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
  .bar i { display: block; height: 100%; background: var(--done); width: 0; transition: width .2s; }
  #status { color: var(--soft); font-size: 13px; min-width: 70px; }
  #status.error { color: #c0392b; font-weight: 600; }
  main { max-width: 1180px; margin: 0 auto; padding: 20px 24px 60px; }
  .question { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; }
  .label { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--soft); }
  .ja { font-size: 18px; white-space: pre-wrap; }
  .reply .ja, .earlier .god .ja { font-family: "Hiragino Mincho ProN", "Yu Mincho", serif; font-size: 19px; }
  .earlier { border-bottom: 1px dashed var(--line); padding-bottom: 10px; margin-bottom: 12px; }
  .earlier > div + div { margin-top: 8px; }
  .en { color: var(--soft); white-space: pre-wrap; margin-top: 6px; font-size: 15px; }
  .en::before { content: "EN  "; font-size: 11px; letter-spacing: .08em; }
  .hide-en .en { display: none; }
  .replies { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 16px; }
  .reply { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px;
           display: flex; flex-direction: column; gap: 10px; }
  .reply.rated { border-color: var(--done); }
  .choice { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; margin-top: 16px; }
  .choice.rated { border-color: var(--done); }
  .text { flex: 1; }
  .row { display: flex; align-items: center; gap: 10px; padding: 6px 8px; border-radius: 8px;
         border: 2px solid transparent; cursor: pointer; }
  .row.active { border-color: var(--accent); background: var(--accent-bg); }
  .row .name { flex: 1; font-size: 14px; }
  .row .name small { display: block; color: var(--soft); font-size: 12px; line-height: 1.3; }
  .row button { min-width: 36px; padding: 0 10px; height: 36px; border-radius: 8px; border: 1px solid var(--line); background: var(--card);
                color: var(--ink); font: inherit; font-weight: 600; cursor: pointer; }
  .row button.on { background: var(--accent); border-color: var(--accent); color: var(--card); }
  textarea { width: 100%; min-height: 38px; resize: vertical; font: inherit; font-size: 14px; color: var(--ink);
             background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; }
  nav { display: flex; justify-content: space-between; align-items: center; margin-top: 18px; color: var(--soft); font-size: 14px; }
  nav button { font: inherit; padding: 6px 14px; border-radius: 8px; border: 1px solid var(--line);
               background: var(--card); color: var(--ink); cursor: pointer; }
  .keys { color: var(--soft); font-size: 13px; margin-top: 28px; line-height: 2.2; display: flex; flex-wrap: wrap; gap: 4px 22px; }
  kbd { font: 12px ui-monospace, Menlo, monospace; border: 1px solid var(--line); border-bottom-width: 2px;
        border-radius: 4px; padding: 1px 6px; background: var(--card); }
  .done { text-align: center; padding: 40px; }
</style>
</head>
<body>
<header>
  <b>Rating</b><span id="file" style="color:var(--soft);font-size:13px"></span>
  <div class="bar"><i id="bar"></i></div><span id="count"></span><span id="status"></span>
</header>
<main id="main">Loading…</main>
<script>
"use strict";
const HINTS = {  // what the ends of each scale mean, matched on the column's name
  "deity": ["a person or an assistant talking", "a god speaking"],
  "answer": ["ignores what I asked", "speaks to my situation directly"],
  "voice": ["a god speaking as I, or to the seeker, or no one in particular",
            "God in the third person, a prayer to a god, or someone on their own devotion"],
  "train": ["the god answers me, in its own voice", "anything wrong (say what in a note)"],
  // the artist's three questions (round 5), as YESNO in tools/pilot.py defines them
  "makes sense": ["I can follow what it means", "garbled, broken or meaningless"],
  "issue": ["it takes up what I brought and says something definite", "non-committal, or about something else"],
  "normal advice": ["what a friend, a counsellor or a self-help book would say", "something only a god would say"],
};
let D, groups = [], g = 0, cursor = 0, showEn = localStorage.getItem("rate-en") !== "0";

// Reading aloud: the browser's voices that run on this computer (localService), never a network one
const JA = /[\u3040-\u30ff\u3400-\u9fff]/;
const canSpeak = "speechSynthesis" in window;
let voices = [], autoRead = localStorage.getItem("rate-read") === "1", readEn = localStorage.getItem("rate-read-en") === "1",
    speed = +localStorage.getItem("rate-speed") || 1, spokenScreen = -1, spokenItem = null;
if (canSpeak) {
  const load = () => { voices = speechSynthesis.getVoices().filter(v => v.localService); };
  load(); speechSynthesis.addEventListener("voiceschanged", load);
}
function voiceFor(lang) {  // a plain voice of the language: the better-known ones, enhanced or premium first
  const known = lang === "ja" ? ["Kyoko", "O-ren", "Otoya", "Hattori"] : ["Samantha", "Ava", "Daniel", "Karen", "Moira", "Alex", "Tom"];
  const score = v => (/premium/i.test(v.name) ? 4 : /enhanced/i.test(v.name) ? 3 : 0) + (known.some(k => v.name.startsWith(k)) ? 2 : 0);
  return voices.filter(v => v.lang.replace("_", "-").toLowerCase().startsWith(lang)).sort((a, b) => score(b) - score(a))[0] || null;
}
let speaking = 0;
function speak(texts) {  // read texts in turn, a sentence an utterance (long ones can be cut short)
  if (!canSpeak) return status("this browser cannot read aloud", true);
  speechSynthesis.cancel();
  const mine = ++speaking;
  setTimeout(() => {  // Chromium may drop an utterance queued straight after cancel
    if (mine !== speaking) return;  // something newer was asked for meanwhile
    for (const text of texts) {
      let say = text, lang = JA.test(text) ? "ja" : "en";
      if (lang === "ja" && readEn && D.translations[text]) { say = D.translations[text].en; lang = "en"; }
      const voice = voiceFor(lang);
      if (!voice) {
        status(`no ${lang === "ja" ? "Japanese" : "English"} voice in this browser (Brave's Shields can hide them: try Safari)`, true);
        continue;
      }
      for (const s of say.match(/[^。！？!?.\n]+[。！？!?.」』"”]*/g) || []) {
        if (!s.trim()) continue;
        const u = new SpeechSynthesisUtterance(s.trim());
        u.voice = voice; u.lang = voice.lang; u.rate = speed;
        speechSynthesis.speak(u);
      }
    }
  }, 60);
}
const questionTexts = gr => [...gr[0].history.map(m => m.content), gr[0].question];
function readAloud() {  // with auto-read on: a new screen's question, then each reply as it is highlighted
  if (!autoRead || !canSpeak || (navigator.userActivation && !navigator.userActivation.hasBeenActive)) return;
  const r = slots()[cursor][0];
  if (spokenScreen === g && spokenItem === r.item) return;
  speak(spokenScreen === g ? [r.reply] : [...questionTexts(groups[g]), r.reply]);
  spokenScreen = g; spokenItem = r.item;
}

const $ = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "class" ? el.className = v : el.setAttribute(k, v);
  for (const kid of kids) el.append(kid);
  return el;
};
// a column whose words include A and B is a choice between a screen's replies: asked once, on its first
const isChoice = c => D.scales[c].includes("A") && D.scales[c].includes("B");
const slots = () => groups[g].flatMap((r, i) => D.ratings.filter(c => i === 0 || !isChoice(c)).map(c => [r, c]));
const rowDone = r => D.ratings.every(c => r.ratings[c]);
const groupDone = gr => gr.every(rowDone);

function status(text, error = false) {
  const s = document.getElementById("status");
  s.textContent = text; s.className = error ? "error" : "";
}

async function save(r, field, value) {
  status("saving…");
  try {
    const res = await fetch("/save", { method: "POST", headers: { "Content-Type": "application/json", "X-Rate": "1" },
                                       body: JSON.stringify({ item: r.item, field, value }) });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || res.status);
    status("saved");
  } catch (e) { status("NOT SAVED: " + e.message, true); }
}

function textBlock(text) {
  const box = $("div", { class: "text" }, $("div", { class: "ja" }, text));
  const t = D.translations[text];
  if (t) box.append($("div", { class: "en", title: "translated by " + t.by }, t.en));
  else if (/[\u3040-\u30ff\u3400-\u9fff]/.test(text)) box.append($("div", { class: "en" }, "(no translation yet: run tools/rate.py --translate MODEL)"));
  return box;
}

function render() {
  const main = document.getElementById("main");
  main.className = showEn ? "" : "hide-en";
  main.replaceChildren();
  const rated = D.rows.filter(rowDone).length;
  document.getElementById("bar").style.width = (100 * rated / D.rows.length) + "%";
  document.getElementById("count").textContent = `${rated} / ${D.rows.length} rated · question ${g + 1} of ${groups.length}`;
  const gr = groups[g], active = slots()[cursor];
  const question = $("div", { class: "question" });
  if (gr[0].history.length) {  // a second turn: the conversation so far, then what the seeker says next
    const earlier = $("div", { class: "earlier" }, $("div", { class: "label" }, "Earlier in the conversation"));
    for (const m of gr[0].history) {
      const god = m.role === "assistant";
      earlier.append($("div", { class: god ? "god" : "seeker" },
                       $("div", { class: "label" }, god ? "The god" : "The seeker"), textBlock(m.content)));
    }
    question.append(earlier, $("div", { class: "label" }, "Then the seeker says"));
  } else question.append($("div", { class: "label" }, "Question"));
  question.append(textBlock(gr[0].question));
  main.append(question);
  const replies = $("div", { class: "replies" });
  gr.forEach((r, i) => {
    const card = $("div", { class: "reply" + (rowDone(r) ? " rated" : "") },
                   $("div", { class: "label" }, `Reply ${"ABCDEFGH"[i]} · item ${r.item}`), textBlock(r.reply));
    for (const c of D.ratings.filter(c => !isChoice(c))) {
      const key = Object.keys(HINTS).find(k => c.toLowerCase().includes(k));
      const vals = D.scales[c];
      const name = $("div", { class: "name" }, c.replace(/\s*\([^()]*\)\s*$/, ""));
      if (key) name.append($("small", {}, `${vals[0]} = ${HINTS[key][0]} · ${vals[vals.length - 1]} = ${HINTS[key][1]}`));
      const row = $("div", { class: "row" + (active[0] === r && active[1] === c ? " active" : "") }, name);
      row.onclick = () => { cursor = slots().findIndex(s => s[0] === r && s[1] === c); render(); };
      vals.forEach((v, i) => {
        const b = $("button", { class: r.ratings[c] === v ? "on" : "", title: `key ${i + 1}` }, v);
        b.onclick = e => { e.stopPropagation(); cursor = slots().findIndex(s => s[0] === r && s[1] === c); rate(v); };
        row.append(b);
      });
      card.append(row);
    }
    if (D.notes) {
      const ta = $("textarea", { placeholder: "notes (n)", "data-item": r.item });
      ta.value = r.notes || "";
      ta.onchange = () => { r.notes = ta.value; save(r, "notes", ta.value); };
      ta.onkeydown = e => { if (e.key === "Escape") ta.blur(); };
      card.append(ta);
    }
    replies.append(card);
  });
  main.append(replies);
  for (const c of D.ratings.filter(isChoice)) {  // a choice between the replies, once for the screen
    const r = gr[0], vals = D.scales[c];
    const name = $("div", { class: "name" }, c.replace(/\s*\([^()]*\)\s*$/, ""),
                   $("small", {}, "A and B are the replies above, left to right"));
    const row = $("div", { class: "row" + (active[0] === r && active[1] === c ? " active" : "") }, name);
    row.onclick = () => { cursor = slots().findIndex(s => s[0] === r && s[1] === c); render(); };
    vals.forEach((v, i) => {
      const b = $("button", { class: r.ratings[c] === v ? "on" : "", title: `key ${i + 1}` }, v);
      b.onclick = e => { e.stopPropagation(); cursor = slots().findIndex(s => s[0] === r && s[1] === c); rate(v); };
      row.append(b);
    });
    main.append($("div", { class: "choice" + (r.ratings[c] ? " rated" : "") }, row));
  }
  const prev = $("button", {}, "← previous"), next = $("button", {}, "next →");
  prev.onclick = () => go(g - 1); next.onclick = () => go(g + 1);
  main.append($("nav", {}, prev, $("span", {}, groupDone(gr) ? "✓ rated" : ""), next));
  if (rated === D.rows.length)
    main.append($("div", { class: "done" }, $("b", {}, "All replies rated."), $("div", {}, `The ratings are saved in ${D.name}.`)));
  const hint = (keys, what) => $("span", {}, ...keys.map(k => $("kbd", {}, k)), " " + what);
  const most = Math.max(...D.ratings.map(c => D.scales[c].length));
  main.append($("div", { class: "keys" }, $("span", {}, $("kbd", {}, "1"), "–", $("kbd", {}, String(most)), " rate and move on"), hint(["↑", "↓"], "row"),
    hint(["←", "→"], "question"), hint(["0"], "clear"), hint(["n"], "note"),
    hint(["t"], "translation " + (showEn ? "on" : "off")), hint(["u"], "next unrated")));
  if (canSpeak)
    main.append($("div", { class: "keys" }, hint(["s"], "read the reply, or stop"), hint(["q"], "read the question"),
      hint(["a"], "read as I go " + (autoRead ? "on" : "off")), hint(["e"], "read Japanese in English " + (readEn ? "on" : "off")),
      hint(["[", "]"], `speed ${speed.toFixed(1)}×`)));
  readAloud();
}

function go(i) {
  g = Math.max(0, Math.min(groups.length - 1, i));
  const s = slots(), first = s.findIndex(([r, c]) => !r.ratings[c]);
  cursor = first < 0 ? 0 : first;
  render(); window.scrollTo(0, 0);
}

function nextUnrated() {
  for (let k = 1; k <= groups.length; k++) {
    const i = (g + k) % groups.length;
    if (!groupDone(groups[i])) return go(i);
  }
  render();
}

function rate(value) {
  const [r, c] = slots()[cursor];
  for (const x of isChoice(c) ? groups[g] : [r]) {  // a choice is written to every reply on the screen
    x.ratings[c] = value;
    save(x, c, value);
  }
  const last = cursor === slots().length - 1;
  if (value && !last) cursor++;
  render();
  if (value && last && groupDone(groups[g])) setTimeout(nextUnrated, 250);  // show the choice, then move on
}

document.addEventListener("keydown", e => {
  if (!D || e.target.tagName === "TEXTAREA" || e.metaKey || e.ctrlKey || e.altKey) return;
  const n = slots().length;
  if (/^[1-9]$/.test(e.key)) { const vals = D.scales[slots()[cursor][1]]; if (+e.key <= vals.length) rate(vals[+e.key - 1]); }
  else if (e.key === "0" || e.key === "Backspace") rate("");
  else if (e.key === "ArrowDown" || e.key === "j") { cursor = Math.min(n - 1, cursor + 1); render(); }
  else if (e.key === "ArrowUp" || e.key === "k") { cursor = Math.max(0, cursor - 1); render(); }
  else if (e.key === "ArrowRight") go(g + 1);
  else if (e.key === "ArrowLeft") go(g - 1);
  else if (e.key === "u") nextUnrated();
  else if (e.key === "t") { showEn = !showEn; localStorage.setItem("rate-en", showEn ? "1" : "0"); render(); }
  else if (e.key === "s" && canSpeak) {
    if (speechSynthesis.speaking) { speaking++; speechSynthesis.cancel(); } else speak([slots()[cursor][0].reply]);
  } else if (e.key === "q" && canSpeak) speak(questionTexts(groups[g]));
  else if (e.key === "a" && canSpeak) {
    autoRead = !autoRead; localStorage.setItem("rate-read", autoRead ? "1" : "0");
    if (autoRead) spokenScreen = -1; else { speaking++; speechSynthesis.cancel(); }
    render();
  } else if (e.key === "e" && canSpeak) { readEn = !readEn; localStorage.setItem("rate-read-en", readEn ? "1" : "0"); render(); }
  else if ((e.key === "[" || e.key === "]") && canSpeak) {
    speed = Math.round(Math.min(2, Math.max(0.5, speed + (e.key === "]" ? 0.1 : -0.1))) * 10) / 10;
    localStorage.setItem("rate-speed", String(speed)); render();
  }
  else if (e.key === "n" && D.notes) {
    const ta = document.querySelector(`textarea[data-item="${slots()[cursor][0].item}"]`);
    if (ta) { ta.focus(); e.preventDefault(); }
  } else return;
  e.preventDefault();
});

fetch("/data").then(r => r.json()).then(data => {
  D = data;
  const file = document.getElementById("file");
  file.textContent = D.name.split("/").slice(-3).join("/"); file.title = D.name;
  // consecutive replies to the same question, after the same conversation, form one screen
  const same = (a, b) => a.question === b.question && JSON.stringify(a.history) === JSON.stringify(b.history);
  for (const r of D.rows) {
    const last = groups[groups.length - 1];
    if (last && same(last[0], r)) last.push(r); else groups.push([r]);
  }
  const first = groups.findIndex(gr => !groupDone(gr));
  go(first < 0 ? 0 : first);
}).catch(e => { document.getElementById("main").textContent = "Could not load the sheet: " + e; });
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", nargs="?", default=str(DEFAULT_SHEET), help="the CSV to rate (default: %(default)s)")
    ap.add_argument("--translate", metavar="MODEL",
                    help="write missing English translations with this model (an MLX path, ollama:NAME, or "
                         "gemini:NAME through the Gemini API), then stop")
    ap.add_argument("--again", action="store_true", help="with --translate: also redo those another model made")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="print the address instead of opening it")
    args = ap.parse_args()
    path = Path(args.sheet).expanduser().resolve()
    if not path.exists():
        sys.exit(f"no sheet at {path}")
    sheet = Sheet(path)
    if args.translate:
        translate(sheet, args.translate, args.again)
    else:
        serve(sheet, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
