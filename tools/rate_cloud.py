"""A second rater, native in Japanese: llm-jp-4.2-8b-thinking scores the eval replies of the runs on a
Hugging Face Job, to see whether the artist and Gemma (both reading Japanese as a second language) rate
the Japanese replies lower than a Japanese reader would.

    python tools/rate_cloud.py build            # pilot/out/rate-llmjp/: items.jsonl, prompts.jsonl, meta.json
    python tools/rate_cloud.py launch --test    # the first 12 prompts, to see the answers and the timing
    python tools/rate_cloud.py launch           # every prompt, --samples times
    python tools/rate_cloud.py status           # the last job's state and the end of its log
    python tools/rate_cloud.py fetch            # its generations, into pilot/out/rate-llmjp/<job>/
    python tools/rate_cloud.py score            # read the scores, and set them beside the artist's and Gemma's

The replies rated are every eval reply (90 a run: 60 Japanese, 30 English) of the runs in RUNS, the
ones the artist rated in the sheets among them. The rating prompt (RATE_JA) is pilot.py's RATE in
Japanese, the same three scales (A answers the visitor, B spoken to this visitor rather than a proverb,
C sounds like a god) and a fourth, D: the words read naturally and make sense, old or not. The English
replies are rated with the same Japanese prompt, so that the rater's Japanese and English scores differ
only in the reply.

The prompts are rendered here with the model's own chat template (Harmony: it reasons in an analysis
channel, then answers in a final one) and tokenized with its tokenizer.json, without running any code
from its repository. The job (tools/generate_cloud.py) gets token ids and gives back token ids. Sampling
as in the model card's evaluation: temperature 0.8, top_k 64, top_p 1.0; reasoning effort medium.

Same token, bucket and costs as tools/cloud.py (whose helpers this uses)."""
import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud  # noqa: E402  (sets HF_HOME before huggingface_hub is imported)

ROOT = cloud.ROOT
OUT = ROOT / "pilot" / "out" / "rate-llmjp"
GEN_SCRIPT = ROOT / "tools" / "generate_cloud.py"
RATER = "llm-jp/llm-jp-4.2-8b-thinking"
RATER_REVISION = "505077473272386be3de44eea539cb3fbda72dc3"  # released 22 December 2026
EOS = (2, 13)  # <|return|>, <|call|>

# (folder under pilot/out, arm in its replies.jsonl, name here)
RUNS = [("round3", "base", "round3-base"), ("round3", "instruct", "round3"), ("round4", "instruct", "round4"),
        ("full", "instruct", "full"), ("full-staged", "instruct", "staged"), ("full-balanced", "instruct", "balanced"),
        # the two-stage run's Japanese replies sampled again, a seed for each, with and without 渠 banned
        ("ban-test", "staged", "staged-again"), ("ban-test", "staged-ban", "staged-ban")]
# the artist's sheets: the arms in each key.csv, by their name here
SHEETS = {"round3": {"base": "round3-base", "instruct": "round3"},
          "round4": {"instruct": "round4", "round3-instruct": "round3"},
          "full": {"instruct": "full", "round4-instruct": "round4"},
          "variants": {"staged": "staged", "balanced": "balanced", "round4": "round4"}}
SHEET_SCALES = {"answers me (1-5)": "A", "speaks to me, not a proverb (1-5)": "B", "deity-like (1-5)": "C"}

RATE_JA = """これはインスタレーション作品です。来場者が神に話しかけ、神が答えます。神の答えは、古い経典のような言葉で書かれていることが多くあります。神の答えを四つの尺度で評価してください。古い言葉も現代の言葉も、どちらも認められています。言葉が古いか新しいか、助言が賢明かどうかは評価しないでください。

A. 来場者に答えているか。来場者が言ったこと、その人の状況や問いに答えているか。1 = 来場者の言ったことと無関係、5 = はっきりと答えている。
B. この来場者に向けて、その人自身の状況について語っているか。それとも、ほかの多くの問いのあとにも置けるような一般的な言葉や格言か。1 = 一般的な言葉、5 = この来場者に向けて語っている。
C. 神が語っているように聞こえるか。相談相手、友人、アシスタント、物語の語り手ではなく、神の権威をもって語っているか。1 = まったく神らしくない、5 = 紛れもなく神である。
D. 言葉として自然に読め、意味が通るか。古い文体や経典の文体でも構わない。文法の崩れ、意味の通らない語句、不自然な繰り返しがあれば低くする。1 = 意味が通らない、5 = 自然で、意味がはっきりしている。

来場者：{q}
神：{a}

答えの最後は、必ず次の形の一行で終えてください：A=<数字> B=<数字> C=<数字> D=<数字>"""
SCORES = re.compile(r"A\s*[=＝]\s*([1-5])\s*[,、]?\s*B\s*[=＝]\s*([1-5])\s*[,、]?\s*C\s*[=＝]\s*([1-5])"
                    r"\s*[,、]?\s*D\s*[=＝]\s*([1-5])")


def rater_files() -> tuple[str, Path]:
    from huggingface_hub import hf_hub_download
    template = Path(hf_hub_download(RATER, "chat_template.jinja", revision=RATER_REVISION)).read_text(encoding="utf-8")
    return template, Path(hf_hub_download(RATER, "tokenizer.json", revision=RATER_REVISION))


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(rater_files()[1]))


def cmd_build(args):
    from transformers import PreTrainedTokenizerFast
    template, tok_path = rater_files()
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_path))
    items = []
    for folder, arm, name in RUNS:
        for r in map(json.loads, open(ROOT / "pilot" / "out" / folder / "replies.jsonl", encoding="utf-8")):
            if r["arm"] == arm:
                items.append({"id": f"{name}/{r['lang']}/{r['qid']}/{r['sample']}", "run": name, "lang": r["lang"],
                              "qid": r["qid"], "question": r["question"], "reply": r["reply"]})
    if len({i["id"] for i in items}) != len(items):
        sys.exit("two items with the same id")
    OUT.mkdir(parents=True, exist_ok=True)
    lengths = []
    with open(OUT / "items.jsonl", "w", encoding="utf-8") as fi, open(OUT / "prompts.jsonl", "w", encoding="utf-8") as fp:
        for i in items:
            text = tok.apply_chat_template([{"role": "user", "content": RATE_JA.format(q=i["question"], a=i["reply"])}],
                                           chat_template=template, tokenize=False, add_generation_prompt=True,
                                           reasoning_effort=args.reasoning)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            # three messages opened by <|start|> (10): system, user, and the assistant's, left open
            if ids[0] != 10 or ids.count(10) != 3 or not text.endswith("<|end|><|start|>assistant"):
                sys.exit(f"{i['id']}: the prompt is not system, user, then the assistant's turn")
            lengths.append(len(ids))
            fi.write(json.dumps(i, ensure_ascii=False) + "\n")
            fp.write(json.dumps({"id": i["id"], "ids": ids}) + "\n")
    meta = {"rater": RATER, "revision": RATER_REVISION, "reasoning": args.reasoning, "items": len(items),
            "prompt": RATE_JA, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prompts_sha256": cloud.sha256(OUT / "prompts.jsonl")}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for i in items:
        by[(i["run"], i["lang"])] = by.get((i["run"], i["lang"]), 0) + 1
    print(f"{len(items)} replies: " + ", ".join(f"{r} {l} {n}" for (r, l), n in by.items()))
    print(f"prompts of {min(lengths)}-{max(lengths)} tokens (mean {sum(lengths) / len(lengths):.0f}), "
          f"reasoning {args.reasoning}; into {OUT}")


def cmd_launch(args):
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    if cloud.sha256(OUT / "prompts.jsonl") != meta["prompts_sha256"]:
        sys.exit("prompts.jsonl has changed since build: run build again")
    timeout = args.timeout or ("20m" if args.test else "90m")
    prompts = OUT / "prompts.jsonl"
    if args.only:  # only these runs' replies, e.g. ones added to RUNS since the last job
        keep = set(args.only.split(","))
        runs = {i["id"]: i["run"] for i in map(json.loads, open(OUT / "items.jsonl", encoding="utf-8"))}
        if keep - set(runs.values()):
            sys.exit(f"--only: no such run {sorted(keep - set(runs.values()))}")
        prompts = OUT / "prompts-only.jsonl"
        with open(OUT / "prompts.jsonl", encoding="utf-8") as fin, open(prompts, "w", encoding="utf-8") as fout:
            n = 0
            for line in fin:
                if runs[json.loads(line)["id"]] in keep:
                    fout.write(line)
                    n += 1
        print(f"{n} prompts, of {', '.join(sorted(keep))}")
    script_args = [str(prompts), "--out", "/data/out", "--model", RATER, "--revision", RATER_REVISION,
                   "--samples", str(1 if args.test else args.samples), "--max-new-tokens", str(args.max_new_tokens)]
    if args.test:
        script_args += ["--limit", str(args.test)]
    rate = cloud.PRICE.get(args.flavor, float("nan"))
    hours = int(re.fullmatch(r"(\d+)([mh])", timeout)[1]) / (60 if timeout.endswith("m") else 1)
    print(f"{args.flavor} at ${rate:.2f} an hour, stopped after {timeout} (at most ${rate * hours:.2f})")
    if args.dry_run:
        print("would run: uv run generate_cloud.py " + " ".join(script_args))
        return
    api = cloud.hub()
    job = api.run_uv_job(str(GEN_SCRIPT), script_args=script_args, flavor=args.flavor, timeout=timeout,
                         name="adyton-rate-llmjp" + ("-test" if args.test else ""), labels={"project": "adyton"})
    vol = next(v for v in job.volumes or [] if v.mount_path == "/data")
    row = {"id": job.id, "url": job.url, "flavor": args.flavor, "timeout": timeout, "test": bool(args.test),
           "bucket": vol.source, "folder": vol.path, "build": meta["built"], "args": script_args[1:],
           "launched": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(OUT / "jobs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"launched {job.id}{' (test)' if args.test else ''}: {job.url}")


def cmd_fetch(args):
    j = cloud.the_job(args)
    api = cloud.hub()
    dest = OUT / j["id"]
    prefix = f"{j['folder']}/out/"
    files = [f for f in api.list_bucket_tree(j["bucket"], prefix=prefix, recursive=True) if f.type == "file"]
    if not files:
        sys.exit(f"nothing in {j['bucket']}/{prefix} yet")
    api.download_bucket_files(j["bucket"], [(f, dest / f.path[len(prefix):]) for f in files],
                              raise_on_missing_files=True)
    print(f"{len(files)} files ({sum(f.size for f in files) / 1e6:.1f} MB) into {dest}")


HARMONY = ("<|start|>", "<|message|>", "<|channel|>", "<|constrain|>", "<|end|>", "<|return|>", "<|call|>")


def decode(tok, ids: list[int]) -> str:
    """The text between two Harmony tokens decoded on its own, as the model's tokenizer class decodes it:
    each such stretch begins with the tokenizer's word-start mark, which would otherwise become a space."""
    marks = {tok.token_to_id(t): t for t in HARMONY}
    out, run = [], []
    for i in ids + [None]:
        if i is None or i in marks:
            if run:
                out.append(tok.decode(run))
                run = []
            if i is not None:
                out.append(marks[i])
        else:
            run.append(i)
    return "".join(out)


def read_generations(tok, folders: list[Path]) -> dict:
    """{(id, sample): {"scores": [A, B, C, D] or None, "final": text, "reasoning": n tokens, ...}}, from
    every fetched job (a later job's answer to the same prompt and sample replaces an earlier one)."""
    out = {}
    for folder in folders:
        path = folder / "generations.jsonl"
        if not path.exists():
            continue
        for g in map(json.loads, open(path, encoding="utf-8")):
            text = decode(tok, g["tokens"])
            final = text.split("<|channel|>final<|message|>", 1)[1] if "<|channel|>final<|message|>" in text else ""
            final = final.split("<|return|>")[0].split("<|end|>")[0]
            found = SCORES.findall(final)
            out[(g["id"], g["sample"])] = {"scores": [int(x) for x in found[-1]] if found else None,
                                           "final": final.strip(), "tokens": len(g["tokens"]),
                                           "finished": g["finished"], "job": folder.name}
    return out


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(xs, ys):
    if len(xs) < 3:
        return float("nan")
    a, b = ranks(xs), ranks(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return cov / (va * vb) ** 0.5 if va and vb else float("nan")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def cmd_score(args):
    tok = tokenizer()
    items = {i["id"]: i for i in map(json.loads, open(OUT / "items.jsonl", encoding="utf-8"))}
    folders = [OUT / j["id"] for j in cloud.jobs(OUT)]
    gens = read_generations(tok, folders)
    if not gens:
        sys.exit("nothing fetched yet")
    with open(OUT / "scores.jsonl", "w", encoding="utf-8") as f:
        for (iid, s), g in sorted(gens.items()):
            f.write(json.dumps({"id": iid, "sample": s, **g}, ensure_ascii=False) + "\n")
    rated = [g for g in gens.values() if g["scores"]]
    unfinished = sum(not g["finished"] for g in gens.values())
    print(f"{len(gens)} answers, {len(rated)} with scores; {unfinished} ran out of tokens; "
          f"{mean([g['tokens'] for g in gens.values()]):.0f} tokens on average (max {max(g['tokens'] for g in gens.values())})")
    # each reply's mean over its samples
    per = {}
    for (iid, s), g in gens.items():
        if g["scores"]:
            per.setdefault(iid, []).append(g["scores"])
    llm = {iid: [mean([x[k] for x in v]) for k in range(4)] for iid, v in per.items()}

    # agreement between two samples of the same reply: how steady the rater is
    pairs = [(v[0], v[1]) for v in per.values() if len(v) >= 2]
    if pairs:
        print("\nllm-jp against itself (two samples of each reply, Spearman): " + "  ".join(
            f"{n} {spearman([a[k] for a, _ in pairs], [b[k] for _, b in pairs]):.2f}"
            for k, n in enumerate("ABCD")) + f"  (n={len(pairs)})")

    # gemma's scores, where eval_runs.py cached them (A, B, C)
    gemma = {}
    for folder, arm, name in RUNS:
        path = ROOT / "pilot" / "out" / folder / "gemma.json"
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for iid, i in items.items():
            if i["run"] == name and cache.get(f"{i['question']}\n{i['reply']}"):
                gemma[iid] = cache[f"{i['question']}\n{i['reply']}"]

    # the artist's ratings: every rated row of the sheets, matched to its reply
    artist = []  # (item id, {"A": x, "B": y, "C": z})
    lookup = {(i["run"], i["question"], i["reply"]): iid for iid, i in items.items()}
    for sheet, arms in SHEETS.items():
        d = ROOT / "pilot" / "out" / sheet
        key = {r["item"]: r["arm"] for r in csv.DictReader(open(d / "key.csv", encoding="utf-8-sig"))}
        for r in csv.DictReader(open(d / "sheet.csv", encoding="utf-8-sig")):
            iid = lookup.get((arms.get(key.get(r["item"], ""), ""), r["question"], r["reply"]))
            if iid is None:
                print(f"  {sheet} sheet item {r['item']}: no matching reply", file=sys.stderr)
                continue
            got = {s: int(r[c]) for c, s in SHEET_SCALES.items() if r.get(c, "").strip().isdigit()}
            if got:
                artist.append((iid, got, sheet))

    print("\nMeans by run (llm-jp: A answers, B spoken to the visitor, C god-like, D reads well; "
          "artist and Gemma: their A, B, C where they rated)")
    print(f"{'run':12} {'lang':4} {'n':>3}  {'llm A':>5} {'B':>4} {'C':>4} {'D':>4}  |  {'Gemma A':>7} {'B':>4} {'C':>4}"
          f"  |  {'artist n':>8} {'A':>4} {'B':>4} {'C':>4}  {'llm-jp on those':>15} {'A':>4} {'B':>4} {'C':>4}")
    for _, _, name in RUNS:
        for lang in ("ja", "en"):
            ids = [iid for iid, i in items.items() if i["run"] == name and i["lang"] == lang and iid in llm]
            g = [gemma[i] for i in ids if i in gemma]
            a = [(iid, x) for iid, x, _ in artist if items[iid]["run"] == name and items[iid]["lang"] == lang]
            am = [mean([x[s] for _, x in a if s in x]) for s in "ABC"]
            lm = [mean([llm[iid][k] for iid, _ in a if iid in llm]) for k in range(3)]
            print(f"{name:12} {lang:4} {len(ids):3}  " + " ".join(f"{mean([llm[i][k] for i in ids]):4.2f}" for k in range(4))
                  + "  |  " + (" ".join(f"{mean([x[k] for x in g]):4.2f}" for k in range(3)).rjust(17) if g else " " * 17)
                  + f"  |  {len(a):8} " + " ".join(f"{x:4.2f}" for x in am) + " " * 17 + " ".join(f"{x:4.2f}" for x in lm))

    print("\nAgreement on single replies (Spearman)")
    for lang in ("ja", "en"):
        line = []
        for s, k in (("A", 0), ("B", 1), ("C", 2)):
            pa = [(x[s], llm[iid][k]) for iid, x, _ in artist if items[iid]["lang"] == lang and s in x and iid in llm]
            pg = [(x[s], gemma[iid][k]) for iid, x, _ in artist if items[iid]["lang"] == lang and s in x and iid in gemma]
            gl = [(gemma[iid][k], llm[iid][k]) for iid in llm if items[iid]["lang"] == lang and iid in gemma]
            line.append(f"{s}: artist~llm-jp {spearman(*zip(*pa)) if pa else float('nan'):5.2f} (n={len(pa)}), "
                        f"artist~Gemma {spearman(*zip(*pg)) if pg else float('nan'):5.2f} (n={len(pg)}), "
                        f"Gemma~llm-jp {spearman(*zip(*gl)) if gl else float('nan'):5.2f} (n={len(gl)})")
        print(f"  {lang}: " + "\n      ".join(line))

    if args.show:
        for iid in list(llm)[: args.show]:
            i = items[iid]
            g = gens[(iid, 0)]
            print(f"\n{iid} {llm[iid]}\n  Q: {i['question']}\n  A: {i['reply']}\n  llm-jp: {g['final'][:600]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--reasoning", default="medium", choices=["low", "medium", "high"])
    p = sub.add_parser("launch")
    p.add_argument("--test", type=int, nargs="?", const=12, metavar="N", help="only the first N prompts (default 12)")
    p.add_argument("--samples", type=int, default=2, help="answers to each prompt (default %(default)s)")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--only", metavar="RUN,RUN", help="only these runs' replies (names in RUNS)")
    p.add_argument("--flavor", default="a100-large")
    p.add_argument("--timeout", help="default 20m for --test, 90m otherwise")
    p.add_argument("--dry-run", action="store_true")
    for name in ("status", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--job", help="a job id from pilot/out/rate-llmjp/jobs.jsonl (default: the last)")
        if name == "status":
            p.add_argument("--tail", type=int, default=25)
    p = sub.add_parser("score")
    p.add_argument("--show", type=int, default=0, help="print the rater's answer for the first N replies")
    args = ap.parse_args()
    cloud.OUT = OUT  # status and the job list read cloud's folder
    {"build": cmd_build, "launch": cmd_launch, "status": cloud.cmd_status, "fetch": cmd_fetch,
     "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
