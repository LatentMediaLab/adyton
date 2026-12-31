"""The full run on Hugging Face Jobs. This script tokenizes the training data here, runs a GPU job that
trains the LoRA (tools/train_cloud.py), and fetches the adapter back, converted for mlx-lm.

    python tools/cloud.py build            # pilot/out/full/: train.npz, valid.npz, meta.json
    python tools/cloud.py launch --test    # a short job (40 records) to try the whole path first
    python tools/cloud.py launch           # the full run
    python tools/cloud.py status           # the last job's state and the end of its log
    python tools/cloud.py fetch            # its adapter, into ~/models/adyton-full/<job>/
    python tools/cloud.py check            # the adapter under mlx-lm, on the 4-bit model

Each run has its own folder, pilot/out/RUN/ (--run, default full). Two variants of the full run:

    python tools/cloud.py --run full-balanced build --pair-repeats 6       # the exchanges half the records
    python tools/cloud.py --run full-staged build --liturgy 150 --pair-repeats 1
    python tools/cloud.py --run full-staged launch --init full             # round 4's recipe on top of the full run

build: every chunk of the full mix (mix-full/train.jsonl), and the round-4 exchanges (the records with a
"prompt" in --pairs: the replies the god wrote, under their setting's identity, and the scriptures' own
dialogues), each --pair-repeats times. The tokenizing matches the pilot's (mlx-lm's TextDataset and
pilot.py train): no BOS token, an EOS token (<|return|>) at the end, and an exchange learnt from where
its text stops matching its prompt. The tokenizer is the 4-bit copy's. Its ids are the same as those of
the model repository's own tokenizer.json, checked on all 8,000 texts on 26 December 2026. The records
are shuffled once here, so the job trains in file order. --liturgy N takes only N pieces of the mix, at random.

launch --init RUN starts from RUN's adapter (its last full job's) instead of a new LoRA: a second stage.
That adapter is mounted in the job straight from the bucket, read-only at /init.

Round 6, KTO on the artist's keep and drop marks (pilot.py kto writes them), from round 5's adapter:

    python tools/cloud.py --run round6-kto build --kto pilot/out/round6/data-kto
    python tools/cloud.py --run round6-kto launch --init round5 [--lr 1e-5] [--beta 0.1]

build --kto: the marked replies instead of the mix, shuffled, in batches of --batch; each record also
paired with the batch's previous reply (the last one's for the first), for KTO's estimate of how far
the model has moved (see train_cloud.py). valid.npz is the mix's validation pieces, as before;
heldout.npz, the marked replies kept back.

launch, status and fetch need a Hugging Face token with write access and permission to run Jobs. It goes
in .env at the top of the repository (git-ignored), as a line HF_TOKEN=... (or HUGGINGFACE_API_KEY=...).
This script reads it and sends it only to the Hub. The script and data go to a private bucket,
<user>/jobs-artifacts, mounted in the job at /data, and the job writes its adapter beside them.
Nothing is written to ~/.cache/huggingface: HF_HOME is ~/models/adyton-full/.hf-home.

Jobs are billed by the minute while they start and run: a100-large is $2.50 an hour. The full run
should take under an hour; --timeout stops it at 3 hours whatever happens."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "pilot" / "out" / "full"
MODELS = Path("~/models/adyton-full").expanduser()
os.environ.setdefault("HF_HOME", str(MODELS / ".hf-home"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")
# on a slow link the Xet client falls back to one connection at a time (about 90 kB/s here, against
# 730 kB/s for a plain download): keep several open
os.environ.setdefault("HF_XET_CLIENT_AC_MIN_DOWNLOAD_CONCURRENCY", "16")
os.environ.setdefault("HF_XET_CLIENT_AC_INITIAL_DOWNLOAD_CONCURRENCY", "16")
TRAIN_SCRIPT = ROOT / "tools" / "train_cloud.py"
MERGE_SCRIPT = ROOT / "tools" / "merge_cloud.py"
MODEL = "llm-jp/llm-jp-4-8b-instruct"
REVISION = "098f2b2cf33021eba19a6d3582aa3d071ccc0aff"  # the repository's commit on 26 December 2026
FOUR_BIT = Path("~/models/llm-jp-4-8b-instruct-4bit").expanduser()
PRICE = {"a100-large": 2.50, "h200": 5.00, "l40sx1": 1.80, "a10g-large": 1.50}  # dollars an hour


def dotenv() -> dict:
    """.env at the top of the repository: NAME=value lines, and a bare line (the Gemini key, as
    pilot.py rater reads it) under the name ''."""
    found = {}
    path = ROOT / ".env"
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, value = line.split("=", 1)
            found[name.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
        else:
            found.setdefault("", line)
    return found


def hub():
    from huggingface_hub import HfApi
    env = dotenv()
    token = next((env[n] for n in ("HF_TOKEN", "HUGGINGFACE_API_KEY", "HUGGING_FACE_HUB_TOKEN") if env.get(n)), None)
    if not token:
        sys.exit("no HF_TOKEN in .env: add a line HF_TOKEN=... with a token that can write and run Jobs "
                 "(huggingface.co/settings/tokens)")
    return HfApi(token=token)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- build --------------------------------------------------------------------------------

def cmd_build(args):
    import numpy as np
    from tokenizers import Tokenizer

    tok_path = Path(args.tokenizer).expanduser()
    tok = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    eos_name = json.loads((tok_path / "tokenizer_config.json").read_text(encoding="utf-8"))["eos_token"]
    eos = tok.token_to_id(eos_name)

    def encode(texts: list[str]) -> list[list[int]]:  # the post-processor adds no BOS, as in the pilot
        return [e.ids for e in tok.encode_batch(texts, add_special_tokens=True)]

    def tokenized(rows: list[dict]) -> list[tuple[list[int], int]]:
        ids = encode([r["text"] for r in rows])
        heads = encode([r.get("prompt", "") for r in rows])
        found = []
        for r, x, head in zip(rows, ids, heads):
            if x[-1] != eos:
                x.append(eos)
            k = 0
            if "prompt" in r:  # learnt from where it stops matching its prompt (pilot.py train)
                while k < min(len(x), len(head)) and x[k] == head[k]:
                    k += 1
            found.append((x, k))
        return found

    mix = ROOT / args.mix
    if args.kto and args.dpo:
        sys.exit("--kto or --dpo, not both")
    if args.kto:
        return build_kto(args, tokenized, mix, tok_path, eos_name, eos)
    if args.dpo:
        return build_dpo(args, tokenized, mix, tok_path, eos_name, eos)
    liturgy = [json.loads(l) for l in open(mix / "train.jsonl", encoding="utf-8")]
    if args.liturgy is not None:
        liturgy = [liturgy[i] for i in sorted(np.random.default_rng(args.seed).choice(len(liturgy), args.liturgy, replace=False))]
    valid = [json.loads(l) for l in open(mix / "valid.jsonl", encoding="utf-8")]
    pairs = [r for r in map(json.loads, open(ROOT / args.pairs, encoding="utf-8")) if "prompt" in r]
    if not pairs:
        sys.exit(f"{args.pairs}: no records with a prompt")
    train = [(x, k, 0) for x, k in tokenized(liturgy)] + [(x, k, 1) for x, k in tokenized(pairs)] * args.pair_repeats
    order = np.random.default_rng(args.seed).permutation(len(train))
    train = [train[i] for i in order]
    valid_t = [(x, k, 0) for x, k in tokenized(valid)]

    too_long = [x for x, k, kind in train if kind == 1 and len(x) > args.max_seq]
    if too_long:
        sys.exit(f"{len(too_long)} exchanges longer than {args.max_seq} tokens: their replies would be cut")

    def save(rows, path: Path):
        lens = np.array([len(x) for x, _, _ in rows], dtype=np.int32)
        np.savez(path, ids=np.concatenate([np.asarray(x, dtype=np.int32) for x, _, _ in rows]),
                 starts=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64), lens=lens,
                 offsets=np.array([k for _, k, _ in rows], dtype=np.int32),
                 kinds=np.array([kind for _, _, kind in rows], dtype=np.int8))

    OUT.mkdir(parents=True, exist_ok=True)
    save(train, OUT / "train.npz")
    save(valid_t, OUT / "valid.npz")

    def learnt(rows):
        return sum(len(x[:args.max_seq]) - max(k, 1) for x, k, _ in rows)

    lit = [r for r in train if r[2] == 0]
    ex = [r for r in train if r[2] == 1]
    meta = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": MODEL, "revision": REVISION,
        "tokenizer": str(tok_path / "tokenizer.json"), "tokenizer_sha256": sha256(tok_path / "tokenizer.json"),
        "eos": [eos_name, eos], "mix": args.mix, "liturgy_drawn": args.liturgy, "pairs": args.pairs,
        "pair_repeats": args.pair_repeats,
        "seed": args.seed, "max_seq": args.max_seq,
        "records": len(train), "liturgy": len(lit), "exchanges": len(ex), "exchanges_once": len(pairs),
        "valid": len(valid_t),
        "tokens": sum(len(x) for x, _, _ in train), "learnt_tokens": learnt(train),
        "learnt_liturgy": learnt(lit), "learnt_replies": learnt(ex),
        "liturgy_over_max_seq": sum(len(x) > args.max_seq for x, _, _ in lit),
        "train_sha256": sha256(OUT / "train.npz"), "valid_sha256": sha256(OUT / "valid.npz"),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(train)} records: {len(lit)} chunks of the mix, {len(ex)} exchanges ({len(pairs)} x {args.pair_repeats}); "
          f"{len(valid_t)} validation pieces")
    print(f"{meta['tokens']:,} tokens, {meta['learnt_tokens']:,} learnt ({meta['learnt_replies']:,} of them replies); "
          f"{meta['liturgy_over_max_seq']} chunks cut at {args.max_seq}")
    print(f"{args.pair_repeats * len(pairs) / len(train):.0%} of the updates' records are exchanges; "
          f"{(len(train) // 2):,} updates")
    print(f"wrote {OUT.relative_to(ROOT)}/train.npz, valid.npz, meta.json")


def build_kto(args, tokenized, mix: Path, tok_path: Path, eos_name: str, eos: int):
    import numpy as np

    d = ROOT / args.kto
    rows = [json.loads(l) for l in open(d / "train.jsonl", encoding="utf-8")]
    held = [json.loads(l) for l in open(d / "valid.jsonl", encoding="utf-8")]
    if any("prompt" not in r or "label" not in r for r in rows + held):
        sys.exit(f"{d}: every record needs a prompt and a label (pilot.py kto)")
    x_rows, x_held = tokenized(rows), tokenized(held)
    rng = np.random.default_rng(args.seed)
    train = []
    for _ in range(args.epochs):  # whole batches only: the few left over differ each epoch
        order = rng.permutation(len(rows))
        train += [(*x_rows[i], rows[i]["label"]) for i in order[:len(order) // args.batch * args.batch]]
    pairs = []
    for b in range(0, len(train), args.batch):
        chunk = train[b:b + args.batch]
        for j, (x, k, _) in enumerate(chunk):
            y, ky, _ = chunk[j - 1]  # this prompt, the batch's previous reply
            pairs.append((x[:k] + y[ky:], k))
    held_t = [(*x, r["label"]) for x, r in zip(x_held, held)]
    valid_t = tokenized([json.loads(l) for l in open(mix / "valid.jsonl", encoding="utf-8")])
    too_long = sum(len(x) > args.max_seq for x, _, _ in train + held_t) + sum(len(x) > args.max_seq for x, _ in pairs)
    if too_long:
        sys.exit(f"{too_long} records longer than {args.max_seq} tokens: their replies would be cut")

    def arrays(rows, prefix=""):
        lens = np.array([len(r[0]) for r in rows], dtype=np.int32)
        return {prefix + "ids": np.concatenate([np.asarray(r[0], dtype=np.int32) for r in rows]),
                prefix + "starts": np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
                prefix + "lens": lens, prefix + "offsets": np.array([r[1] for r in rows], dtype=np.int32)}

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "train.npz", **arrays(train), **arrays(pairs, "kl_"),
             labels=np.array([int(r[2]) for r in train], dtype=np.int8), batch=np.array(args.batch))
    np.savez(OUT / "heldout.npz", **arrays(held_t), labels=np.array([int(r[2]) for r in held_t], dtype=np.int8),
             batch=np.array(args.batch))
    np.savez(OUT / "valid.npz", **arrays(valid_t), kinds=np.zeros(len(valid_t), dtype=np.int8))
    kept = sum(r[2] for r in train)
    meta = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": "kto", "model": MODEL,
        "revision": REVISION, "tokenizer": str(tok_path / "tokenizer.json"),
        "tokenizer_sha256": sha256(tok_path / "tokenizer.json"), "eos": [eos_name, eos], "kto": args.kto,
        "mix": args.mix, "batch": args.batch, "epochs": args.epochs, "seed": args.seed, "max_seq": args.max_seq,
        "records": len(train), "kept": kept, "dropped": len(train) - kept, "updates": len(train) // args.batch,
        "heldout": len(held_t), "heldout_kept": sum(r[2] for r in held_t), "valid": len(valid_t),
        "train_sha256": sha256(OUT / "train.npz"), "valid_sha256": sha256(OUT / "valid.npz"),
        "heldout_sha256": sha256(OUT / "heldout.npz"),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(train)} replies ({len(rows)} x {args.epochs} epochs, whole batches of {args.batch}): {kept} kept, "
          f"{len(train) - kept} dropped; {len(train) // args.batch} updates")
    print(f"held out: {len(held_t)} replies, {meta['heldout_kept']} kept; {len(valid_t)} liturgy validation pieces")
    print(f"longest record {max(len(x) for x, _, _ in train + held_t)} tokens, longest pairing {max(len(x) for x, _ in pairs)}")
    print(f"wrote {OUT.relative_to(ROOT)}/train.npz, heldout.npz, valid.npz, meta.json")


def build_dpo(args, tokenized, mix: Path, tok_path: Path, eos_name: str, eos: int):
    """DPO: the pairs from pilot.py dpo, each as two records, the chosen reply then the other, labelled
    1 and 0; whole pairs an update, the pairs shuffled each epoch."""
    import numpy as np

    d = ROOT / args.dpo
    rows = [json.loads(l) for l in open(d / "train.jsonl", encoding="utf-8")]
    held = [json.loads(l) for l in open(d / "valid.jsonl", encoding="utf-8")]
    if any(not {"prompt", "chosen", "rejected"} <= set(r) for r in rows + held):
        sys.exit(f"{d}: every pair needs a prompt, a chosen and a rejected exchange (pilot.py dpo)")
    if args.batch % 2:
        sys.exit("--batch counts replies, two a pair: it must be even")

    def both(rs):  # [(chosen ids, offset), (rejected ids, offset)] for each pair
        c = tokenized([{"prompt": r["prompt"], "text": r["chosen"]} for r in rs])
        o = tokenized([{"prompt": r["prompt"], "text": r["rejected"]} for r in rs])
        for (x, k), (y, ky), r in zip(c, o, rs):
            if x[:k] != y[:ky]:
                sys.exit(f"pair {r.get('pair')}: the two replies' prompts tokenize differently")
        return list(zip(c, o))

    x_rows, x_held = both(rows), both(held)
    per = args.batch // 2
    rng = np.random.default_rng(args.seed)
    train = []
    for _ in range(args.epochs):  # whole updates only: the few pairs left over differ each epoch
        order = rng.permutation(len(rows))
        for i in order[:len(order) // per * per]:
            (c, o) = x_rows[i]
            train += [(*c, 1), (*o, 0)]
    held_t = [r for (c, o) in x_held for r in ((*c, 1), (*o, 0))]
    valid_t = tokenized([json.loads(l) for l in open(mix / "valid.jsonl", encoding="utf-8")])
    too_long = sum(len(x) > args.max_seq for x, _, _ in train + held_t)
    if too_long:
        sys.exit(f"{too_long} records longer than {args.max_seq} tokens: their replies would be cut")

    def arrays(rows):
        lens = np.array([len(r[0]) for r in rows], dtype=np.int32)
        return {"ids": np.concatenate([np.asarray(r[0], dtype=np.int32) for r in rows]),
                "starts": np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
                "lens": lens, "offsets": np.array([r[1] for r in rows], dtype=np.int32)}

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "train.npz", **arrays(train), labels=np.array([r[2] for r in train], dtype=np.int8),
             batch=np.array(args.batch))
    np.savez(OUT / "heldout.npz", **arrays(held_t), labels=np.array([r[2] for r in held_t], dtype=np.int8),
             batch=np.array(args.batch))
    np.savez(OUT / "valid.npz", **arrays(valid_t), kinds=np.zeros(len(valid_t), dtype=np.int8))
    meta = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": "dpo", "model": MODEL,
        "revision": REVISION, "tokenizer": str(tok_path / "tokenizer.json"),
        "tokenizer_sha256": sha256(tok_path / "tokenizer.json"), "eos": [eos_name, eos], "dpo": args.dpo,
        "mix": args.mix, "batch": args.batch, "epochs": args.epochs, "seed": args.seed, "max_seq": args.max_seq,
        "records": len(train), "pairs": len(train) // 2, "pairs_once": len(rows), "updates": len(train) // args.batch,
        "heldout_pairs": len(held), "valid": len(valid_t),
        "train_sha256": sha256(OUT / "train.npz"), "valid_sha256": sha256(OUT / "valid.npz"),
        "heldout_sha256": sha256(OUT / "heldout.npz"),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(train) // 2} pairs ({len(rows)} x {args.epochs} epochs, {per} pairs an update): "
          f"{len(train) // args.batch} updates")
    print(f"held out: {len(held)} pairs; {len(valid_t)} liturgy validation pieces")
    print(f"longest record {max(len(x) for x, _, _ in train + held_t)} tokens")
    print(f"wrote {OUT.relative_to(ROOT)}/train.npz, heldout.npz, valid.npz, meta.json")


# --- launch, status ----------------------------------------------------------------------

def jobs(folder: Path | None = None) -> list[dict]:
    path = (folder or OUT) / "jobs.jsonl"
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def the_job(args) -> dict:
    merges = OUT / "merges.jsonl"  # a merge job (cmd_merge) is found by --job
    extra = [json.loads(l) for l in open(merges, encoding="utf-8")] if args.job and merges.exists() else []
    found = [j for j in jobs() + extra if not args.job or j["id"] == args.job]
    if not found:
        sys.exit("no job launched yet" if not args.job else f"no job {args.job} in {OUT / 'jobs.jsonl'}")
    return found[-1]


def cmd_launch(args):
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    mode = meta.get("mode")  # None (a training run), "kto" or "dpo"
    for name in ("train", "valid") + (("heldout",) if mode else ()):
        if sha256(OUT / f"{name}.npz") != meta[f"{name}_sha256"]:
            sys.exit(f"{name}.npz has changed since build: run build again")
    if mode and not args.init:
        sys.exit(f"a {mode.upper()} run starts from an adapter, its reference: --init RUN (e.g. round5)")
    flavor = args.flavor
    timeout = args.timeout or ("30m" if args.test else "3h")
    script_args = [str(OUT / "train.npz"), str(OUT / "valid.npz"), "--out", "/data/out",
                   "--model", MODEL, "--revision", meta["revision"]]
    if mode:
        script_args += [f"--{mode}", "--heldout", str(OUT / "heldout.npz")]
    for flag in ("lr", "beta", "warmup"):
        if getattr(args, flag) is not None:
            if flag == "beta" and not mode:
                sys.exit("--beta is KTO's or DPO's")
            script_args += [f"--{flag}", str(getattr(args, flag))]
    if args.test:
        script_args += ["--limit", str(args.test), "--valid-limit", "8", "--report", "2", "--save-every", "10"]
    volumes, init = [], None
    if args.init:  # a second stage: an adapter of RUN's last full job (--init-which), read-only at /init
        from huggingface_hub import Volume
        done = [j for j in jobs(ROOT / "pilot" / "out" / args.init) if not j["test"]]
        if not done:
            sys.exit(f"--init {args.init}: no full job in pilot/out/{args.init}/jobs.jsonl")
        init = done[-1]
        sub = "adapter" if args.init_which == "end" else f"adapter-{args.init_which}"
        volumes = [Volume(type="bucket", source=init["bucket"], mount_path="/init",
                          path=f"{init['folder']}/out/{sub}", read_only=True)]
        script_args += ["--init-adapter", "/init"]
        print(f"starting from {args.init}'s {sub}/ (job {init['id']})")
    hours = int(re.fullmatch(r"(\d+)([mh])", timeout)[1]) / (60 if timeout.endswith("m") else 1)
    print(f"{flavor} at ${PRICE.get(flavor, float('nan')):.2f} an hour, stopped after {timeout} "
          f"(at most ${PRICE.get(flavor, float('nan')) * hours:.2f})")
    if args.dry_run:
        print("would run: uv run train_cloud.py " + " ".join(script_args))
        return
    api = hub()
    job = api.run_uv_job(str(TRAIN_SCRIPT), script_args=script_args, flavor=flavor, timeout=timeout,
                         name=f"adyton-{OUT.name}" + ("-test" if args.test else ""), labels={"project": "adyton"},
                         volumes=volumes or None)
    vol = next(v for v in job.volumes or [] if v.mount_path == "/data")
    row = {"id": job.id, "url": job.url, "flavor": flavor, "timeout": timeout, "test": bool(args.test),
           "bucket": vol.source, "folder": vol.path, "build": meta["built"],
           "init": {"run": args.init, "job": init["id"], "which": args.init_which} if init else None,
           "mode": mode,
           "launched": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(OUT / "jobs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"launched {job.id} ({OUT.name}{', test' if args.test else ''}): {job.url}")
    print(f"its files: bucket {vol.source}, folder {vol.path}")


def cmd_status(args):
    j = the_job(args)
    api = hub()
    info = api.inspect_job(job_id=j["id"])
    kind = "merge" if "repo" in j else "test" if j["test"] else "full run"
    print(f"{j['id']} ({kind}, {j['flavor']}): {info.status.stage}"
          + (f" - {info.status.message}" if info.status.message else ""))
    if info.started_at:
        end = info.finished_at or datetime.now(timezone.utc)
        mins = (end - info.started_at).total_seconds() / 60
        print(f"running {mins:.0f} min, about ${PRICE.get(j['flavor'], float('nan')) * mins / 60:.2f} so far")
    lines = list(api.fetch_job_logs(job_id=j["id"], tail=args.tail))
    print("\n".join(lines[-args.tail:]))


# --- fetch, convert, check ----------------------------------------------------------------

def convert(peft_dir: Path, out_dir: Path):
    """PEFT's adapter to mlx-lm's: lora_A.weight (rank, in) becomes lora_a (in, rank), lora_B.weight
    (out, rank) becomes lora_b (rank, out), under the module's own name; scale is lora_alpha / r."""
    import mlx.core as mx
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    weights = mx.load(str(peft_dir / "adapter_model.safetensors"))
    found = {}
    for k, v in weights.items():
        m = re.fullmatch(r"base_model\.model\.(model\.layers\.\d+\.(?:self_attn|mlp)\.\w+_proj)\.lora_([AB])\.weight", k)
        if not m:
            sys.exit(f"{peft_dir}: unexpected tensor {k}")
        found[f"{m[1]}.lora_{m[2].lower()}"] = mx.contiguous(v.T.astype(mx.float32))
    if len(found) != 448:
        sys.exit(f"{peft_dir}: {len(found)} tensors, not 448 (7 layers of 32 blocks, a and b)")
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), found)
    (out_dir / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": -1, "model": str(FOUR_BIT),
        "lora_parameters": {"rank": cfg["r"], "scale": cfg["lora_alpha"] / cfg["r"], "dropout": cfg["lora_dropout"]},
        "converted_from": str(peft_dir), "base_model": cfg.get("base_model_name_or_path"),
    }, indent=1), encoding="utf-8")


def cmd_fetch(args):
    """The job's logs and the final adapter (with --all, also adapter-mid/ and adapter-latest/), each
    adapter converted for mlx-lm. A file already here at its full size is not fetched again."""
    j = the_job(args)
    api = hub()
    dest = MODELS / j["id"]
    prefix = f"{j['folder']}/out/"
    files = [f for f in api.list_bucket_tree(j["bucket"], prefix=prefix, recursive=True) if f.type == "file"]
    if not files:
        sys.exit(f"nothing in {j['bucket']}/{prefix} yet")
    wanted = ("adapter", "adapter-mid", "adapter-latest") if args.all else ("adapter",)
    files = [f for f in files if "/" not in f.path[len(prefix):] or f.path[len(prefix):].split("/")[0] in wanted]
    todo = [f for f in files if not (dest / f.path[len(prefix):]).exists()
            or (dest / f.path[len(prefix):]).stat().st_size != f.size]
    print(f"{len(todo)} of {len(files)} files to fetch ({sum(f.size for f in todo) / 1e6:.0f} MB) into {dest}", flush=True)
    for f in sorted(todo, key=lambda f: f.size):  # the small ones first, then each adapter on its own
        for attempt in range(3):
            try:
                tic = time.monotonic()
                api.download_bucket_files(j["bucket"], [(f, dest / f.path[len(prefix):])], raise_on_missing_files=True)
                if f.size > 1e6:
                    print(f"  {f.path[len(prefix):]}: {f.size / 1e6:.0f} MB in {time.monotonic() - tic:.0f} s", flush=True)
                break
            except Exception as e:  # the Xet client gives up on a slow link now and then
                print(f"  {f.path[len(prefix):]}: attempt {attempt + 1} failed ({str(e)[:120]})", flush=True)
                if attempt == 2:
                    sys.exit("fetch again later: what has arrived is kept")
    for name in wanted:
        if (dest / name / "adapter_model.safetensors").exists():
            convert(dest / name, dest / f"mlx-{name.removeprefix('adapter').strip('-') or 'end'}")
            print(f"  {name}/ -> mlx-{name.removeprefix('adapter').strip('-') or 'end'}/ (for mlx-lm)")
    if (dest / "valid.json").exists():
        v = json.loads((dest / "valid.json").read_text())
        print("  validation: " + ", ".join(f"{k} {x['val_loss']:.3f}" for k, x in v.items() if k != "pieces"))
        if "accuracy" in v.get("end", {}):
            print("  held out (DPO): " + ", ".join(
                f"{k} chosen higher {x['accuracy']:.1%}, margin {x['margin']:+.2f}, chosen "
                f"{x['chosen_logp_per_token_change']:+.3f} a token" for k, x in v.items() if k != "pieces"))
        if "auc" in v.get("end", {}):
            print("  held out (KTO): " + ", ".join(
                f"{k} AUC {x['auc']:.3f}, kept {x['reward_kept']:+.2f}, dropped {x['reward_dropped']:+.2f}"
                for k, x in v.items() if k != "pieces"))


def cmd_check(args):
    """The converted adapter on the 4-bit model: its tensors as loaded, and the loss on the first
    --pieces validation pieces with and without it, beside the job's own (full precision) losses."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import load

    j = the_job(args)
    dest = MODELS / j["id"]
    adapter = dest / f"mlx-{args.which}"
    model, _ = load(str(FOUR_BIT), adapter_path=str(adapter))
    loaded = dict(tree_flatten(model.trainable_parameters())) | dict(tree_flatten(model.parameters()))
    saved = mx.load(str(adapter / "adapters.safetensors"))
    wrong = [k for k, v in saved.items() if k not in loaded or not mx.array_equal(loaded[k], v).item()]
    if wrong:
        sys.exit(f"{len(wrong)} of {len(saved)} adapter tensors did not load, e.g. {wrong[0]}")
    print(f"all {len(saved)} adapter tensors loaded")
    z = np.load(OUT / "valid.npz", allow_pickle=False)
    v = json.loads((dest / "valid.json").read_text())
    pieces = v.get("pieces") if args.which == "end" else None
    n = min(args.pieces, len(z["starts"]))

    def loss(m) -> tuple[float, int]:
        total, toks = 0.0, 0
        for i in range(n):
            x = z["ids"][z["starts"][i]:z["starts"][i] + z["lens"][i]][:1024]
            t = mx.array(x.astype(np.int32))[None]
            total += nn.losses.cross_entropy(m(t[:, :-1]).astype(mx.float32), t[:, 1:], reduction="sum").item()
            toks += len(x) - 1
        return total, toks

    mine, toks = loss(model)
    del model
    plain, _ = loss(load(str(FOUR_BIT))[0])  # the same model without the adapter
    print(f"loss on {n} validation pieces, 4-bit here: {plain / toks:.3f} without the adapter, {mine / toks:.3f} with it")
    if pieces:
        print(f"  in the job, full precision: {sum(p[0] for p in pieces[:n]) / toks:.3f} with it"
              + (f", {v['start']['val_loss']:.3f} without (all pieces)" if n == len(pieces) else ""))


def merge_tests() -> list[dict]:
    """The merge job's test prompts: two training questions written by Gemini in each language and one
    second turn in each, under the default and the stern identity, as the works' tokenizer (the 4-bit
    copy's) writes them, with their token ids."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pilot import SETTINGS
    from mlx_lm.utils import load_tokenizer
    tok = load_tokenizer(FOUR_BIT)
    lines = (ROOT / "pilot" / "questions.tsv").read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("# Written by Gemini"))
    firsts = {"ja": [], "en": []}
    for l in lines[start:]:
        if l.strip() and not l.startswith("#"):
            lang, split, _, q = l.split("\t")
            if split == "train" and len(firsts[lang]) < 2:
                firsts[lang].append([{"role": "user", "content": q}])
    seconds = {}
    for r in map(json.loads, open(ROOT / "pilot" / "out" / "round5-turn2" / "followups.jsonl", encoding="utf-8")):
        if r.get("setting", "") == "" and r["lang"] not in seconds:
            seconds[r["lang"]] = [*r["history"], {"role": "user", "content": r["q"]}]
    tests = []
    for lang in ("ja", "en"):
        for n, messages in enumerate([*firsts[lang], seconds[lang]]):
            for setting in ("", "stern"):
                identity = SETTINGS[setting][lang]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               model_identity=identity) + "<|channel|>final<|message|>"
                tests.append({"name": f"{lang}-{n}-{setting or 'default'}", "messages": messages,
                              "identity": identity, "text": text, "ids": tok.encode(text)})
    return tests


def cmd_merge(args):
    """The adapter of this run's last full job (its midpoint's with --which mid) merged into the base
    model in a job (tools/merge_cloud.py), checked, and uploaded to --repo, a private model repository
    (created private if missing; never one that is public). Nothing is made public here."""
    done = [j for j in jobs() if not j["test"]]
    if not done:
        sys.exit(f"no full job in {OUT}/jobs.jsonl")
    src = done[-1]
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    tests = merge_tests()
    path = OUT / "merge-tests.json"
    path.write_text(json.dumps(tests, ensure_ascii=False, indent=1), encoding="utf-8")
    adapter = "adapter-mid" if args.which == "mid" else "adapter"
    print(f"merging {OUT.name}'s {adapter} (job {src['id']}) into {MODEL} at {meta['revision'][:8]}, "
          f"for {args.repo}; {len(tests)} test prompts")
    hours = int(re.fullmatch(r"(\d+)([mh])", args.timeout)[1]) / (60 if args.timeout.endswith("m") else 1)
    print(f"{args.flavor} at ${PRICE.get(args.flavor, float('nan')):.2f} an hour, stopped after {args.timeout} "
          f"(at most ${PRICE.get(args.flavor, float('nan')) * hours:.2f})")
    script_args = [str(path), "--adapter", "/adapter", "--model", MODEL, "--revision", meta["revision"],
                   "--repo", args.repo, "--out", "/data/out"]
    if args.dry_run:
        print("would run: uv run merge_cloud.py " + " ".join(script_args))
        return
    api = hub()
    from huggingface_hub import Volume
    api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(args.repo).private:
        sys.exit(f"{args.repo} is public: the merge goes only to a private repository")
    volumes = [Volume(type="bucket", source=src["bucket"], mount_path="/adapter",
                      path=f"{src['folder']}/out/{adapter}", read_only=True)]
    job = api.run_uv_job(str(MERGE_SCRIPT), script_args=script_args, flavor=args.flavor, timeout=args.timeout,
                         secrets={"HF_TOKEN": api.token}, name=f"adyton-merge-{OUT.name}",
                         labels={"project": "adyton"}, volumes=volumes)
    vol = next(v for v in job.volumes or [] if v.mount_path == "/data")
    row = {"id": job.id, "url": job.url, "flavor": args.flavor, "timeout": args.timeout, "source": src["id"],
           "adapter": adapter, "repo": args.repo, "bucket": vol.source, "folder": vol.path,
           "launched": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(OUT / "merges.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"launched {job.id} (merge {OUT.name}): {job.url}")
    print(f"its log: python tools/cloud.py --run {OUT.name} status --job {job.id}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="full", help="the run's folder under pilot/out/ (default %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--mix", default="mix-full", help="the full training mix (default %(default)s)")
    p.add_argument("--pairs", default="pilot/out/round4/data-instruct/train.jsonl",
                   help="records written by pilot.py data; those with a prompt are used (default %(default)s)")
    p.add_argument("--pair-repeats", type=int, default=2, help="times each exchange is trained on (default %(default)s)")
    p.add_argument("--tokenizer", default=str(FOUR_BIT), help="a folder with tokenizer.json (default %(default)s)")
    p.add_argument("--liturgy", type=int, help="only this many pieces of the mix, drawn at random (default: all)")
    p.add_argument("--max-seq", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kto", metavar="DIR", help="KTO: the labelled replies from pilot.py kto (DIR/train.jsonl, valid.jsonl)")
    p.add_argument("--dpo", metavar="DIR", help="DPO: the artist's choices from pilot.py dpo (DIR/train.jsonl, valid.jsonl)")
    p.add_argument("--batch", type=int, default=8,
                   help="with --kto or --dpo: replies an update, two a pair for DPO (default %(default)s)")
    p.add_argument("--epochs", type=int, default=1, help="with --kto or --dpo: passes over the data (default %(default)s)")
    p = sub.add_parser("launch")
    p.add_argument("--init", metavar="RUN", help="start from RUN's adapter (e.g. full): a second stage")
    p.add_argument("--init-which", default="end", choices=["end", "mid"],
                   help="with --init: its final adapter or the one from half way (default %(default)s)")
    p.add_argument("--test", type=int, nargs="?", const=40, metavar="N",
                   help="a short job on the first N records (default 40) and 8 validation pieces")
    p.add_argument("--flavor", default="a100-large", help="the GPU (default %(default)s: A100 80 GB)")
    p.add_argument("--timeout", help="e.g. 30m or 3h (default 30m for --test, 3h for the full run)")
    p.add_argument("--dry-run", action="store_true", help="say what would run, and launch nothing")
    p.add_argument("--lr", type=float, help="the learning rate (default train_cloud.py's: 3e-5, or 1e-5 for KTO)")
    p.add_argument("--beta", type=float, help="KTO's or DPO's beta (default train_cloud.py's: 0.1)")
    p.add_argument("--warmup", type=int, help="updates of warmup (default train_cloud.py's: 20)")
    for name in ("status", "fetch", "check"):
        p = sub.add_parser(name)
        p.add_argument("--job", help="a job id from pilot/out/RUN/jobs.jsonl (default: the last launched)")
        if name == "status":
            p.add_argument("--tail", type=int, default=25, help="log lines shown (default %(default)s)")
        if name == "fetch":
            p.add_argument("--all", action="store_true", help="also adapter-mid/ and adapter-latest/")
        if name == "check":
            p.add_argument("--which", default="end", choices=["end", "mid", "latest"])
            p.add_argument("--pieces", type=int, default=158, help="validation pieces (default: all %(default)s)")
    p = sub.add_parser("merge")
    p.add_argument("--repo", required=True, help="the private model repository to upload the merged model to")
    p.add_argument("--which", default="mid", choices=["mid", "end"], help="the adapter (default %(default)s)")
    p.add_argument("--flavor", default="a100-large")
    p.add_argument("--timeout", default="1h")
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    global OUT
    OUT = ROOT / "pilot" / "out" / args.run
    {"build": cmd_build, "launch": cmd_launch, "status": cmd_status, "fetch": cmd_fetch,
     "check": cmd_check, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
