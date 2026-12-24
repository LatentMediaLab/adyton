#!/usr/bin/env python3
"""Compare candidate base models on the corpus, to choose one for the LoRA.

Two tests:

  tokens  How many tokens each tokenizer needs, over the whole clean corpus: per character
          for Japanese, per word for English. Fewer tokens means faster training and longer
          passages in each training window.

          python tools/compare_bases.py tokens NAME=path/to/tokenizer.json ...

  score   How well a base model already predicts passages from the corpus, in bits per
          character (lower is better). The unit is bits per character, not perplexity, because
          perplexity is counted per token and each model cuts text into different tokens.
          Each passage is a short context followed by a target; only the target is scored, and
          every model sees exactly the same text.

          python tools/compare_bases.py score NAME path/to/model-dir --bits 8 --out results.jsonl
          python tools/compare_bases.py summary results.jsonl

The corpus tools are standard-library only; this one needs `tokenizers` (tokens) or `mlx-lm`
(score). Tokenizers are read straight from tokenizer.json, so no model repo's own Python runs.
"""

import argparse
import json
import math
import re
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "corpus" / "clean"

# context and target length, in characters, for each scored passage
WINDOW = {"ja": (300, 1200), "en": (600, 2400)}
POSITIONS = (0.15, 0.5, 0.85)  # where in each text the passages are taken

# token prepended before the context: each model's start-of-document marker
DOC_START = ["<bos>", "<|startoftext|>", "<s>", "<|endoftext|>"]


def ocr_ids() -> set[str]:
    manifest = tomllib.loads((ROOT / "corpus" / "sources.toml").read_text(encoding="utf-8"))
    return {s["id"] for s in manifest["source"] if "ndl" in s}


def texts(lang: str):
    for p in sorted((CLEAN / lang).rglob("*.txt")):
        yield p.stem, p.read_text(encoding="utf-8")


def passages(lang: str) -> list[dict]:
    """Up to three context+target passages from every clean text, at fixed positions."""
    ctx_n, tgt_n = WINDOW[lang]
    ocr = ocr_ids()
    out = []
    for sid, t in texts(lang):
        if len(t) < ctx_n + tgt_n:  # a short prayer: score all of it after a short context
            k = max(80, len(t) // 4)
            out.append({"id": sid, "ocr": sid in ocr, "ctx": t[:k], "tgt": t[k:]})
            continue
        room = len(t) - (ctx_n + tgt_n)
        starts = []
        for f in POSITIONS:
            s = int(room * f)
            nl = t.find("\n", s, s + 400)  # begin at the start of a line
            s = nl + 1 if 0 <= nl < room else s
            if all(abs(s - o) >= ctx_n + tgt_n for o in starts):
                starts.append(s)
        for s in starts:
            out.append({"id": sid, "ocr": sid in ocr,
                        "ctx": t[s:s + ctx_n], "tgt": t[s + ctx_n:s + ctx_n + tgt_n]})
    return out


def units(lang: str, t: str) -> int:
    """What the README counts: words for English, non-space characters for Japanese."""
    return len(t.split()) if lang == "en" else len(re.sub(r"\s", "", t))


# --- tokens ------------------------------------------------------------------------------

def cmd_tokens(args):
    from tokenizers import Tokenizer
    for spec in args.tokenizers:
        name, path = spec.split("=", 1)
        tok = Tokenizer.from_file(path)
        row = [name, f"vocab {tok.get_vocab_size():,}"]
        for lang in ("ja", "en"):
            n_tok = n_unit = 0
            for _, t in texts(lang):
                paras = [p for p in t.split("\n\n") if p.strip()]
                n_tok += sum(len(e.ids) for e in tok.encode_batch(paras, add_special_tokens=False))
                n_unit += units(lang, t)
            unit = "char" if lang == "ja" else "word"
            row.append(f"{lang}: {n_tok:,} tokens, {n_tok / n_unit:.3f}/{unit}")
        print(" | ".join(row), flush=True)


# --- score -------------------------------------------------------------------------------

def cmd_score(args):
    import mlx.core as mx
    from mlx_lm.utils import dequantize_model, load_model, quantize_model
    from tokenizers import Tokenizer

    model_dir = Path(args.model_dir)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    start = next((tok.token_to_id(s) for s in DOC_START if tok.token_to_id(s) is not None), None)
    if start is None:
        sys.exit("no start-of-document token found")

    model, config = load_model(model_dir, lazy=True)
    # A checkpoint may already be quantized (e.g. an 8-bit MLX conversion). Use it as is
    # at its own width; for another width, dequantize and quantize again.
    native = (config.get("quantization") or {}).get("bits") or 16
    bits = args.bits or native
    if bits != native:
        if native != 16:
            model = dequantize_model(model)
            config = {k: v for k, v in config.items()
                      if k not in ("quantization", "quantization_config")}
        model, config = quantize_model(model, config, group_size=64, bits=bits)
    for layer in model.layers:  # one layer at a time keeps peak memory down
        mx.eval(layer.parameters())
    mx.eval(model.parameters())
    model.eval()

    peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    t0, n_scored = time.time(), 0
    with open(args.out, "a", encoding="utf-8") as out:
        for lang in ("ja", "en"):
            for p in passages(lang):
                c = tok.encode(p["ctx"], add_special_tokens=False).ids
                g = tok.encode(p["tgt"], add_special_tokens=False).ids
                x = mx.array([start] + c + g)[None]
                logits = model(x[:, :-1]).astype(mx.float32)
                lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                tok_lp = mx.take_along_axis(lp, x[:, 1:, None], axis=-1)[0, -len(g):, 0]
                n_scored += len(c) + len(g) + 1
                out.write(json.dumps({
                    "model": args.name, "bits_q": bits, "from_bits": native, "lang": lang,
                    "id": p["id"], "ocr": p["ocr"], "chars": len(p["tgt"]), "tokens": len(g),
                    "bits": float(-tok_lp.sum()) / math.log(2),
                }, ensure_ascii=False) + "\n")
    dt = time.time() - t0
    print(f"{args.name} ({bits}-bit, from {native}-bit): {n_scored:,} tokens in {dt:.0f}s "
          f"({n_scored / dt:.0f} tok/s), peak memory {peak() / 2**30:.1f} GB", flush=True)


def cmd_summary(args):
    rows = [json.loads(l) for l in open(args.results, encoding="utf-8")]
    groups = {
        "English": lambda r: r["lang"] == "en",
        "Japanese": lambda r: r["lang"] == "ja",
        "  ja, transcribed": lambda r: r["lang"] == "ja" and not r["ocr"],
        "  ja, OCR": lambda r: r["lang"] == "ja" and r["ocr"],
    }
    models = sorted({(r["model"], r["bits_q"]) for r in rows})
    src = {(r["model"], r["bits_q"]): r.get("from_bits", 16) for r in rows}
    label = {k: f"{k[0]}@{k[1]}" + (f"(from {src[k]})" if src[k] not in (16, k[1]) else "")
             for k in models}
    print("bits per character (lower is better)")
    print(f"{'':20}" + "".join(label[k].rjust(26) for k in models))
    for g, f in groups.items():
        cells = []
        for m, b in models:
            sel = [r for r in rows if r["model"] == m and r["bits_q"] == b and f(r)]
            cells.append(f"{sum(r['bits'] for r in sel) / sum(r['chars'] for r in sel):.3f}")
        print(f"{g:20}" + "".join(c.rjust(26) for c in cells))
    if args.by_source:
        per = defaultdict(dict)
        for m, b in models:
            for r in rows:
                if r["model"] == m and r["bits_q"] == b:
                    a = per[r["id"]].setdefault(f"{m}@{b}", [0.0, 0])
                    a[0] += r["bits"]; a[1] += r["chars"]
        print()
        print(f"{'':28}" + "".join(label[k].rjust(26) for k in models))
        for sid in sorted(per):
            cells = [per[sid].get(f"{m}@{b}") for m, b in models]
            print(f"{sid[:28]:28}" + "".join(
                (f"{a[0] / a[1]:.3f}" if a else "-").rjust(26) for a in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tokens"); a.add_argument("tokenizers", nargs="+")
    a.set_defaults(fn=cmd_tokens)
    a = sub.add_parser("score"); a.add_argument("name"); a.add_argument("model_dir")
    a.add_argument("--bits", type=int, default=8); a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_score)
    a = sub.add_parser("summary"); a.add_argument("results")
    a.add_argument("--by-source", action="store_true"); a.set_defaults(fn=cmd_summary)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
