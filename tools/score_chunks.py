#!/usr/bin/env python3
"""Score the corpus's chunks, as tools/mix.py cuts them into pieces, with the base model: bits per
character, for mix.py --chunk-scores, which drops the noisiest share of each OCR source.

An OCR misreading is text no model expects, so a piece full of them costs more bits per character
than the rest of its source. mix.py ranks within each source, because some texts (the Omoro Sōshi,
the kanbun sutras) are hard for any model without being noisy. Only OCR sources are scored unless
--all is given. Resumable: pieces already in --out are skipped.

    python tools/score_chunks.py ~/models/llm-jp-4-8b-base-4bit --out mix-full/chunk-scores.jsonl

Needs mlx-lm and `tokenizers`. The tokenizer is read from tokenizer.json, so no model repo's own
Python runs. --max-tokens must match mix.py's, or the piece ids will not.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
import mix  # noqa: E402

DOC_START = ["<bos>", "<|startoftext|>", "<s>", "<|endoftext|>"]  # as tools/compare_bases.py


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir", help="the base model (MLX), with its tokenizer.json")
    ap.add_argument("--out", default="mix-full/chunk-scores.jsonl")
    ap.add_argument("--max-tokens", type=int, default=1000, help="as mix.py --max-tokens")
    ap.add_argument("--all", action="store_true", help="score every source, not only OCR ones")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm.utils import load_model
    from tokenizers import Tokenizer

    model_dir = Path(args.model_dir).expanduser()
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    start = next((tok.token_to_id(s) for s in DOC_START if tok.token_to_id(s) is not None), None)
    if start is None:
        sys.exit("no start-of-document token found")
    count = mix.token_counter(str(model_dir / "tokenizer.json"))
    ocr = mix.ocr_sources()
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()

    pieces = []
    for lang in ("ja", "en"):
        for line in open(ROOT / "corpus" / f"corpus.{lang}.jsonl", encoding="utf-8"):
            c = json.loads(line)
            if args.all or c["source"] in ocr:
                c["n"] = count(c["text"], lang)
                pieces += [p for p in mix.split(c, args.max_tokens, count) if p["id"] not in done]
    total = sum(p["n"] for p in pieces)
    print(f"{len(pieces):,} pieces to score, {total:,} tokens ({len(done):,} already scored)", flush=True)
    if not pieces:
        return

    model, _ = load_model(model_dir, lazy=True)
    mx.eval(model.parameters())
    model.eval()
    t0, n_done = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for k, p in enumerate(pieces, 1):
            ids = tok.encode(p["text"], add_special_tokens=False).ids
            x = mx.array([start] + ids)[None]
            logits = model(x[:, :-1]).astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            bits = -float(mx.take_along_axis(lp, x[:, 1:, None], axis=-1).sum()) / math.log(2)
            chars = len("".join(p["text"].split()))
            f.write(json.dumps({"id": p["id"], "source": p["source"], "chars": chars, "tokens": len(ids),
                                "bpc": round(bits / max(1, chars), 4)}, ensure_ascii=False) + "\n")
            n_done += len(ids)
            if k % 100 == 0 or k == len(pieces):
                f.flush()
                rate = n_done / (time.time() - t0)
                print(f"  {k:,}/{len(pieces):,} ({rate:.0f} tokens/s, {(total - n_done) / rate / 60:.0f} min left)",
                      flush=True)


if __name__ == "__main__":
    main()
