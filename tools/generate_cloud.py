# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.16.0",
#     "transformers==5.27.1",
#     "accelerate==1.16.0",
#     "safetensors==0.8.0",
#     "numpy==2.5.5",
# ]
# ///
"""Generation on a GPU, run as a Hugging Face Job by tools/rate_cloud.py: a model's continuations of
prompts that were rendered and tokenized beforehand. Only the weights and config are loaded here (no
tokenizer, no code from the model's repository, and no attention kernel from the Hub: sdpa), and only token
ids come back. Rendering the chat template, decoding and reading the answers is done locally.

    uv run generate_cloud.py prompts.jsonl --out /data/out --model REPO --revision SHA

prompts.jsonl: one {"id": ..., "ids": [...]} per line. Writes to --out: run.json, generations.jsonl
({"id", "sample", "tokens", "finished"}: finished is false when max_new_tokens ran out first), written
chunk by chunk so a timeout loses only the chunk in progress, and done.json at the end. Continuous
batching (transformers' generate_batch): a sequence that ends makes room for the next."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import GenerationConfig, LlamaForCausalLM
from transformers.generation.configuration_utils import ContinuousBatchingConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--samples", type=int, default=1, help="continuations of each prompt")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--eos", default="2,13", help="ids that end a continuation (default: <|return|> and <|call|>)")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=400, help="continuations per generate_batch call")
    ap.add_argument("--limit", type=int, help="only the first N prompts (a test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cpu, to try the script on a small model")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][: args.limit]
    todo = [(p["id"], s, p["ids"]) for s in range(args.samples) for p in prompts]
    done_path = out / "generations.jsonl"
    seen = set()
    if done_path.exists():  # a rerun into the same folder carries on
        seen = {(g["id"], g["sample"]) for g in map(json.loads, open(done_path, encoding="utf-8"))}
    todo = [t for t in todo if (t[0], t[1]) not in seen]
    eos = [int(x) for x in args.eos.split(",")]

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tic = time.monotonic()
    model = LlamaForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=getattr(torch, args.dtype),
                                             attn_implementation="sdpa").to(args.device).eval()
    loaded = time.monotonic() - tic
    cuda = args.device.startswith("cuda")
    print(f"loaded {args.model}@{args.revision[:12]} in {loaded:.0f} s; {len(todo)} continuations to write "
          f"({len(seen)} already written)", flush=True)
    (out / "run.json").write_text(json.dumps({**vars(args), "prompts_n": len(prompts), "load_s": round(loaded),
                                              "gpu": torch.cuda.get_device_name(0) if cuda else None}, indent=1))
    # left to itself, generate_batch fetches a flash-attention kernel from the Hub's kernels repository and
    # runs it; it did on the first rating job (27 December 2026). sdpa needs no code from outside.
    batching = ContinuousBatchingConfig(auto_switch_to_flash=False)
    gen = GenerationConfig(do_sample=True, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                           max_new_tokens=args.max_new_tokens, eos_token_id=eos, pad_token_id=args.pad)

    total_tokens, start = 0, time.monotonic()
    for c in range(0, len(todo), args.chunk):
        chunk = todo[c:c + args.chunk]
        tic = time.monotonic()
        with torch.inference_mode():
            results = model.generate_batch([ids for _, _, ids in chunk], generation_config=gen,
                                           continuous_batching_config=batching)
        found = list(results.values())
        if len(found) != len(chunk):
            raise SystemExit(f"chunk {c}: {len(found)} results for {len(chunk)} requests")
        n_tokens = 0
        with open(done_path, "a", encoding="utf-8") as f:
            for (pid, sample, ids), r in zip(chunk, found):
                if list(r.prompt_ids) != list(ids):
                    raise SystemExit(f"chunk {c}: results out of order at {pid}")
                tokens = list(r.generated_tokens)
                n_tokens += len(tokens)
                f.write(json.dumps({"id": pid, "sample": sample, "tokens": tokens,
                                    "finished": bool(tokens) and tokens[-1] in eos,
                                    "error": None if r.error is None else str(r.error)}) + "\n")
        total_tokens += n_tokens
        secs = time.monotonic() - tic
        peak = f", peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if cuda else ""
        print(f"{c + len(chunk)}/{len(todo)}: {n_tokens} tokens in {secs:.0f} s ({n_tokens / secs:.0f} tok/s){peak}",
              flush=True)

    (out / "done.json").write_text(json.dumps({"tokens": total_tokens,
                                               "generate_s": round(time.monotonic() - start)}, indent=1))
    print(f"done: {total_tokens} tokens in {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
