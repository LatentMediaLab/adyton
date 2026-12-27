# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.16.0",
#     "transformers==5.27.1",
#     "peft==0.22.0",
#     "accelerate==1.16.0",
#     "safetensors==0.8.0",
#     "numpy==2.5.5",
# ]
# ///
"""The full run's LoRA, trained on a Hugging Face Jobs GPU. tools/cloud.py builds the data, sends this
script and the data to a job, and fetches the adapter. This script repeats the pilot's recipe
(tools/pilot.py train, on mlx-lm) on the full-precision instruct model:

- LoRA of rank 16 and scale 20 (PEFT's lora_alpha 320), dropout 0.05, on the seven linear layers of
  all 32 blocks;
- mlx's Adam, which has no bias correction. The learning rate warms up from 1e-7 over 20 updates, then
  decays on a cosine to a tenth;
- one record per batch and an update every 2 records; records cut at 1,024 tokens; one epoch;
- a record with an offset is learnt from that token on (the reply; the seeker's words are context);
  liturgy is learnt whole.

The data arrive already tokenized and in training order (cloud.py build). Nothing is used from the
model repository but its config and weights: no tokenizer, no code of its own.

It writes these to --out:
- log.jsonl: losses, learning rate and speed;
- valid.json: validation loss at the start, middle and end, with each piece's at the end;
- adapter-mid/ and adapter/: the adapter in PEFT's format. cloud.py fetch converts them for mlx-lm.

With --init-adapter it starts from an earlier run's adapter instead of a new LoRA, with a fresh
optimizer and schedule: a second stage of training.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def records(path: str, limit: int | None) -> list[tuple[np.ndarray, int]]:
    z = np.load(path, allow_pickle=False)
    ids, starts, lens, offsets = z["ids"], z["starts"], z["lens"], z["offsets"]
    n = len(starts) if limit is None else min(limit, len(starts))
    return [(ids[starts[i]:starts[i] + lens[i]], int(offsets[i])) for i in range(n)]


def schedule(lr: float, init: float, warmup: int, decay: int, end: float):
    """The learning rate for an update, given the updates before it, as mlx-lm builds it:
    join_schedules([linear_schedule(init, lr, warmup), cosine_decay(lr, decay, end)], [warmup + 1])."""
    def at(step: int) -> float:
        if step < warmup + 1:
            s = min(step, warmup)
            return lr if s == warmup else init + s * (lr - init) / warmup
        s = min(step - warmup - 1, decay)
        return end + 0.5 * (1 + math.cos(math.pi * s / decay)) * (lr - end)
    return at


class MlxAdam:
    """mlx.optimizers.Adam as the pilot used it: bias_correction=False, which makes the early updates
    larger than torch's Adam would (about 3 times at update 100, 1.3 at 1,000)."""

    def __init__(self, params, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, lr: float):
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]
        torch._foreach_mul_(self.m, self.b1)
        torch._foreach_add_(self.m, g, alpha=1 - self.b1)
        torch._foreach_mul_(self.v, self.b2)
        torch._foreach_addcmul_(self.v, g, g, value=1 - self.b2)
        denom = torch._foreach_sqrt(self.v)
        torch._foreach_add_(denom, self.eps)
        torch._foreach_addcdiv_(self.params, self.m, denom, value=-lr)
        for p in self.params:
            p.grad = None


def loss_sum(model, x: np.ndarray, offset: int, device) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy of the tokens from max(offset, 1) on, and how many there are. Logits are
    computed only for the positions that predict them."""
    k = max(offset, 1)
    t = torch.from_numpy(x.astype(np.int64)).to(device)[None]
    logits = model(input_ids=t, logits_to_keep=len(x) - k + 1).logits[0, :-1].float()
    return F.cross_entropy(logits, t[0, k:], reduction="sum"), len(x) - k


@torch.no_grad()
def validate(model, valid, max_seq: int, device) -> tuple[float, list[list[float]]]:
    """Token-weighted mean loss, as mlx-lm's evaluate, and each piece's [summed loss, tokens]."""
    model.eval()
    per = []
    for x, off in valid:
        s, n = loss_sum(model, x[:max_seq], off, device)
        per.append([s.item(), n])
    model.train()
    return sum(s for s, _ in per) / max(1, sum(n for _, n in per)), per


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("train", help="train.npz from cloud.py build")
    ap.add_argument("valid", help="valid.npz from cloud.py build")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="llm-jp/llm-jp-4-8b-instruct")
    ap.add_argument("--revision", required=True, help="the model repository's commit, so the run can be repeated")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=20, help="updates")
    ap.add_argument("--warmup-init", type=float, default=1e-7)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="train on only the first N records (a test)")
    ap.add_argument("--valid-limit", type=int, help="validate on only the first N pieces (a test)")
    ap.add_argument("--grad-checkpoint", action="store_true", help="less memory, slower (not needed on 80 GB)")
    ap.add_argument("--report", type=int, default=10, help="updates between log lines")
    ap.add_argument("--save-every", type=int, default=1000, help="updates between saves of adapter-latest/")
    ap.add_argument("--device", default="cuda", help="cpu only to try the script on a tiny model")
    ap.add_argument("--init-adapter", help="a PEFT adapter folder to start from (a second stage), not a new LoRA")
    args = ap.parse_args()

    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaForCausalLM

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else args.device
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, {gpu}",
          flush=True)

    train = records(args.train, args.limit)
    valid = records(args.valid, args.valid_limit)
    print(f"{len(train)} records to train on, {len(valid)} validation pieces", flush=True)

    began = time.monotonic()
    # the concrete class, not an Auto one: the repository's own code (llmjp4_*.py) is never loaded
    model = LlamaForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                             attn_implementation="sdpa", device_map=args.device)
    model.config.use_cache = False
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * args.scale, lora_dropout=args.dropout, target_modules=TARGETS,
        bias="none", task_type="CAUSAL_LM"))
    if args.init_adapter:  # carry on from an earlier run's adapter: its weights, a fresh optimizer and schedule
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = load_file(str(Path(args.init_adapter) / "adapter_model.safetensors"))
        result = set_peft_model_state_dict(model, state)
        if result.unexpected_keys or len(state) != 448:
            raise SystemExit(f"{args.init_adapter}: {len(state)} tensors, {len(result.unexpected_keys)} not placed")
        moved = max(p.abs().max().item() for n, p in model.named_parameters() if "lora_B" in n)
        print(f"started from {args.init_adapter}: {len(state)} tensors, largest lora_B weight {moved:.4f}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    dtypes = sorted({str(p.dtype) for p in params})
    print(f"loaded in {time.monotonic() - began:.0f} s; {len(params)} LoRA tensors, {n_params / 1e6:.3f}M "
          f"parameters ({', '.join(dtypes)})", flush=True)
    model.train()

    iters = len(train)
    updates = iters // args.grad_accum
    decay = max(1, updates - args.warmup)
    lr_at = schedule(args.lr, args.warmup_init, args.warmup, decay, args.lr / 10)
    opt = MlxAdam(params)
    (out / "run.json").write_text(json.dumps({**vars(args), "iters": iters, "updates": updates, "decay": decay,
                                              "lora_tensors": len(params), "lora_parameters": n_params,
                                              "torch": torch.__version__, "transformers": transformers.__version__,
                                              "peft": peft.__version__, "gpu": gpu},
                                             indent=1))
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    vals = {}

    def evaluate(name: str, it: int):
        tic = time.monotonic()
        loss, per = validate(model, valid, args.max_seq, device)
        vals[name] = {"it": it, "val_loss": loss}
        if name == "end":
            vals["pieces"] = per
        (out / "valid.json").write_text(json.dumps(vals))
        print(f"validation ({name}, iteration {it}): {loss:.3f} in {time.monotonic() - tic:.0f} s", flush=True)

    evaluate("start", 0)
    step, window, window_n, learnt, skipped = 0, 0.0, 0, 0, 0
    tic = start = time.monotonic()
    for it, (x, off) in enumerate(train, 1):
        x = x[:args.max_seq]
        if max(off, 1) >= len(x):  # nothing of it left to learn after the cut
            skipped += 1
        else:
            s, n = loss_sum(model, x, off, device)
            loss = s / n
            (loss / args.grad_accum).backward()
            window += loss.item()
            window_n += 1
            learnt += n
        if it % args.grad_accum == 0:
            lr = lr_at(step)
            opt.step(lr)
            step += 1
            if step % args.report == 0 or step == updates:
                now = time.monotonic()
                left = (now - start) / it * (iters - it)
                row = {"update": step, "it": it, "loss": window / max(1, window_n), "lr": lr,
                       "learnt_tokens_per_s": learnt / (now - tic), "elapsed_min": (now - start) / 60,
                       "left_min": left / 60,
                       "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"update {step}/{updates}: loss {row['loss']:.3f}, lr {lr:.2e}, "
                      f"{row['learnt_tokens_per_s']:.0f} tok/s, {row['peak_gb']:.1f} GB, "
                      f"{row['left_min']:.0f} min left", flush=True)
                window, window_n, learnt, tic = 0.0, 0, 0, now
            if step % args.save_every == 0:
                model.save_pretrained(out / "adapter-latest")
        if it == iters // 2:
            evaluate("mid", it)
            model.save_pretrained(out / "adapter-mid")
    evaluate("end", iters)
    model.save_pretrained(out / "adapter")
    (out / "done.json").write_text(json.dumps({"iters": iters, "updates": step, "skipped": skipped,
                                               "minutes": (time.monotonic() - began) / 60,
                                               **{k: v["val_loss"] for k, v in vals.items() if k != "pieces"}}))
    print(f"done: {step} updates, {skipped} records skipped, {(time.monotonic() - began) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
