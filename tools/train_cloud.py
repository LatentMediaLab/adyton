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

With --kto it trains by KTO (Kahneman-Tversky Optimization, Ethayarajh et al. 2024) instead, on
replies the artist marked keep (desirable) or drop (undesirable), from --init-adapter, which is also
the reference: each reply's reward is its log-probability under the adapter being trained less that
under the starting one. With z, the batch's estimate of how far the policy has moved from the
reference (its rewards on each prompt paired with another record's reply, never below 0, and not
learnt through), a kept reply costs 1 - sigmoid(beta (reward - z)) and a dropped one 1 - sigmoid(beta
(z - reward)), each times its weight. As in TRL's KTOTrainer: no dropout (the model stays in eval
mode, so at the start the policy is the reference exactly), the batch's replies paired with the
batch's previous reply for z (cloud.py build --kto pairs them), summed log-probabilities, and torch's
AdamW. The reference's log-probabilities are computed once, before the first update. --heldout is
checked at the start, middle and end: the mean reward of the kept and the dropped, and how well the
reward tells them apart (AUC); the liturgy's validation loss is reported as before.

With --dpo it trains by DPO (Direct Preference Optimization, Rafailov et al. 2023) on the artist's
choices between two replies to the same words, again from --init-adapter, which is also the
reference: a pair costs -log sigmoid(beta (reward of the chosen reply - reward of the other)), the
rewards as in KTO, with the same eval mode, summed log-probabilities and AdamW. --heldout's pairs are
checked at the start, middle and end (see dpo).
"""
import argparse
import json
import math
import sys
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
    was = model.training
    model.eval()
    per = []
    for x, off in valid:
        s, n = loss_sum(model, x[:max_seq], off, device)
        per.append([s.item(), n])
    model.train(was)
    return sum(s for s, _ in per) / max(1, sum(n for _, n in per)), per


# --- KTO ------------------------------------------------------------------------------------

def labelled(path: str, limit: int | None):
    """A KTO file from cloud.py build --kto: its records, their labels (True: kept), the records that
    pair each prompt with another reply, for z (None in heldout.npz), and the batch size."""
    z = np.load(path, allow_pickle=False)
    n = len(z["starts"]) if limit is None else min(limit, len(z["starts"]))

    def cut(prefix: str):
        ids, starts, lens, offsets = (z[prefix + k] for k in ("ids", "starts", "lens", "offsets"))
        return [(ids[starts[i]:starts[i] + lens[i]], int(offsets[i])) for i in range(n)]
    return cut(""), [bool(v) for v in z["labels"][:n]], cut("kl_") if "kl_ids" in z else None, int(z["batch"])


@torch.no_grad()
def logps(model, rows, max_seq: int, device) -> list[tuple[float, int]]:
    """Each record's summed log-probability from its offset on (the reply), and how many tokens."""
    found = []
    for x, off in rows:
        s, n = loss_sum(model, x[:max_seq], off, device)
        found.append((-s.item(), n))
    return found


def auc(scores, labels) -> float:
    """How often a kept reply scores above a dropped one (ties count half): 0.5 is chance."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def mean(xs) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def kto(args, model, params, valid, out: Path, device, run_info: dict):
    train, labels, pairs, batch = labelled(args.train, args.limit)
    held, held_labels, _, _ = labelled(args.heldout, args.valid_limit) if args.heldout else ([], [], None, 0)
    if any(len(x) > args.max_seq for x, _ in train + pairs + held):
        sys.exit(f"records longer than {args.max_seq} tokens: their replies would be cut")
    model.eval()  # no dropout, as TRL's disable_dropout: at the start the policy is the reference exactly
    tic = time.monotonic()
    ref, ref_pairs, ref_held = (logps(model, rows, args.max_seq, device) for rows in (train, pairs, held))
    print(f"the reference's log-probabilities: {len(train)} replies, {len(pairs)} pairings, {len(held)} held out, "
          f"in {time.monotonic() - tic:.0f} s", flush=True)
    # does the starting adapter already find the kept replies likelier? per token, so length does not decide
    print(f"the reference's log-probability per token, kept against dropped: AUC {auc([s / n for s, n in ref], labels):.3f}"
          + (f" (training), {auc([s / n for s, n in ref_held], held_labels):.3f} (held out)" if held else ""), flush=True)
    nd, nu = sum(labels), len(labels) - sum(labels)
    ratio = args.desirable_weight * nd / max(1e-9, args.undesirable_weight * nu)
    print(f"{nd} kept, {nu} dropped: weighted, {ratio:.2f} kept to 1 dropped (the paper advises 1 to 4/3); "
          f"beta {args.beta}, {batch} replies an update", flush=True)

    updates = len(train) // batch
    decay = max(1, updates - args.warmup)
    lr_at = schedule(args.lr, args.warmup_init, args.warmup, decay, args.lr / 10)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    (out / "run.json").write_text(json.dumps({**run_info, "iters": len(train), "updates": updates, "decay": decay,
                                              "batch": batch, "kept": nd, "dropped": nu}, indent=1))
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    vals = {}

    def evaluate(name: str, step: int):
        tic = time.monotonic()
        loss, per = validate(model, valid, args.max_seq, device)
        model.eval()
        now = logps(model, held, args.max_seq, device)
        r = [a[0] - b[0] for a, b in zip(now, ref_held)]
        vals[name] = {"update": step, "val_loss": loss,
                      "reward_kept": mean([x for x, y in zip(r, held_labels) if y]),
                      "reward_dropped": mean([x for x, y in zip(r, held_labels) if not y]),
                      "auc": auc(r, held_labels),
                      "logp_per_token_change": sum(a[0] - b[0] for a, b in zip(now, ref_held)) / max(1, sum(n for _, n in now))}
        if name == "end":
            vals["pieces"] = per
        (out / "valid.json").write_text(json.dumps(vals))
        v = vals[name]
        print(f"validation ({name}, update {step}): liturgy loss {loss:.3f}; held out: reward of the kept "
              f"{v['reward_kept']:+.2f}, of the dropped {v['reward_dropped']:+.2f}, AUC {v['auc']:.3f}, "
              f"{v['logp_per_token_change']:+.3f} log-probability a token; {time.monotonic() - tic:.0f} s", flush=True)

    evaluate("start", 0)
    window = {"loss": [], "kl": [], "kept": [], "dropped": []}
    start = time.monotonic()
    for u in range(updates):
        idx = range(u * batch, (u + 1) * batch)
        with torch.no_grad():  # z: how far the policy has moved, on mismatched pairs; not learnt through
            moved = [-loss_sum(model, *pairs[i], device)[0].item() - ref_pairs[i][0] for i in idx]
        z = max(0.0, mean(moved))
        for i in idx:
            x, off = train[i]
            reward = -loss_sum(model, x, off, device)[0] - ref[i][0]
            if labels[i]:
                loss = args.desirable_weight * (1 - torch.sigmoid(args.beta * (reward - z)))
            else:
                loss = args.undesirable_weight * (1 - torch.sigmoid(args.beta * (z - reward)))
            (loss / batch).backward()
            window["loss"].append(loss.item())
            window["kept" if labels[i] else "dropped"].append(reward.item())
        window["kl"].append(z)
        lr = lr_at(u)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        step = u + 1
        if step % args.report == 0 or step == updates:
            now = time.monotonic()
            row = {"update": step, "loss": mean(window["loss"]), "kl": mean(window["kl"]),
                   "reward_kept": mean(window["kept"]), "reward_dropped": mean(window["dropped"]), "lr": lr,
                   "elapsed_min": (now - start) / 60, "left_min": (now - start) / step * (updates - step) / 60,
                   "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"update {step}/{updates}: loss {row['loss']:.3f}, z {row['kl']:.2f}, reward of the kept "
                  f"{row['reward_kept']:+.2f}, of the dropped {row['reward_dropped']:+.2f}, lr {lr:.2e}, "
                  f"{row['peak_gb']:.1f} GB, {row['left_min']:.0f} min left", flush=True)
            window = {k: [] for k in window}
        if step % args.save_every == 0:
            model.save_pretrained(out / "adapter-latest")
        if step == updates // 2:
            evaluate("mid", step)
            model.save_pretrained(out / "adapter-mid")
    evaluate("end", updates)
    model.save_pretrained(out / "adapter")
    return updates


# --- DPO ------------------------------------------------------------------------------------

def dpo(args, model, params, valid, out: Path, device, run_info: dict):
    """DPO on the artist's choices between two replies to the same words: the records come in pairs,
    the chosen reply then the other (cloud.py build --dpo), and a pair costs -log sigmoid(beta (reward
    of the chosen - reward of the other)), a reward being as in kto. The model stays in eval mode and
    the reference's log-probabilities are computed once, as in kto. --heldout's pairs are checked at
    the start, middle and end: how often the chosen reply's reward is the higher, by how much, and
    how the chosen replies' own log-probability moves (DPO can lower it while it lowers the other's
    more)."""
    train, labels, _, batch = labelled(args.train, args.limit)
    held, held_labels, _, _ = labelled(args.heldout, args.valid_limit) if args.heldout else ([], [], None, 0)
    train, labels = train[:len(train) // 2 * 2], labels[:len(labels) // 2 * 2]
    held, held_labels = held[:len(held) // 2 * 2], held_labels[:len(held_labels) // 2 * 2]
    if batch % 2 or labels[0::2] != [True] * (len(labels) // 2) or any(labels[1::2]) \
            or held_labels[0::2] != [True] * (len(held_labels) // 2) or any(held_labels[1::2]):
        sys.exit("a DPO file holds pairs, the chosen reply then the other, and whole pairs an update")
    if any(len(x) > args.max_seq for x, _ in train + held):
        sys.exit(f"records longer than {args.max_seq} tokens: their replies would be cut")
    model.eval()
    tic = time.monotonic()
    ref, ref_held = (logps(model, rows, args.max_seq, device) for rows in (train, held))
    print(f"the reference's log-probabilities: {len(train)} replies, {len(held)} held out, "
          f"in {time.monotonic() - tic:.0f} s", flush=True)

    def prefers(found) -> float:  # how often the chosen reply is the likelier a token, so length does not decide
        return mean([(a[0] / a[1]) > (b[0] / b[1]) for a, b in zip(found[0::2], found[1::2])])
    print(f"the reference finds the chosen reply likelier a token in {prefers(ref):.1%} of the pairs (training)"
          + (f", {prefers(ref_held):.1%} (held out)" if held else ""), flush=True)
    pairs_per = batch // 2
    print(f"{len(train) // 2} pairs, {pairs_per} an update; beta {args.beta}", flush=True)

    updates = len(train) // batch
    decay = max(1, updates - args.warmup)
    lr_at = schedule(args.lr, args.warmup_init, args.warmup, decay, args.lr / 10)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    (out / "run.json").write_text(json.dumps({**run_info, "iters": len(train), "updates": updates, "decay": decay,
                                              "batch": batch, "pairs": len(train) // 2}, indent=1))
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    vals = {}

    def evaluate(name: str, step: int):
        tic = time.monotonic()
        loss, per = validate(model, valid, args.max_seq, device)
        model.eval()
        now = logps(model, held, args.max_seq, device)
        r = [a[0] - b[0] for a, b in zip(now, ref_held)]
        margins = [c - o for c, o in zip(r[0::2], r[1::2])]
        vals[name] = {"update": step, "val_loss": loss,
                      "accuracy": mean([m > 0 for m in margins]) if step else float("nan"),
                      "margin": mean(margins), "reward_chosen": mean(r[0::2]), "reward_rejected": mean(r[1::2]),
                      "dpo_loss": mean([-F.logsigmoid(torch.tensor(args.beta * m)).item() for m in margins]),
                      "chosen_logp_per_token_change": sum(r[0::2]) / max(1, sum(n for _, n in now[0::2]))}
        if name == "end":
            vals["pieces"] = per
        (out / "valid.json").write_text(json.dumps(vals))
        v = vals[name]
        print(f"validation ({name}, update {step}): liturgy loss {loss:.3f}; held out: chosen's reward the higher in "
              f"{v['accuracy']:.1%}, margin {v['margin']:+.2f} (chosen {v['reward_chosen']:+.2f}, other "
              f"{v['reward_rejected']:+.2f}), loss {v['dpo_loss']:.3f}, the chosen replies "
              f"{v['chosen_logp_per_token_change']:+.3f} log-probability a token; {time.monotonic() - tic:.0f} s",
              flush=True)

    evaluate("start", 0)
    window = {"loss": [], "chosen": [], "rejected": [], "right": []}
    start = time.monotonic()
    for u in range(updates):
        for i in range(u * batch, (u + 1) * batch, 2):
            chosen = -loss_sum(model, *train[i], device)[0] - ref[i][0]
            other = -loss_sum(model, *train[i + 1], device)[0] - ref[i + 1][0]
            loss = -F.logsigmoid(args.beta * (chosen - other))
            (loss / pairs_per).backward()
            window["loss"].append(loss.item())
            window["chosen"].append(chosen.item())
            window["rejected"].append(other.item())
            window["right"].append(chosen.item() > other.item())
        lr = lr_at(u)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        step = u + 1
        if step % args.report == 0 or step == updates:
            now = time.monotonic()
            row = {"update": step, "loss": mean(window["loss"]), "reward_chosen": mean(window["chosen"]),
                   "reward_rejected": mean(window["rejected"]), "accuracy": mean(window["right"]), "lr": lr,
                   "elapsed_min": (now - start) / 60, "left_min": (now - start) / step * (updates - step) / 60,
                   "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"update {step}/{updates}: loss {row['loss']:.3f}, reward of the chosen {row['reward_chosen']:+.2f}, "
                  f"of the other {row['reward_rejected']:+.2f}, chosen higher {row['accuracy']:.0%}, lr {lr:.2e}, "
                  f"{row['peak_gb']:.1f} GB, {row['left_min']:.0f} min left", flush=True)
            window = {k: [] for k in window}
        if step % args.save_every == 0:
            model.save_pretrained(out / "adapter-latest")
        if step == updates // 2:
            evaluate("mid", step)
            model.save_pretrained(out / "adapter-mid")
    evaluate("end", updates)
    model.save_pretrained(out / "adapter")
    return updates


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
    ap.add_argument("--lr", type=float, help="default 3e-5, or 1e-5 with --kto or --dpo")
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
    ap.add_argument("--kto", action="store_true", help="KTO on kept and dropped replies (train.npz from build --kto), "
                                                       "from --init-adapter, which is also the reference")
    ap.add_argument("--heldout", help="with --kto or --dpo: heldout.npz, the marked replies kept back to check on")
    ap.add_argument("--dpo", action="store_true", help="DPO on the artist's choices between pairs (train.npz from "
                                                       "build --dpo), from --init-adapter, which is also the reference")
    ap.add_argument("--beta", type=float, default=0.1, help="with --kto or --dpo: its beta (default %(default)s)")
    ap.add_argument("--desirable-weight", type=float, default=1.0, help="with --kto: a kept reply's weight")
    ap.add_argument("--undesirable-weight", type=float, default=1.0, help="with --kto: a dropped reply's weight")
    args = ap.parse_args()
    if args.kto and args.dpo:
        sys.exit("--kto or --dpo, not both")
    if args.lr is None:
        args.lr = 1e-5 if args.kto or args.dpo else 3e-5
    if (args.kto or args.dpo) and not args.init_adapter:
        sys.exit("--kto and --dpo start from a trained adapter (--init-adapter), which is also the reference")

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
    print(f"{len(train)} {'replies' if args.kto or args.dpo else 'records'} to train on, {len(valid)} validation pieces",
          flush=True)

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
    if args.kto or args.dpo:
        run_info = {**vars(args), "lora_tensors": len(params), "lora_parameters": n_params, "torch": torch.__version__,
                    "transformers": transformers.__version__, "peft": peft.__version__, "gpu": gpu}
        updates = (dpo if args.dpo else kto)(args, model, params, valid, out, device, run_info)
        (out / "done.json").write_text(json.dumps({"updates": updates, "minutes": (time.monotonic() - began) / 60}))
        print(f"done: {updates} updates, {(time.monotonic() - began) / 60:.0f} min", flush=True)
        return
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
