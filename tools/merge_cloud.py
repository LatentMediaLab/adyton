# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.16.0",
#     "transformers==5.27.1",
#     "peft==0.22.0",
#     "accelerate==1.16.0",
#     "safetensors==0.8.0",
#     "huggingface_hub==2.8.0",
# ]
# ///
"""Merge an Adyton adapter into the full-precision llm-jp-4 8B instruct model on a Hugging Face Jobs GPU,
check the merge, and upload the merged model to a private model repository. tools/cloud.py merge
launches it.

1. The base model is downloaded at its pinned revision: weights, config and tokenizer files only. Its
   Python code (llmjp4_tokenizer.py, llmjp4_harmony.py) is neither downloaded nor run.
2. The adapter (mounted read-only at --adapter) is loaded on it with PEFT, and the logits of the test
   prompts are kept (TESTS: their text and token ids, made on the Mac by the tokenizer the works use).
   Then the adapter is merged into the weights (merge_and_unload) in float32, rounded once to bfloat16,
   and the logits are taken again. The unmerged model is also run in float32, to tell how much of any
   difference is only bfloat16's rounding.
3. The merged weights are saved in bfloat16, with the base's tokenizer files. tokenizer_config.json
   loses its auto_map (the pointer to the base's code, which is left out) and names the standard fast
   tokenizer instead; generation_config.json also stops at <|end|>, as the works do.
4. The saved folder is loaded again as a user would load it (AutoTokenizer, AutoModelForCausalLM, no
   remote code). The chat template must give the test prompts' text and token ids exactly, the logits
   must be the merged model's, and it writes a reply to each test prompt.
5. Only if every check passes is the folder uploaded to --repo, which must already exist and be private.
Results go to --out/merge.json and the job's log."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("tests")
ap.add_argument("--adapter", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--revision", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--message", default="Adyton: the adapter merged into llm-jp-4 8B instruct")
args = ap.parse_args()
t0 = time.time()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
result = {"adapter": args.adapter, "model": args.model, "revision": args.revision, "repo": args.repo}
def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
def save():
    (out / "merge.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

api = HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(args.repo).private, f"{args.repo} is not private: stopping before anything else"
tests = json.loads(Path(args.tests).read_text(encoding="utf-8"))
FILES = ["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
         "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]
base = Path(snapshot_download(args.model, revision=args.revision, allow_patterns=FILES, local_dir="/tmp/base"))
assert not list(base.glob("*.py")), "the base's code was downloaded"
log("base downloaded")

def adapted(dtype):
    m = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, device_map="cuda")
    return PeftModel.from_pretrained(m, args.adapter).eval()

@torch.no_grad()
def logits(m, ids):
    return m(torch.tensor([ids], device="cuda")).logits[0].float()

model = adapted(torch.bfloat16)
before, plain = [], []
for t in tests:
    before.append(logits(model, t["ids"]))
    with model.disable_adapter():
        plain.append(logits(model, t["ids"]))
del model
torch.cuda.empty_cache()
model = adapted(torch.float32)
exact = [logits(model, t["ids"]) for t in tests]  # the unmerged model, hardly rounded
merged = model.merge_and_unload()
for p in merged.parameters():  # the weights only: the rotary embedding's buffers stay in float32, as when loaded
    p.data = p.data.to(torch.bfloat16)
merged.config.dtype = torch.bfloat16
after = [logits(merged, t["ids"]) for t in tests]

def same(xs, ys):
    return sum((x.argmax(-1) == y.argmax(-1)).sum().item() for x, y in zip(xs, ys)) / sum(len(t["ids"]) for t in tests)
diff = max((a - b).abs().max().item() for a, b in zip(before, after))
agree = same(before, after)
moved = sum((a - p).abs().mean().item() for a, p in zip(before, plain)) / len(tests)
result["merge"] = {"max_logit_difference": round(diff, 4), "same_next_token": round(agree, 4),
                   "mean_logit_change_from_the_adapter": round(moved, 4)}
margins = []  # where the two differ: how far apart the unmerged model's two likeliest tokens were (float32)
for a, b, e in zip(before, after, exact):
    top = e.topk(2, dim=-1).values
    margins += (top[:, 0] - top[:, 1])[a.argmax(-1) != b.argmax(-1)].tolist()
error = lambda xs: round(sum((x - e).abs().mean().item() for x, e in zip(xs, exact)) / len(tests), 4)
result["rounding"] = {"unmerged_same_next_token_as_float32": round(same(before, exact), 4),
                      "merged_same_next_token_as_float32": round(same(after, exact), 4),
                      "unmerged_mean_logit_error": error(before), "merged_mean_logit_error": error(after),
                      "changed_tokens": len(margins), "largest_margin_changed": round(max(margins, default=0), 4),
                      "last_token_same": sum((a[-1].argmax() == b[-1].argmax()).item() for a, b in zip(before, after))}
log("rounding:", result["rounding"])
log("merge:", result["merge"])

D = Path("/tmp/merged")
merged.save_pretrained(D, safe_serialization=True, max_shard_size="5GB")
for f in ("tokenizer.json", "special_tokens_map.json", "chat_template.jinja"):
    (D / f).write_bytes((base / f).read_bytes())
tc = json.loads((base / "tokenizer_config.json").read_text(encoding="utf-8"))
tc.pop("auto_map", None)
tc["tokenizer_class"] = "PreTrainedTokenizerFast"
(D / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
gc = json.loads((base / "generation_config.json").read_text(encoding="utf-8"))
gc["eos_token_id"] = [2, 11]  # <|return|>, and <|end|>
(D / "generation_config.json").write_text(json.dumps(gc, indent=2) + "\n", encoding="utf-8")
result["files"] = sorted(p.name for p in D.iterdir())
log("saved:", result["files"])
del model, merged, exact
torch.cuda.empty_cache()

tok = AutoTokenizer.from_pretrained(D)
m2 = AutoModelForCausalLM.from_pretrained(D, dtype=torch.bfloat16, device_map="cuda")
m2.eval()
checks, replies = {}, []
for i, t in enumerate(tests):
    text = tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True,
                                   model_identity=t["identity"]) + "<|channel|>final<|message|>"
    ids = tok(text, add_special_tokens=False).input_ids
    checks[f"{t['name']}: template text"] = text == t["text"]
    checks[f"{t['name']}: token ids"] = ids == t["ids"]
    checks[f"{t['name']}: reloaded logits"] = (logits(m2, t["ids"]) - after[i]).abs().max().item() < 1e-3
    torch.manual_seed(i)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    gen = m2.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.95,
                      repetition_penalty=1.08)
    new = gen[0, inputs.input_ids.shape[1]:]
    replies.append({"name": t["name"], "reply": tok.decode(new, skip_special_tokens=True).strip(),
                    "tokens": len(new), "stopped": new[-1].item() in (2, 11)})
# Until round 11 this was ">= 98% the same next token", but bfloat16 alone changes more than that after round 13:
# the unmerged model agrees with itself in float32 97.3% of the time. So the merge is held to bfloat16's own rounding.
r = result["rounding"]
checks["the merge is as near to float32 as the unmerged model is (mean logit error within 10%)"] = \
    r["merged_mean_logit_error"] <= 1.1 * r["unmerged_mean_logit_error"]
checks["and keeps its next-token choices as well (within 1 point, and >= 95% the same)"] = \
    r["merged_same_next_token_as_float32"] >= r["unmerged_same_next_token_as_float32"] - 0.01 and agree >= 0.95
checks["only near-ties change (the two likeliest within 1 logit)"] = r["largest_margin_changed"] < 1
checks["every reply stops by itself, with words"] = all(r["stopped"] and r["reply"] for r in replies)
result["checks"], result["replies"] = checks, replies
for r in replies:
    log("reply", r["name"], r["tokens"], "tokens:", r["reply"][:160])
failed = [k for k, v in checks.items() if not v]
log("checks:", "all passed" if not failed else f"FAILED: {failed}")
save()
if failed:
    sys.exit(1)

assert api.model_info(args.repo).private
api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=str(D), commit_message=args.message)
result["uploaded"] = sorted(api.list_repo_files(args.repo))
save()
log("uploaded to", args.repo, "(private):", result["uploaded"])
