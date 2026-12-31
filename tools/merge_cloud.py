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
   Then the adapter is merged into the weights (merge_and_unload), and the logits are taken again.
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

model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

@torch.no_grad()
def logits(m, ids):
    return m(torch.tensor([ids], device="cuda")).logits[0].float()

before, plain = [], []
for t in tests:
    before.append(logits(model, t["ids"]))
    with model.disable_adapter():
        plain.append(logits(model, t["ids"]))
merged = model.merge_and_unload()
after = [logits(merged, t["ids"]) for t in tests]
diff = max((a - b).abs().max().item() for a, b in zip(before, after))
agree = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(before, after)) / sum(len(t["ids"]) for t in tests)
moved = sum((a - p).abs().mean().item() for a, p in zip(before, plain)) / len(tests)
result["merge"] = {"max_logit_difference": round(diff, 4), "same_next_token": round(agree, 4),
                   "mean_logit_change_from_the_adapter": round(moved, 4)}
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
del model, merged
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
checks["the merge keeps the next-token choices (>= 98%)"] = agree >= 0.98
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
