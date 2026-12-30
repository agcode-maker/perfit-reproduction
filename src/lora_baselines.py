"""LoRA-C, LoRA-P and OPPU baselines (paper Appendix D.3 to D.5), trained on the SAME rows and prompt format as PerFit.

  lora_c : ONE LoRA trained on the collective data (the stage-1 users, the 100 test users excluded), q/k/v, 3 epochs,
           used for every test user.                                  (paper: "Collective LoRA")
  lora_p : a fresh LoRA per test user, trained only on that user's history, q/v, 2 epochs.   ("Personalized LoRA")
  oppu   : stage 1 = the LoRA-C adapter merged into the weights, stage 2 = a fresh per-user LoRA on top (q/v, 2 epochs).

Shared settings (D.4/D.5): r=8, alpha=8, dropout 0.05, AdamW lr 1e-4, weight decay 1e-2, warmup 0.1, linear schedule,
grad-clip 0.3, effective batch 16 (micro-batch x accumulation), group_by_length, sampling T=0.1 / top-k 10 / top-p 0.9.

Colab / institute GPU (after scripts/setup_perfit.sh):
  PYTHONPATH=. python -m src.lora_baselines --mode lora_c --model meta-llama/Llama-3.2-1B --out runs/lora_c_seed42 \
         --stage1-adapter runs/stage1_lora_seed42 --seed 42 --dry-run          # 2-minute smoke test first
"""
import argparse, contextlib, json, os, time
from pathlib import Path

IGNORE_INDEX = -100
TASK_IDS = {"movie_tagging": "LaMP_2M", "news_categorize": "LaMP_2N"}
MARKERS = {"movie_tagging": "] description: ", "news_categorize": "] article: "}

# ------------------------------------------------------------------ rows (pure python; identical to upstream)
def get_first_k_tokens(text, k):                       # same as upstream lib/utils.py (word-based)
    return " ".join(str(text).split()[:k])

def extract_article(task, text):
    m = text.find(MARKERS[task])
    if m == -1:
        raise ValueError(f"marker {MARKERS[task]!r} not found")
    return text[m + len(MARKERS[task]):]

def build_stage1_rows(users, task, template):
    """Collective training rows: the QUERIES of the stage-1 users (upstream stage1 process_train_data)."""
    rows = []
    for u in users:
        for s in u["query"]:
            article = get_first_k_tokens(extract_article(task, s["input"]), 768)
            rows.append({"prompt": template["prompt"].format(article),
                         "full_prompt": template["full_prompt"].format(article, s["gold"])})
    return rows

def build_user_rows(user, template):
    """Personal training rows: the PROFILE (history) of one user (upstream stage2 prepare_training_data)."""
    rows = []
    for s in user["profile"]:
        compact = {k: get_first_k_tokens(str(v), 768) for k, v in s.items()}
        rows.append({"prompt": template["OPPU_input"].format(**compact), "full_prompt": template["OPPU_full"].format(**compact)})
    return rows

def build_test(user, task, template):
    """Test prompts and ids for one user (upstream stage2 prepare_test_data)."""
    prompts, ids = [], []
    for s in user["query"]:
        prompts.append(template["prompt"].format(extract_article(task, s["input"]))); ids.append(s["id"])
    return prompts, ids

def tokenize_row(row, tok, cutoff_len):
    """Prompt tokens are masked out of the loss; the answer + EOS are trained on (same as upstream dataset class)."""
    prompt_ids = tok(row["prompt"], max_length=cutoff_len, truncation=True)["input_ids"]
    full_ids = tok(row["full_prompt"] + tok.eos_token, max_length=cutoff_len, truncation=True)["input_ids"]
    labels = list(full_ids)
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = IGNORE_INDEX
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

# ------------------------------------------------------------------ per-user loop with resume (pure python; tested)
def run_per_user(users, process_user, out_dir, limit=None):
    """process_user(idx, user) -> list of {"id", "output"}. Each finished user is appended to predictions.partial.jsonl;
    on restart finished users are skipped (a half-written last line is ignored)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "predictions.partial.jsonl"; done, preds = set(), {}
    if partial.exists():
        for line in partial.read_text().split("\n"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(rec["user_index"]); preds[rec["user_index"]] = rec["preds"]
        print(f"RESUME: {len(done)} users already done", flush=True)
    n = min(limit or len(users), len(users))
    for idx in range(n):
        if idx in done:
            continue
        p = process_user(idx, users[idx]); preds[idx] = p
        with open(partial, "a") as f:
            f.write(json.dumps({"user_index": idx, "preds": p}) + "\n"); f.flush(); os.fsync(f.fileno())
        print(f"user {idx + 1}/{n} done", flush=True)
    return [x for i in range(n) for x in preds[i]]

# ------------------------------------------------------------------ model part (torch + transformers + peft)
def _dtype_flags():
    import torch
    if not torch.cuda.is_available():               # CPU (used only by tests/test_lora_baselines_cpu.py): plain fp32
        return torch.float32, False, False
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    return (torch.bfloat16 if bf16 else torch.float16), bf16, (not bf16)

def load_base(model_name, dtype):
    from transformers import AutoModelForCausalLM
    import torch
    if torch.cuda.is_available():
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="cuda")
    return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

def make_lora(model, targets):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=8, lora_alpha=8, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    for p in pm.parameters():                       # fp16 mixed precision needs fp32 trainable parameters
        if p.requires_grad:
            p.data = p.data.float()
    return pm

def train(model, tok, rows, a, epochs, seed, out_dir):
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    _, bf16, fp16 = _dtype_flags()
    tok.padding_side = "right"
    ds = Dataset.from_list([tokenize_row(r, tok, a.cutoff_len) for r in rows])
    args = TrainingArguments(output_dir=str(out_dir), per_device_train_batch_size=a.micro_batch, gradient_accumulation_steps=a.grad_accum,
                             num_train_epochs=epochs, learning_rate=1e-4, weight_decay=1e-2, warmup_ratio=0.1, lr_scheduler_type="linear",
                             max_grad_norm=0.3, bf16=bf16, fp16=fp16, group_by_length=True, save_strategy="no", report_to=[],
                             seed=seed, remove_unused_columns=False, logging_steps=50, disable_tqdm=True)
    Trainer(model=model, args=args, train_dataset=ds,
            data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, return_tensors="pt", padding=True)).train()

def generate(model, tok, prompts, batch_size=8, max_new_tokens=200):
    import torch
    dtype, _, _ = _dtype_flags()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval(); out = []
    for b in range(0, len(prompts), batch_size):
        chunk = prompts[b:b + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        enc = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}   # drop e.g. token_type_ids
        amp = torch.autocast(device_type="cuda", dtype=dtype) if model.device.type == "cuda" else contextlib.nullcontext()
        with torch.no_grad(), amp:
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.1, top_k=10, top_p=0.9,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        out += [t.strip() for t in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out

# ------------------------------------------------------------------ orchestration
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["lora_c", "lora_p", "oppu"]); ap.add_argument("--task", default="movie_tagging", choices=list(TASK_IDS))
    ap.add_argument("--model", required=True); ap.add_argument("--perfit-dir", default="third_party/PerFit"); ap.add_argument("--out", required=True)
    ap.add_argument("--stage1-adapter", help="dir to load/save the collective LoRA (shared by lora_c and oppu)")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--micro-batch", type=int, default=8); ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--stage1-epochs", type=int, default=3); ap.add_argument("--personal-epochs", type=int, default=2)
    ap.add_argument("--stage1-targets", default="q_proj,k_proj,v_proj"); ap.add_argument("--personal-targets", default="q_proj,v_proj")
    ap.add_argument("--cutoff-len", type=int, default=2048); ap.add_argument("--limit-users", type=int); ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="tiny smoke test: 32 stage-1 rows, 1 epoch, 2 users")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, set_seed
    from peft import PeftModel
    pdir = Path(a.perfit_dir); template = json.load(open(pdir / "configs/prompt.json"))[a.task]
    others = json.load(open(pdir / "data" / a.task / "user_others.json")); test = json.load(open(pdir / "data" / a.task / "user_top_100_history.json"))
    if a.dry_run:
        a.limit_users, a.stage1_epochs, a.personal_epochs = 2, 1, 1
    dtype, _, _ = _dtype_flags(); tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    set_seed(a.seed); t0 = time.time()

    base = load_base(a.model, dtype)
    if a.mode in ("lora_c", "oppu"):                             # --- collective stage ---
        adapter = Path(a.stage1_adapter or out / "stage1_adapter")
        if not (adapter / "adapter_config.json").exists():
            rows = build_stage1_rows(others, a.task, template); rows = rows[:32] if a.dry_run else rows
            print(f"stage 1: {len(rows)} rows, {a.stage1_epochs} epochs", flush=True)
            pm = make_lora(base, a.stage1_targets.split(",")); train(pm, tok, rows, a, a.stage1_epochs, a.seed, out / "tmp_stage1")
            pm.save_pretrained(adapter); base = pm.unload()      # back to the plain base weights; the adapter lives on disk
            del pm; torch.cuda.empty_cache()
            print(f"stage 1 done {time.time() - t0:.0f}s", flush=True)
        if a.mode == "lora_c":
            model = PeftModel.from_pretrained(base, adapter)
        else:                                                    # OPPU: merge the collective LoRA into the weights
            model = PeftModel.from_pretrained(base, adapter).merge_and_unload(); base = model

    def process_user(idx, user):
        set_seed(a.seed * 1000 + idx)                            # per-user seed: a resumed run is statistically identical
        prompts, ids = build_test(user, a.task, template)
        nonlocal base
        if a.mode == "lora_c":
            texts = generate(model, tok, prompts, a.gen_batch)
        else:                                                    # fresh personal LoRA on the base (lora_p) or merged (oppu) weights
            pm = make_lora(base, a.personal_targets.split(","))
            train(pm, tok, build_user_rows(user, template), a, a.personal_epochs, a.seed * 1000 + idx, out / "tmp_user")
            texts = generate(pm, tok, prompts, a.gen_batch)
            base = pm.unload()                                   # remove the personal LoRA, keep the (merged) weights
            del pm; torch.cuda.empty_cache()
        return [{"id": i, "output": t} for i, t in zip(ids, texts)]

    preds = run_per_user(test, process_user, out, limit=a.limit_users)
    (out / "predictions.json").write_text(json.dumps({"task": TASK_IDS[a.task], "mode": a.mode, "model": a.model, "golds": preds}))
    print(f"{a.mode}: {len(preds)} predictions in {time.time() - t0:.0f}s -> {out / 'predictions.json'}")

if __name__ == "__main__":
    main()