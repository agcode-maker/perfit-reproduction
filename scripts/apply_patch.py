"""Idempotent patcher (v2): makes PerFit runnable on T4/P100-class GPUs, adds pilot knobs,
gradient accumulation, a resumable stage 2, and two evaluation modes (v3):
  PERFIT_STAGE1_ONLY=1  stage 2 skips per-user training: generate with the stage-1 checkpoint as is (paper Table 4 'Stage 1 only')
  PERFIT_ZERO_SHOT=1    no interventions at all: plain base-model generation with the same prompt and sampling settings
                        (still pass a --task_reft path; it is not loaded in this mode)

Env vars (all optional):
  PERFIT_DTYPE        base-model dtype: bfloat16 | float16 | float32   (default bfloat16 = repo default)
  PERFIT_PARAM_DTYPE  dtype of trainable intervention params           (default bfloat16)
  PERFIT_FP16         "1" -> HF Trainer uses fp16 AMP instead of bf16  (for T4)
  PERFIT_MAX_S1       cap on stage-1 training samples                  (default: all)
  PERFIT_MAX_USERS    cap on stage-2 users                             (default: all)
  PERFIT_GRAD_ACCUM   gradient accumulation steps, both stages         (default: 1)
                      effective batch = --batch_size x PERFIT_GRAD_ACCUM

Stage 2 appends each finished user to <run_dir>/predictions.partial.jsonl and skips users already
in that file on restart. Keep run_dir on Google Drive or the file dies with the Colab runtime.
A resumed run is statistically equivalent to, but not bit-identical with, an uninterrupted one.
"""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
MARK = "# [perfit-patch]"

def patch(path, fn):
    p = root / path
    s = p.read_text()
    if MARK in s:
        print(f"skip (already patched): {path}"); return
    s2 = fn(s)
    assert s2 != s, f"nothing changed in {path}"
    p.write_text(s2); print(f"patched: {path}")

HDR = (f"{MARK}\nimport os as _os, torch as _torch\n"
       "_DT = getattr(_torch, _os.environ.get('PERFIT_DTYPE', 'bfloat16'))\n"
       "_PDT = getattr(_torch, _os.environ.get('PERFIT_PARAM_DTYPE', 'bfloat16'))\n"
       "_FP16 = _os.environ.get('PERFIT_FP16', '0') == '1'\n")

def train_common(s):
    s = HDR + s
    s = s.replace("torch_dtype=torch.bfloat16", "torch_dtype=_DT")
    s = s.replace("bf16=True,", "bf16=not _FP16, fp16=_FP16,")
    return s

def stage1(s):
    s = train_common(s)
    s = s.replace("        return rows\n",
                  "        _cap = int(_os.environ.get('PERFIT_MAX_S1', '0'))\n"
                  "        if _cap: rows = rows[:_cap]\n        return rows\n", 1)
    return s

def stage2(s):
    s = train_common(s)
    s = s.replace("        for idx in range(len(self.test_data)):",
                  "        _n = int(_os.environ.get('PERFIT_MAX_USERS', '0')) or len(self.test_data)\n"
                  "        for idx in range(min(_n, len(self.test_data))):", 1)
    return s

def reft(s):
    s = HDR + s
    return s.replace("torch.bfloat16", "_PDT")

patch("train/stage1_train.py", stage1)
patch("train/stage2_train.py", stage2)
patch("lib/reft_module.py", reft)

# ---- v2 additions (separate marker so they apply on top of an already v1-patched tree) ----
MARK2 = "# [perfit-patch-v2]"
GA_OLD = "gradient_accumulation_steps=1,"
GA_NEW = "gradient_accumulation_steps=int(_os.environ.get('PERFIT_GRAD_ACCUM', '1')),"

def patch2(path, fn):
    p = root / path
    s = p.read_text()
    if MARK2 in s:
        print(f"skip (v2 already applied): {path}"); return
    s2 = fn(s)
    assert s2 != s, f"nothing changed in {path}"
    p.write_text(s2 + f"\n{MARK2}\n"); print(f"patched v2: {path}")

def one(s, old, new):
    assert s.count(old) == 1, f"expected exactly one match for: {old[:60]!r}, found {s.count(old)}"
    return s.replace(old, new)

def stage1_v2(s):
    return one(s, GA_OLD, GA_NEW)

LOAD_PARTIAL = """
    def _load_partial(self):
        self.partial_path = os.path.join(self.args.run_dir, "predictions.partial.jsonl")
        self.done_users = set()
        if not os.path.exists(self.partial_path):
            return
        with open(self.partial_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break  # half-written last line from a crash: ignore it, that user is redone
                self.done_users.add(rec["user_index"])
                self.pred_all.extend(rec["preds"])
        print(f"RESUME: {len(self.done_users)} users already done", flush=True)

    def run(self):"""

def stage2_v2(s):
    s = one(s, GA_OLD, GA_NEW)
    s = one(s, "        self.extract_article = extractors[self.args.task_name]\n",
               "        self.extract_article = extractors[self.args.task_name]\n        self._load_partial()\n")
    s = one(s, "    def run(self):", LOAD_PARTIAL)
    s = one(s, "            self.process_user(idx)\n",
"""            if idx in self.done_users:
                continue
            _n0 = len(self.pred_all)
            self.process_user(idx)
            _rec = {"user_index": idx, "preds": self.pred_all[_n0:]}
            with open(self.partial_path, "a") as _f:
                _f.write(json.dumps(_rec) + "\\n"); _f.flush(); os.fsync(_f.fileno())
""")
    return s

patch2("train/stage1_train.py", stage1_v2)
patch2("train/stage2_train.py", stage2_v2)

# ---- v3 additions: ablation / baseline modes for stage 2 ----
MARK3 = "# [perfit-patch-v3]"

def patch3(path, fn):
    p = root / path
    s = p.read_text()
    if MARK3 in s:
        print(f"skip (v3 already applied): {path}"); return
    s2 = fn(s)
    assert s2 != s, f"nothing changed in {path}"
    p.write_text(s2 + f"\n{MARK3}\n"); print(f"patched v3: {path}")

GEN_BASE = """    def _generate_base(self, prompt_text):
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            with torch.autocast(device_type="cuda"):
                out = self.base_model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.1,
                                               top_k=10, top_p=0.9, eos_token_id=self.tokenizer.eos_token_id,
                                               pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)

    def process_user(self, index):
        if _os.environ.get('PERFIT_ZERO_SHOT', '0') == '1':
            prompts, ids = self.prepare_test_data(self.test_data[index])
            for prompt, qid in zip(prompts, ids):
                self.pred_all.append({"id": qid, "output": strip_prompt(self._generate_base(prompt), prompt)})
            return
"""

def stage2_v3(s):
    s = one(s, "        trainer.train()\n",
               "        if _os.environ.get('PERFIT_STAGE1_ONLY', '0') != '1':\n            trainer.train()\n")
    s = one(s, "    def process_user(self, index):\n", GEN_BASE)
    return s

patch3("train/stage2_train.py", stage2_v3)
