"""Idempotent patcher: makes PerFit runnable on T4/P100-class GPUs and adds pilot knobs.

Env vars (all optional):
  PERFIT_DTYPE        base-model dtype: bfloat16 | float16 | float32   (default bfloat16 = repo default)
  PERFIT_PARAM_DTYPE  dtype of trainable intervention params           (default bfloat16)
  PERFIT_FP16         "1" -> HF Trainer uses fp16 AMP instead of bf16  (for T4)
  PERFIT_MAX_S1       cap on stage-1 training samples                  (default: all)
  PERFIT_MAX_USERS    cap on stage-2 users                             (default: all)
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
