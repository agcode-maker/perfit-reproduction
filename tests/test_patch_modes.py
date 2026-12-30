"""Tests the stage-1-only and zero-shot modes of the patched stage 2 (no GPU needed).
Run from the repo root after scripts/setup_perfit.sh:  python tests/test_patch_modes.py"""
import contextlib, importlib.util, os, shutil, subprocess, sys, tempfile, types
from types import SimpleNamespace

SRC = os.environ.get("PERFIT_DIR", "third_party/PerFit")
PATCH = os.path.join(os.path.dirname(__file__), "..", "scripts", "apply_patch.py")

def stub(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

class FakeReft:
    interventions = {}
    def __init__(self): self.model = SimpleNamespace(eval=lambda: None)
    def set_device(self, d): pass

class FakeTensor:
    def to(self, device): return self

class FakeTokenizer:
    eos_token_id = 0; pad_token_id = 0
    def __call__(self, text, return_tensors=None): return {"input_ids": FakeTensor(), "attention_mask": FakeTensor()}
    def decode(self, ids, skip_special_tokens=True): return "PROMPT comedy"

load_calls, train_calls, gen_calls, fresh_calls = [], [], [], []
stub("torch", bfloat16="bf16", float16="fp16", float32="fp32", manual_seed=lambda s: None, no_grad=contextlib.nullcontext,
     autocast=lambda **k: contextlib.nullcontext(), cuda=SimpleNamespace(empty_cache=lambda: None))
stub("pyreft", ReftDataCollator=object, parse_positions=lambda *a, **k: None,
     ReftModel=SimpleNamespace(load=lambda *a, **k: (load_calls.append(a), FakeReft())[1]),
     ReftConfig=lambda representations: SimpleNamespace(representations=representations),
     get_reft_model=lambda base, cfg: (fresh_calls.append(cfg), FakeReft())[1])
stub("transformers", AutoModelForCausalLM=object, AutoTokenizer=object, TrainingArguments=object)
stub("datasets", Dataset=object)
stub("lib"); stub("lib.reft_module", LampReftGenerationDataset=object, GlobalLocalUnOrthIterativeLoreftIntervention=object)
stub("lib.utils", extractors={}, get_first_k_tokens=lambda *a, **k: None, name2taskid={},
     strip_prompt=lambda full, prompt: full[len(prompt):] if full.startswith(prompt) else full)

def load_patched():
    tmp = tempfile.mkdtemp(); work = os.path.join(tmp, "PerFit")
    shutil.copytree(SRC, work, ignore=shutil.ignore_patterns(".git"))
    for _ in range(2):                      # second run must be a no-op (idempotent)
        subprocess.run([sys.executable, PATCH, work], check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location("stage2_v3", os.path.join(work, "train", "stage2_train.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

mod = load_patched()

def make():
    t = mod.Trainer.__new__(mod.Trainer)
    t.args = SimpleNamespace(task_reft="/does/not/matter", seed=42); t.intervene_layer = [7, 9, 11]; t.base_model_hidden = 8; t.pred_all = []; t.test_data = ["user0"]
    t.base_model = SimpleNamespace(generate=lambda **kw: (gen_calls.append(kw), [[1, 2, 3]])[1])
    t.tokenizer = FakeTokenizer()
    t.prepare_test_data = lambda ud: (["PROMPT"], ["q1"])
    t.prepare_training_data = lambda ud: []; t.create_dataset = lambda rows: None
    t.create_trainer = lambda m, d: SimpleNamespace(train=lambda: train_calls.append(1))
    t.generate_response = lambda m, p: "PROMPT blue"
    return t

# 1) default: personal training runs and the checkpoint is loaded
for k in ("PERFIT_STAGE1_ONLY", "PERFIT_ZERO_SHOT"): os.environ.pop(k, None)
t = make(); t.process_user(0)
assert train_calls == [1] and len(load_calls) == 1 and t.pred_all == [{"id": "q1", "output": "blue"}], (train_calls, load_calls, t.pred_all)

# 2) stage-1-only: loads the checkpoint, generates, never trains
os.environ["PERFIT_STAGE1_ONLY"] = "1"; train_calls.clear(); load_calls.clear()
t = make(); t.process_user(0)
assert train_calls == [] and len(load_calls) == 1 and t.pred_all[0]["output"] == "blue"

# 3) zero-shot: no checkpoint load, no training, plain base-model generate() with the paper's sampling settings
os.environ.pop("PERFIT_STAGE1_ONLY"); os.environ["PERFIT_ZERO_SHOT"] = "1"; train_calls.clear(); load_calls.clear()
t = make(); t.process_user(0)
assert load_calls == [] and train_calls == [] and len(gen_calls) == 1
assert gen_calls[0]["do_sample"] is True and gen_calls[0]["temperature"] == 0.1 and gen_calls[0]["max_new_tokens"] == 200
assert t.pred_all == [{"id": "q1", "output": "comedy"}], t.pred_all
# 4) fresh-rank (stage-2-only ablation): no checkpoint load, a new model is built per user, training runs
os.environ.pop("PERFIT_ZERO_SHOT"); os.environ["PERFIT_FRESH_RANK"] = "64"; train_calls.clear(); load_calls.clear()
mod.GlobalLocalUnOrthIterativeLoreftIntervention = lambda **kw: SimpleNamespace(**kw)
t = make(); t.base_model.config = SimpleNamespace(hidden_size=8); t.process_user(0)
assert load_calls == [] and train_calls == [1] and len(fresh_calls) == 1
reps = fresh_calls[0].representations
assert [r["layer"] for r in reps] == [7, 9, 11] and all(r["low_rank_dimension"] == 64 for r in reps)
assert all(r["intervention"].update_local is False and r["intervention"].low_rank_dimension == 64 for r in reps)
os.environ.pop("PERFIT_FRESH_RANK")
print("ALL MODE TESTS PASSED: default trains; stage-1-only skips training; zero-shot skips the checkpoint and uses the base model; fresh-rank builds a new rank-R model")
