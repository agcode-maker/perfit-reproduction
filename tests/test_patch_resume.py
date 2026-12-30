"""Tests that the patched stage 2 resumes correctly after a crash (no GPU, no torch needed).

Run from the repo root after `bash scripts/setup_perfit.sh`:
    python tests/test_patch_resume.py
Set PERFIT_DIR to point at an unpatched PerFit clone if it is not at third_party/PerFit.
"""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, types
from types import SimpleNamespace

SRC = os.environ.get("PERFIT_DIR", "third_party/PerFit")
PATCH = os.path.join(os.path.dirname(__file__), "..", "scripts", "apply_patch.py")

def stub(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

# --- stub the heavy imports so stage2_train.py can be imported on a laptop ---
stub("torch", bfloat16="bf16", float16="fp16", float32="fp32", cuda=SimpleNamespace(empty_cache=lambda: None))
stub("pyreft", ReftDataCollator=object, parse_positions=lambda *a, **k: None)
stub("transformers", AutoModelForCausalLM=object, AutoTokenizer=object, TrainingArguments=object)
stub("datasets", Dataset=object)
stub("lib"); stub("lib.reft_module", LampReftGenerationDataset=object, GlobalLocalUnOrthIterativeLoreftIntervention=object)
stub("lib.utils", extractors={}, get_first_k_tokens=lambda *a, **k: None, name2taskid={})

def load_patched_stage2():
    tmp = tempfile.mkdtemp()
    work = os.path.join(tmp, "PerFit"); shutil.copytree(SRC, work, ignore=shutil.ignore_patterns(".git"))
    subprocess.run([sys.executable, PATCH, work], check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location("stage2_patched", os.path.join(work, "train", "stage2_train.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def make_trainer(mod, run_dir, crash_at=None, n_users=5):
    T = mod.Trainer; t = T.__new__(T)
    t.args = SimpleNamespace(run_dir=run_dir); t.pred_all = []; t.test_data = list(range(n_users))
    t.called = []
    def fake_process_user(index):
        if index == crash_at: raise RuntimeError("simulated Colab disconnect")
        t.called.append(index)
        t.pred_all.extend([{"id": f"u{index}-q0", "output": "a"}, {"id": f"u{index}-q1", "output": "b"}])
    t.process_user = fake_process_user
    t.save_predictions = lambda: "saved"
    t._load_partial()
    return t

mod = load_patched_stage2()
run_dir = tempfile.mkdtemp()

# first attempt crashes while processing user 3
t1 = make_trainer(mod, run_dir, crash_at=3)
try:
    t1.run(); raise AssertionError("expected the simulated crash")
except RuntimeError:
    pass
assert t1.called == [0, 1, 2], t1.called
lines = open(os.path.join(run_dir, "predictions.partial.jsonl")).read().strip().split("\n")
assert len(lines) == 3, lines

# also simulate a half-written line left by a hard kill
with open(os.path.join(run_dir, "predictions.partial.jsonl"), "a") as f:
    f.write('{"user_index": 3, "pre')

# second attempt resumes
t2 = make_trainer(mod, run_dir)
assert t2.done_users == {0, 1, 2}, t2.done_users
assert len(t2.pred_all) == 6
t2.run()
assert t2.called == [3, 4], f"only the missing users should be processed, got {t2.called}"
ids = [p["id"] for p in t2.pred_all]
assert ids == [f"u{u}-q{q}" for u in range(5) for q in range(2)], ids
assert len(set(ids)) == len(ids), "duplicate predictions after resume"
print("ALL RESUME TESTS PASSED:", "crash after user 2 -> corrupt tail ignored -> users 3,4 done -> 10 unique ordered predictions")
