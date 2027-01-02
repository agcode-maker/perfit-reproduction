"""Tests scripts/run_perfit.py with stub training scripts but the REAL upstream evaluator and real LaMP-2M gold labels (no GPU).
Run: PERFIT_DIR=<PerFit dir> python3 -I tests/test_run_perfit.py"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = os.environ.get("PERFIT_DIR", str(HERE / "third_party" / "PerFit"))
tmp = Path(tempfile.mkdtemp())
fake = tmp / "PerFit"
shutil.copytree(SRC, fake, ignore=shutil.ignore_patterns(".git"))
(fake / "train" / "stage1_train.py").write_text('''
import argparse, os, json, sys
p = argparse.ArgumentParser(); [p.add_argument(f"--{k}") for k in "task_name model_name model_path run_dir batch_size max_epoch seed low_rank_dimension user_low_rank_dimension intervene_layer positions learning_rate weight_decay warmup_ratio update_local use_alpha".split()]
p.add_argument("--share_weights", action="store_true"); a = p.parse_args()
d = os.path.join(a.run_dir, "ckpt", f"k0-{a.task_name}-{a.task_name}-task_reft_ckpt"); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "x"), "w").write("w"); json.dump({k: v for k, v in os.environ.items() if k.startswith("PERFIT_")}, open(os.path.join(a.run_dir, "env.json"), "w"))
open(os.path.join(a.run_dir, "argv.json"), "w").write(json.dumps(sys.argv[1:]))
''')
(fake / "train" / "stage2_train.py").write_text('''
import argparse, os, json, sys
p = argparse.ArgumentParser(); [p.add_argument(f"--{k}") for k in "task_name model_name model_path run_dir batch_size max_epoch seed learning_rate weight_decay warmup_ratio intervene_layer positions task_reft data_type".split()]
p.add_argument("--share_weights", action="store_true"); a = p.parse_args()
if os.environ.get("CRASH_STAGE2"): sys.exit(3)
gold = json.load(open(f"data/{a.task_name}/user_top_100_history_label.json"))["golds"]
out = [{"id": g["id"], "output": g["output"] if i % 5 else "comedy"} for i, g in enumerate(gold)]
json.dump({"task": "LaMP_2M", "golds": out, "model": a.model_name}, open(os.path.join(a.run_dir, "predictions.json"), "w"))
json.dump({k: v for k, v in os.environ.items() if k.startswith("PERFIT_")}, open(os.path.join(a.run_dir, "env.json"), "w"))
json.dump({"task_reft": a.task_reft}, open(os.path.join(a.run_dir, "argv.json"), "w"))
''')

def run(*args, env=None, ok=True):
    r = subprocess.run([sys.executable, str(HERE / "scripts" / "run_perfit.py"), "--perfit-dir", str(fake), "--out", str(tmp / "runs"),
                        *args], capture_output=True, text=True, env={**os.environ, **(env or {})}, cwd=tmp)
    if ok: assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r

# 1) dry run prints commands and creates nothing
r = run("--name", "main", "--seed", "42", "--dry-run")
assert "stage1_train.py" in r.stdout and "PERFIT_DTYPE" in r.stdout and not (tmp / "runs").exists()

# 2) full run: stage 1 -> stage 2 -> real evaluator; every 5th prediction is replaced by 'comedy'; accuracy must equal an independent count
r = run("--name", "main", "--seed", "42", "--results-dir", str(tmp / "res"))
m = json.load(open(tmp / "runs/main/seed42/run_metrics.json"))
gold = json.load(open(fake / "data/movie_tagging/user_top_100_history_label.json"))["golds"]
exp = sum((g["output"] if i % 5 else "comedy") == g["output"] for i, g in enumerate(gold)) / len(gold)
assert abs(m["accuracy"] - exp) < 1e-9, (m["accuracy"], exp)
assert m["effective_batch_size"] == 16 and m["dtype"] == "float16" and m["param_dtype"] == "float32" and m["stage1_users"] == "all"
assert m["n_predictions"] == m["n_gold"] and "versions" in m and m["precision"] == "fp16"
assert (tmp / "res/main/seed42/predictions.json").exists() and (tmp / "res/main/seed42/run_metrics.json").exists()
env1 = json.load(open(tmp / "runs/main/seed42/stage1/env.json")); assert env1["PERFIT_GRAD_ACCUM"] == "2" and env1["PERFIT_FP16"] == "1"
print("full run ok: accuracy", round(m["accuracy"], 3))

# 3) re-running the same command resumes: stage 1 skipped (stub would rewrite env.json), stage 2 not re-run (crash flag ignored)
(tmp / "runs/main/seed42/stage1/env.json").write_text("SENTINEL")
r = run("--name", "main", "--seed", "42", env={"CRASH_STAGE2": "1"})
assert "already finished" in r.stdout and (tmp / "runs/main/seed42/stage1/env.json").read_text() == "SENTINEL"

# 4) a crash in stage 2 fails loudly and tells you to re-run
r = run("--name", "boom", "--seed", "1", env={"CRASH_STAGE2": "1"}, ok=False)
assert r.returncode != 0 and "re-run the same command" in (r.stdout + r.stderr)

# 5) stage-1-only reusing an existing stage 1: no stage 1 run, task_reft points into the other run, env flag set
run("--name", "s1only", "--seed", "42", "--stage1-only", "--stage1-from", str(tmp / "runs/main/seed42/stage1"))
assert not (tmp / "runs/s1only/seed42/stage1/env.json").exists()
env2 = json.load(open(tmp / "runs/s1only/seed42/stage2/env.json")); assert env2["PERFIT_STAGE1_ONLY"] == "1"
assert json.load(open(tmp / "runs/s1only/seed42/stage2/argv.json"))["task_reft"].endswith("task_reft_ckpt")

# 6) fresh-rank (stage-2-only): no stage 1, env var passed
run("--name", "s2cp", "--seed", "42", "--fresh-rank", "64")
assert not (tmp / "runs/s2cp/seed42/stage1/env.json").exists()
assert json.load(open(tmp / "runs/s2cp/seed42/stage2/env.json"))["PERFIT_FRESH_RANK"] == "64"
mm = json.load(open(tmp / "runs/s2cp/seed42/run_metrics.json"))
assert mm["fresh_rank"] == 64 and mm["personal_rank"] == 64 and mm["collective_rank"] is None          # no stale default ranks
assert mm["stage2_wall_seconds_since_first_start"] is not None and mm["stage2_wall_seconds_since_first_start"] >= mm["stage2_seconds"] - 1

# 7) cold start + layer sweep + bf16 flags reach the scripts
run("--name", "cold", "--seed", "42", "--s1-users", "10", "--s1-user-seed", "3", "--layers", "4", "--precision", "bf16")
e = json.load(open(tmp / "runs/cold/seed42/stage1/env.json"))
assert e["PERFIT_MAX_S1_USERS"] == "10" and e["PERFIT_S1_USER_SEED"] == "3" and e["PERFIT_DTYPE"] == "bfloat16" and e["PERFIT_FP16"] == "0"
assert json.loads((tmp / "runs/cold/seed42/stage1/argv.json").read_text())[json.loads((tmp / "runs/cold/seed42/stage1/argv.json").read_text()).index("--intervene_layer") + 1] == "4"

# 7b) smoke run with fewer users: both stages run, no metrics file is written
r = run("--name", "smoke", "--seed", "1", "--max-users", "2")
assert "SMOKE RUN" in r.stdout and not (tmp / "runs/smoke/seed1/run_metrics.json").exists()

# 7c) regression: RELATIVE --out / --results-dir (the Wave 1 bug: evaluate() ran in third_party/PerFit and could not find runs/...)
r = subprocess.run([sys.executable, str(HERE / "scripts" / "run_perfit.py"), "--perfit-dir", str(fake), "--name", "rel", "--seed", "5",
                    "--out", "runs_rel", "--results-dir", "res_rel"], capture_output=True, text=True, cwd=tmp)
assert r.returncode == 0, r.stdout[-1200:] + r.stderr[-1200:]
assert (tmp / "runs_rel/rel/seed5/run_metrics.json").exists() and (tmp / "res_rel/rel/seed5/predictions.json").exists()

# 8) nonsense combinations are rejected
assert run("--name", "x", "--seed", "1", "--fresh-rank", "32", "--s1-users", "10", ok=False).returncode != 0
assert run("--name", "x", "--seed", "1", "--stage1-from", "a", "--s1-users", "10", ok=False).returncode != 0
print("ALL run_perfit TESTS PASSED")
shutil.rmtree(tmp)
