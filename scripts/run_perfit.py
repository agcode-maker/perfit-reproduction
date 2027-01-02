#!/usr/bin/env python3
"""One command for one PerFit run: stage 1 -> stage 2 -> evaluate -> write config.json + run_metrics.json.

Works the same on Modal, Colab and a lab machine. Re-running the SAME command resumes: stage 1 is skipped
if its checkpoint exists, stage 2 skips users already in predictions.partial.jsonl.

Examples (from the repo root, after scripts/setup_perfit.sh):
  # main reproduction run (all existing results used fp16 + fp32 params, effective batch 16, layers 7;9;11)
  python scripts/run_perfit.py --name main --seed 42 --out runs --results-dir results/perfit_final

  # paper Table 4 'Stage-1 only' for an existing stage 1 (no per-user training)
  python scripts/run_perfit.py --name stage1only --seed 42 --stage1-only --stage1-from runs/main/seed42/stage1

  # paper Table 4 'Stage-2 only': C+P = rank 64, P = rank 32 (no stage 1 at all)
  python scripts/run_perfit.py --name s2only_cp --seed 42 --fresh-rank 64
  python scripts/run_perfit.py --name s2only_p  --seed 42 --fresh-rank 32

  # paper Table 14 cold start: stage 1 sees only N users
  python scripts/run_perfit.py --name cold10 --seed 42 --s1-users 10

  # paper Table 11 layer sweep: one intervention layer
  python scripts/run_perfit.py --name layer4 --seed 42 --layers 4
"""
import argparse, json, os, platform, shutil, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TAGS = {'sci-fi', 'based on a book', 'comedy', 'action', 'twist ending', 'dystopia', 'dark comedy', 'classic',
        'psychology', 'fantasy', 'romance', 'thought-provoking', 'social commentary', 'violence', 'true story'}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="experiment name, used for folders")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--task", default="movie_tagging", choices=["movie_tagging", "news_categorize"])
    ap.add_argument("--layers", default="7;9;11", help='semicolon-separated, e.g. "7;9;11" (Llama-3.2-1B has layers 0-15)')
    ap.add_argument("--rank", type=int, default=32, help="stage-1 (collective) rank")
    ap.add_argument("--user-rank", type=int, default=32, help="stage-2 (personal) rank")
    ap.add_argument("--s1-epochs", type=int, default=3)
    ap.add_argument("--s2-epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8, help="per-device batch size")
    ap.add_argument("--ga", type=int, default=2, help="gradient accumulation; effective batch = bs x ga (16 in all results so far)")
    ap.add_argument("--precision", choices=["fp16", "bf16"], default="fp16",
                    help="fp16 (+fp32 intervention params) matches every result so far, even on an A100. bf16 is for the precision check")
    ap.add_argument("--s1-users", type=int, default=0, help="cold start: stage 1 uses only N random users (0 = all)")
    ap.add_argument("--s1-user-seed", type=int, default=0, help="seed of that user draw")
    ap.add_argument("--fresh-rank", type=int, default=0, help="stage-2-only ablation: train a fresh rank-R intervention per user, no stage 1")
    ap.add_argument("--stage1-only", action="store_true", help="skip per-user training in stage 2 (generate with the stage-1 checkpoint)")
    ap.add_argument("--stage1-from", help="reuse the stage-1 dir of another run (must have ckpt/ inside); stage 1 is then not run")
    ap.add_argument("--max-users", type=int, default=100, help="number of test users (100 = all)")
    ap.add_argument("--out", default="runs", help="big files (checkpoints) go to <out>/<name>/seed<seed>/")
    ap.add_argument("--results-dir", help="also copy config.json, run_metrics.json and predictions.json to <results-dir>/<name>/seed<seed>/ (commit these)")
    ap.add_argument("--perfit-dir", default=str(REPO / "third_party" / "PerFit"))
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    a = ap.parse_args(argv)
    if a.fresh_rank and (a.s1_users or a.stage1_from or a.stage1_only):
        ap.error("--fresh-rank means 'no stage 1'; it cannot be combined with --s1-users, --stage1-from or --stage1-only")
    if a.stage1_from and a.s1_users:
        ap.error("--s1-users only matters when stage 1 is run; do not combine it with --stage1-from")
    # Every path is made absolute NOW. The training and evaluation subprocesses run with cwd=third_party/PerFit, so a relative
    # path such as `--out runs` used to point to the wrong place there (FileNotFoundError in evaluate()).
    a.out = str(Path(a.out).resolve()); a.perfit_dir = str(Path(a.perfit_dir).resolve())
    if a.results_dir:
        a.results_dir = str(Path(a.results_dir).resolve())
    if a.stage1_from:
        a.stage1_from = str(Path(a.stage1_from).resolve())
    return a


def build(a):
    """Returns (env_overrides, stage1_cmd or None, stage2_cmd, ckpt_path, dirs)."""
    root = Path(a.out) / a.name / f"seed{a.seed}"
    s1, s2 = root / "stage1", root / "stage2"
    if a.stage1_from:
        ckpt = Path(a.stage1_from) / "ckpt" / f"k0-{a.task}-{a.task}-task_reft_ckpt"
    else:
        ckpt = s1 / "ckpt" / f"k0-{a.task}-{a.task}-task_reft_ckpt"
    fp16 = a.precision == "fp16"
    env = dict(
        PERFIT_DTYPE="float16" if fp16 else "bfloat16",
        PERFIT_PARAM_DTYPE="float32" if fp16 else "bfloat16",
        PERFIT_FP16="1" if fp16 else "0",
        PERFIT_GRAD_ACCUM=str(a.ga), PERFIT_MAX_S1="100000", PERFIT_MAX_USERS=str(a.max_users),
        PYTHONPATH=a.perfit_dir, USE_TF="0", TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    if a.s1_users:
        env.update(PERFIT_MAX_S1_USERS=str(a.s1_users), PERFIT_S1_USER_SEED=str(a.s1_user_seed))
    if a.fresh_rank:
        env["PERFIT_FRESH_RANK"] = str(a.fresh_rank)
    if a.stage1_only:
        env["PERFIT_STAGE1_ONLY"] = "1"
    common = ["--task_name", a.task, "--model_name", a.model, "--model_path", "", "--batch_size", str(a.bs),
              "--seed", str(a.seed), "--learning_rate", "1e-4", "--weight_decay", "1e-2", "--warmup_ratio", "0.1",
              "--intervene_layer", a.layers, "--positions", "f7+l7", "--share_weights"]
    cmd1 = None
    if not a.fresh_rank and not a.stage1_from:
        cmd1 = ["python3", "train/stage1_train.py", *common, "--run_dir", str(s1.resolve()), "--max_epoch", str(a.s1_epochs),
                "--low_rank_dimension", str(a.rank), "--user_low_rank_dimension", str(a.user_rank),
                "--update_local", "1", "--use_alpha", "0"]
    cmd2 = ["python3", "train/stage2_train.py", *common, "--run_dir", str(s2.resolve()), "--max_epoch", str(a.s2_epochs),
            "--task_reft", "FRESH-RANK-NOT-USED" if a.fresh_rank else str(ckpt.resolve()), "--data_type", "user_top_100_history"]
    return env, cmd1, cmd2, ckpt, (root, s1, s2)


def run_timed(cmd, env, cwd, label):
    t0, peak = time.time(), [0]
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def poll():
        while p.poll() is None:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout
                peak[0] = max(peak[0], int(out.split()[0]))
            except Exception:
                pass
            time.sleep(5)
    th = threading.Thread(target=poll, daemon=True); th.start()
    for line in p.stdout:
        if "Setting `pad_token_id`" not in line:
            print(line, end="", flush=True)
    p.wait(); th.join(timeout=6)
    dt = time.time() - t0
    print(f"\n[{label}] exit={p.returncode} time={dt:.0f}s peak_vram={peak[0]} MiB", flush=True)
    if p.returncode:
        raise RuntimeError(f"{label} failed (exit={p.returncode}); fix the cause and re-run the same command to resume")
    return dt, peak[0]


def evaluate(perfit_dir, task, pred_path):
    gold_path = Path(perfit_dir) / "data" / task / "user_top_100_history_label.json"
    task_id = {"movie_tagging": "LaMP_2M", "news_categorize": "LaMP_2N"}[task]
    code = (f"import json, sys\nsys.path.insert(0, {str(Path(perfit_dir) / 'eval')!r})\n"
            f"from evaluation import LaMPEvaluation\n"
            f"s = LaMPEvaluation(single_gold_json_file_addr={str(gold_path)!r}).evaluate_task({str(pred_path)!r}, {task_id!r})\n"
            f"print('SCORES_JSON:' + json.dumps(s))\n")
    out = subprocess.check_output([sys.executable, "-c", code], cwd=perfit_dir, env={**os.environ, "USE_TF": "0"}, text=True)
    return json.loads([l for l in out.splitlines() if l.startswith("SCORES_JSON:")][-1].split("SCORES_JSON:", 1)[1]), gold_path


def versions():
    v = {"python": platform.python_version()}
    for m in ("torch", "transformers", "peft", "pyreft", "pyvene", "datasets", "accelerate"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    try:
        import torch
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        v["gpu"] = None
    return v


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main(argv=None):
    a = parse_args(argv)
    env_over, cmd1, cmd2, ckpt, (root, s1, s2) = build(a)
    env = {**os.environ, **env_over}
    if a.dry_run:
        print("ENV:", json.dumps(env_over, indent=1)); print("STAGE1:", " ".join(cmd1) if cmd1 else "(not run)")
        print("STAGE2:", " ".join(cmd2)); print("CKPT:", ckpt); return 0
    for d in (s1, s2):
        d.mkdir(parents=True, exist_ok=True)
    meta_path = root / "stage1_meta.json"
    if cmd1 is None:
        T1 = VRAM1 = None
        if not a.fresh_rank:
            assert ckpt.exists(), f"--stage1-from given but checkpoint not found: {ckpt}"
    elif ckpt.exists():
        print("Stage-1 checkpoint exists; skipping stage 1:", ckpt)
        m = json.load(open(meta_path)) if meta_path.exists() else {}
        T1, VRAM1 = m.get("stage1_seconds"), m.get("stage1_peak_vram_mib")
    else:
        T1, VRAM1 = run_timed(cmd1, env, a.perfit_dir, f"stage1 {a.name} seed{a.seed}")
        json.dump({"stage1_seconds": round(T1, 2), "stage1_peak_vram_mib": VRAM1}, open(meta_path, "w"), indent=2)
        assert ckpt.exists(), f"stage 1 finished but the checkpoint is missing: {ckpt}"
    t2_path = root / "stage2_meta.json"
    pred_path = s2 / "predictions.json"
    t2_path_existed = t2_path.exists()
    if pred_path.exists() and t2_path.exists():
        print("stage 2 already finished; only re-evaluating")
        m2 = json.load(open(t2_path)); T2, VRAM2 = m2["stage2_seconds"], m2["stage2_peak_vram_mib"]
    else:
        first_start = root / "stage2_first_start.txt"       # survives preemption, so resumed runs can report total wall-clock
        if not first_start.exists():
            first_start.write_text(str(time.time()))
        T2, VRAM2 = run_timed(cmd2, env, a.perfit_dir, f"stage2 {a.name} seed{a.seed}")
        json.dump({"stage2_seconds": round(T2, 2), "stage2_peak_vram_mib": VRAM2}, open(t2_path, "w"), indent=2)
    assert pred_path.exists(), f"stage 2 produced no {pred_path}"
    if a.max_users < 100:
        print(f"\nSMOKE RUN ({a.max_users} of 100 test users): stage 1 and stage 2 both finished, predictions are in {pred_path}. "
              "Skipping evaluation because the scores of a partial run mean nothing.")
        return 0

    scores, gold_path = evaluate(a.perfit_dir, a.task, pred_path)
    preds = json.load(open(pred_path))["golds"]
    gold = {x["id"]: x["output"] for x in json.load(open(gold_path))["golds"]}
    lab, n_maj = Counter(gold.values()).most_common(1)[0]
    config = dict(name=a.name, seed=a.seed, model=a.model, task=a.task, layers=a.layers,
                  collective_rank=None if a.fresh_rank else a.rank, personal_rank=a.fresh_rank or a.user_rank,   # fresh-rank runs have ONE rank = fresh_rank
                  positions="f7+l7", stage1_epochs=a.s1_epochs, stage2_epochs=a.s2_epochs, batch_size=a.bs, grad_accum=a.ga,
                  effective_batch_size=a.bs * a.ga, learning_rate=1e-4, weight_decay=1e-2, warmup_ratio=0.1, precision=a.precision,
                  dtype=env_over["PERFIT_DTYPE"], param_dtype=env_over["PERFIT_PARAM_DTYPE"], stage1_users=a.s1_users or "all",
                  stage1_user_seed=a.s1_user_seed if a.s1_users else None, fresh_rank=a.fresh_rank or None, stage1_only=a.stage1_only,
                  stage1_from=a.stage1_from, test_users=a.max_users, upstream_commit=git_rev(a.perfit_dir), repo_commit=git_rev(REPO),
                  versions=versions())
    fs = root / "stage2_first_start.txt"
    wall = round(time.time() - float(fs.read_text()), 1) if fs.exists() and not t2_path_existed else None
    metrics = dict(**config, stage1_seconds=T1, stage2_seconds=round(float(T2), 2), stage2_seconds_note="last attempt only if the run was resumed",
                   stage2_wall_seconds_since_first_start=wall, stage1_peak_vram_mib=VRAM1,
                   stage2_peak_vram_mib=VRAM2, n_predictions=len(preds), n_gold=len(gold), accuracy=scores["accuracy"], f1=scores["f1"],
                   majority_label=lab, full_test_majority_accuracy=n_maj / len(gold),
                   invalid_output_rate=sum(str(p["output"]).strip().lower() not in TAGS for p in preds) / len(preds)
                   if a.task == "movie_tagging" else None)
    json.dump(config, open(root / "config.json", "w"), indent=2)
    json.dump(metrics, open(root / "run_metrics.json", "w"), indent=2)
    if a.results_dir:
        dst = Path(a.results_dir) / a.name / f"seed{a.seed}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "run_metrics.json"):
            shutil.copy(root / f, dst / f)
        shutil.copy(pred_path, dst / "predictions.json")
        print("copied small result files to", dst)
    print(f"\n=== {a.name} seed{a.seed}: accuracy {scores['accuracy']:.4f}  F1 {scores['f1']:.4f}  "
          f"(majority baseline {n_maj / len(gold):.4f}, n={len(preds)}) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
