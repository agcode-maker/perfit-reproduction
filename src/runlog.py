"""Minimal run logger: every experiment gets a folder with config.json (+ environment info) and metrics.json.

    from src.runlog import start_run, save_metrics
    run_dir = start_run("movie_tagging_1b", {"seed": 42, "model": "...", "lr": 1e-4})
    ...
    save_metrics(run_dir, {"accuracy": 0.47, "macro_f1": 0.27})
"""
import json, os, platform, subprocess, time
from pathlib import Path

def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None

def _env_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "transformers", "peft", "pyreft", "pyvene"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["gpu"] = None
    return info

def start_run(experiment: str, config: dict, results_dir: str = "results") -> Path:
    if "seed" not in config:
        raise ValueError("config must contain a 'seed'")
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-seed{config['seed']}-{commit or 'nogit'}{'-dirty' if dirty else ''}"
    run_dir = Path(results_dir) / experiment / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    meta = {"config": config, "git_commit": commit, "git_dirty": dirty, "env": _env_info(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    return run_dir

def save_metrics(run_dir, metrics: dict) -> None:
    Path(run_dir, "metrics.json").write_text(json.dumps(metrics, indent=2))
