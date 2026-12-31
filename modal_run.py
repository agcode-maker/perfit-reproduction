"""Run ONE shell command from this repo on a Modal GPU, with cost guard-rails.

One-time setup (on your laptop):
    pip install modal && modal setup
    modal secret create huggingface HF_TOKEN=hf_xxxxx        # stored by Modal; never put the token in code or git

Cheap smoke test (a few cents):
    modal run modal_run.py --gpu t4 --minutes 10 --cmd "nvidia-smi && python -c 'import torch, transformers, peft, pyreft; print(torch.cuda.is_available(), torch.__version__, transformers.__version__, peft.__version__)'"

A real run (use --detach so closing your laptop does not stop it; each `modal run` is its own app, so you can start several in parallel):
    modal run --detach modal_run.py --gpu t4 --minutes 120 --cmd \
      "python scripts/run_perfit.py --name main --seed 42 --out runs --results-dir runs/results_perfit"
    modal run --detach modal_run.py --gpu t4 --minutes 300 --cmd \
      "PYTHONPATH=. python -m src.lora_baselines --mode lora_c --model meta-llama/Llama-3.2-1B --out runs/lora_c_seed42 --stage1-adapter runs/stage1_seed42 --seed 42"

Results live on a Modal Volume (survives the container):
    modal volume ls perfit-vol runs
    modal volume get perfit-vol runs/lora_c_seed42 ./runs/lora_c_seed42

Guard-rails: --minutes kills the command after that many minutes; max_containers=1 stops accidental parallel launches;
also set the workspace spending limit in Modal's Billing page and check Usage after the first small job.
"""
import os, subprocess, threading, time
import modal

REPO_URL = "https://github.com/agcode-maker/perfit-reproduction.git"
# transformers 4.45.1 is what your Colab results used. The other pins are the versions I ran the CPU tests with
# (pyreft 0.1.0 + pyvene 0.1.8 + peft 0.22.0 + datasets 3.6.0). torch is left unpinned so Modal gets a CUDA build.
# Every run_perfit.py run records the versions it actually used in config.json.
PACKAGES = ["torch==2.5.1", "transformers==4.45.1", "peft==0.13.2", "pyreft==0.1.0", "pyvene==0.1.8", "datasets==3.6.0",
            "accelerate==1.0.1", "evaluate", "rouge_score", "nltk", "absl-py", "rank_bm25", "matplotlib", "scikit-learn", "numpy<2.4"]

app = modal.App("perfit-reproduction")
vol = modal.Volume.from_name("perfit-vol", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git").pip_install(*PACKAGES)
         .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"}))
COMMON = dict(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("huggingface")],
              timeout=60 * 60 * 10, max_containers=1)

def _run(cmd: str, ref: str, minutes: int) -> None:
    os.makedirs("/vol/runs", exist_ok=True)
    script = f"""set -e
mkdir -p /root/work && cd /root/work
[ -d repo ] || git clone --depth 1 --branch {ref} {REPO_URL} repo
cd repo
echo "repo commit: $(git rev-parse --short HEAD)"
bash scripts/setup_perfit.sh
ln -sfn /vol/runs runs        # anything written to runs/ lands on the persistent volume
{cmd}
"""
    t0, code = time.time(), 0
    stop = threading.Event()

    def autosave():                       # persist partial results every 5 min so a crash or timeout loses at most 5 min of work
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:        # never let bookkeeping kill the run
                print(f"(volume autosave skipped: {e})", flush=True)
    threading.Thread(target=autosave, daemon=True).start()
    try:
        code = subprocess.run(["bash", "-lc", script], timeout=minutes * 60).returncode
    except subprocess.TimeoutExpired:
        print(f"STOPPED: command exceeded --minutes {minutes}", flush=True); code = 124
    stop.set()
    vol.commit()
    print(f"exit code {code} after {time.time() - t0:.0f}s", flush=True)
    if code:
        raise SystemExit(code)

@app.function(gpu="T4", **COMMON)
def run_t4(cmd: str, ref: str = "main", minutes: int = 60):
    _run(cmd, ref, minutes)

@app.function(gpu="A100-40GB", memory=32768, **COMMON)   # 32 GB RAM: the 7B delta extraction keeps ~7 GB of hidden states in memory
def run_a100(cmd: str, ref: str = "main", minutes: int = 60):
    _run(cmd, ref, minutes)

@app.local_entrypoint()
def main(cmd: str, gpu: str = "t4", minutes: int = 60, ref: str = "main"):
    fns = {"t4": run_t4, "a100": run_a100}
    if gpu not in fns:
        raise SystemExit(f"--gpu must be one of {list(fns)}")
    fns[gpu].remote(cmd, ref, minutes)
