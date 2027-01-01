#!/usr/bin/env python3
"""Launch a batch of detached Modal jobs from one command (no copy-pasting of long command lines).

  python scripts/launch_wave.py 2 --dry-run      # prints every job, starts nothing
  python scripts/launch_wave.py 2                # starts wave 2 (10 jobs, one T4 each)
  python scripts/launch_wave.py 2 --only layer3 cold10

Each job is `python -m modal run --detach modal_run.py --gpu G --minutes M --cmd "..."`, started in the background; its console
output goes to logs/<job>.log (so you can close the terminal). Modal Starter allows 10 GPUs at once, extra jobs wait in the queue.
Run it from the repo root, after `git push` (Modal clones GitHub, not your laptop).
"""
import argparse, subprocess, sys
from pathlib import Path

PF = "python scripts/run_perfit.py --seed 42 --out runs --results-dir runs/results_perfit"
BASE = "PYTHONPATH=. python -m src.lora_baselines --model meta-llama/Llama-3.2-1B"


def chain(seed):
    s = f"--seed {seed}"
    return (f"{BASE} --mode lora_c --out runs/lora_c_seed{seed} --stage1-adapter runs/stage1_lora_seed{seed} {s} && "
            f"{BASE} --mode oppu --out runs/oppu_seed{seed} --stage1-adapter runs/stage1_lora_seed{seed} {s}")


def lora_p(seed):
    return f"{BASE} --mode lora_p --out runs/lora_p_seed{seed} --seed {seed}"


WAVES = {
    # name: (gpu, minutes, command)
    "2": {
        **{f"layer{L}": ("t4", 150, f"{PF} --name layer{L} --layers {L}") for L in (0, 3, 6, 9, 12, 15)},
        "cold10": ("t4", 150, f"{PF} --name cold10 --s1-users 10"),
        "cold100": ("t4", 150, f"{PF} --name cold100 --s1-users 100"),
        "s2only_cp_e6": ("t4", 300, f"{PF} --name s2only_cp_e6 --fresh-rank 64 --s2-epochs 6"),
        "base43_c_oppu": ("t4", 150, chain(43)),
    },
    "3": {
        "base43_p": ("t4", 150, lora_p(43)),
        "base44_c_oppu": ("t4", 150, chain(44)),
        "base44_p": ("t4", 150, lora_p(44)),
        "main_3b": ("t4", 480, f"{PF} --name main_3b --model meta-llama/Llama-3.2-3B --bs 4 --ga 4"),
    },
}


B3 = "PYTHONPATH=. python -m src.lora_baselines --model meta-llama/Llama-3.2-3B"
DX = "python -m src.delta_extract --task movie_tagging --k 1 --random-control --wrong-control"
WAVES["4"] = {   # priority order: a failure or a full budget should cost you the LAST lines first
    "delta1b_ctrl": ("t4", 120, f"{DX} --model meta-llama/Llama-3.2-1B --main-layer 8 --out runs/delta/movie_1b_k1_ctrl"),
    "delta7b": ("a100", 240, f"{DX} --model meta-llama/Llama-2-7b-hf --main-layer 16 --batch-size 4 --out runs/delta/movie_7b_k1_ctrl"),
    "base3b_c_oppu": ("a100", 240, f"{B3} --mode lora_c --out runs/lora_c_3b_seed42 --stage1-adapter runs/stage1_lora_3b_seed42 --seed 42 && "
                                   f"{B3} --mode oppu --out runs/oppu_3b_seed42 --stage1-adapter runs/stage1_lora_3b_seed42 --seed 42"),
    "base3b_p": ("a100", 300, f"{B3} --mode lora_p --out runs/lora_p_3b_seed42 --seed 42"),
    "smoke7b": ("a100", 60, "python scripts/run_perfit.py --name smoke7b --seed 1 --out runs --model meta-llama/Llama-2-7b-hf "
                            "--layers \"14;18;22\" --bs 2 --ga 8 --max-users 3 --s1-users 10"),
    "main_3b_s43": ("a100", 300, f"{PF.replace('--seed 42', '--seed 43')} --name main_3b --model meta-llama/Llama-3.2-3B --bs 4 --ga 4"),
    "main_3b_s44": ("a100", 300, f"{PF.replace('--seed 42', '--seed 44')} --name main_3b --model meta-llama/Llama-3.2-3B --bs 4 --ga 4"),
}

WAVES["5"] = {   # the 7B anchor with the UPSTREAM preset for Movie Tagging (third_party/PerFit/run.sh): layers 14;15, ranks 32/4, 4 stage-2 epochs
    "main_7b": ("a100", 200, "python scripts/run_perfit.py --seed 42 --out runs --results-dir runs/results_perfit --name main_7b "
                             "--model meta-llama/Llama-2-7b-hf --layers \"14;15\" --rank 32 --user-rank 4 --s2-epochs 4 --bs 4 --ga 4"),
}

B7 = "PYTHONPATH=. python -m src.lora_baselines --model meta-llama/Llama-2-7b-hf --micro-batch 2 --grad-accum 8 --gen-batch 4"
WAVES["6"] = {   # C1 at the paper's backbone; effective batch stays 16. LoRA-P is skipped on purpose (80% invalid at 1B and 3B, about 2 h at 7B)
    "base7b_c_oppu": ("a100", 110, f"{B7} --mode lora_c --out runs/lora_c_7b_seed42 --stage1-adapter runs/stage1_lora_7b_seed42 --seed 42 && "
                                   f"{B7} --mode oppu --out runs/oppu_7b_seed42 --stage1-adapter runs/stage1_lora_7b_seed42 --seed 42"),
}


def c7(seed):
    return (f"{B7} --mode lora_c --out runs/lora_c_7b_seed{seed} --stage1-adapter runs/stage1_lora_7b_seed{seed} --seed {seed} && "
            f"{B7} --mode oppu --out runs/oppu_7b_seed{seed} --stage1-adapter runs/stage1_lora_7b_seed{seed} --seed {seed}")


WAVES["7"] = {   # about $1.1 each (wave 6 took 27 min and $1.14), so both fit in the last December credit
    "base7b_43": ("a100", 80, c7(43)),
    "base7b_44": ("a100", 80, c7(44)),
}
P7 = ("python scripts/run_perfit.py --seed {s} --out runs --results-dir runs/results_perfit --name main_7b --model meta-llama/Llama-2-7b-hf "
      "--layers \"14;15\" --rank 32 --user-rank 4 --s2-epochs 4 --bs 4 --ga 4")
WAVES["8"] = {   # about $3.9 each (wave 5 took 93 min). Run after the January credit arrives
    "main_7b_s43": ("a100", 150, P7.format(s=43)),
    "main_7b_s44": ("a100", 150, P7.format(s=44)),
}


def c3(seed):
    return (f"{B3} --mode lora_c --out runs/lora_c_3b_seed{seed} --stage1-adapter runs/stage1_lora_3b_seed{seed} --seed {seed} && "
            f"{B3} --mode oppu --out runs/oppu_3b_seed{seed} --stage1-adapter runs/stage1_lora_3b_seed{seed} --seed {seed}")


S7 = ("python scripts/run_perfit.py --seed 42 --out runs --results-dir runs/results_perfit --model meta-llama/Llama-2-7b-hf "
      "--layers \"14;15\" --s2-epochs 4 --bs 4 --ga 4")
WAVES["9"] = {   # priority order; estimates from the runs so far: about $3 + $3 + $4.4 + $1.5 + $1.5, total about $13-14
    # Paper Table 4 at 7B: ranks come from Table 9 (LRank 32 + ULRank 4), so 'C+P' = 36 and 'P' = 4
    "s2only7b_cp": ("a100", 150, f"{S7} --name s2only7b_cp --fresh-rank 36"),
    "s2only7b_p": ("a100", 150, f"{S7} --name s2only7b_p --fresh-rank 4"),
    "base7b_p": ("a100", 200, f"{B7} --mode lora_p --out runs/lora_p_7b_seed42 --seed 42"),
    "base3b_43": ("a100", 100, c3(43)),
    "base3b_44": ("a100", 100, c3(44)),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wave", choices=sorted(WAVES)); ap.add_argument("--only", nargs="*"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    jobs = {k: v for k, v in WAVES[a.wave].items() if not a.only or k in a.only}
    if a.only and set(a.only) - set(jobs):
        sys.exit(f"unknown job(s): {sorted(set(a.only) - set(jobs))}; available: {sorted(WAVES[a.wave])}")
    Path("logs").mkdir(exist_ok=True)
    for name, (gpu, minutes, cmd) in jobs.items():
        argv = [sys.executable, "-m", "modal", "run", "--detach", "modal_run.py", "--gpu", gpu, "--minutes", str(minutes), "--cmd", cmd]
        print(f"[{name}] {gpu} {minutes} min\n    {cmd}")
        if not a.dry_run:
            subprocess.Popen(argv, stdout=open(f"logs/{name}.log", "w"), stderr=subprocess.STDOUT)
    print(f"\n{len(jobs)} job(s) {'would be ' if a.dry_run else ''}started. " + ("" if a.dry_run else "Watch them on the Modal dashboard (Apps) and in logs/*.log."))


if __name__ == "__main__":
    main()
