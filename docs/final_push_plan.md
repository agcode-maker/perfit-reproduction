# Final push plan: Dec 30 to final evaluation (about Jan 10-11)

Status on Dec 30: reproduction (C2) and stage-1-only ablation (C3) are done on Llama-3.2-1B, and the δ-vector analysis is done with one control.
**What is missing is C1** (PerFit vs LoRA-C, LoRA-P, OPPU). Without it the central claim of the paper is untested. Everything else is secondary.

## 0. Ground rules for the last 11 days
1. **C1 first.** Nothing else starts until LoRA-C, OPPU and LoRA-P have run for seed 42.
2. **Every run is one command** (`scripts/run_perfit.py` or `src.lora_baselines`) and every result is a small JSON plus predictions committed under `results/`. No numbers typed by hand into the report.
3. **Write the log every night** (`docs/log.md`, 5 lines: what ran, what the number was, what surprised you, what is next).
4. **Prediction before result.** Before each experiment, write your prediction in `docs/log.md` ("I expect X because Y"). This is how you learn the paper instead of only running it, and it makes the report honest.
5. Never paste the Hugging Face token anywhere except Modal Secrets / Colab Secrets.
6. Modal: spending limit set (you planned $25). Check *Usage* after the first job and again each morning.

## 1. Budget
| Resource | Amount | Rate | Notes |
|---|---|---|---|
| Modal | $30 (limit at $25) | T4 $0.54/h, A100-40GB $2.19/h (Modal pricing page; CPU and RAM are billed on top, assume about +$0.1/h) | Up to 10 GPUs at once on Starter. Each `modal run` is its own app, so parallel runs are allowed |
| Colab Pro | about 193 units (confirm yours) | T4 about 1.3 units/h | An idle connected runtime still burns units. Disconnect when you are not watching |

**Estimated cost on Modal (T4 unless stated). These are my estimates from your Colab timings, not measurements:**
| Experiment | Estimate |
|---|---|
| PerFit `main` seed 42 through the new driver (regression check, should reproduce 0.581 / 0.470) | about 1 h, $0.7 |
| LoRA-C + OPPU + LoRA-P, seed 42 | 2 to 6 h in total, $1.5 to $4 (**time one user first, then this line becomes a measurement**) |
| Baselines seeds 43 and 44 | the same again, twice ($3 to $8) |
| Stage-2-only, rank 64 and rank 32 (2 runs) | about 40 min each, $1 |
| Layer sweep, 6 single-layer runs | about 1 h each, $4 |
| Cold start, 10 and 100 stage-1 users | about 45 min each, $1 |
| PerFit on Llama-3.2-3B | $3 to $6 (may need A100) |
| Precision check, bf16 on an A100 | $1 |
| **Total with 3 baseline seeds** | **about $15 to $27** |
The 7B anchor (about $10 to $15) does **not** fit unless the baselines come in cheap. Decide on Jan 6 from the real Usage page.

## 2. Tonight (Dec 30), about 2 to 3 hours
1. Copy the files from this delivery into your repo (same paths), add `runs/` to `.gitignore`, then run these tests locally or in Colab and make sure they print PASSED:
   `python tests/test_patch_modes.py`, `python tests/test_run_perfit.py`, `python tests/test_stage1_user_cap.py` (from inside `third_party/PerFit`, with `PYTHONPATH=.`).
2. **Re-apply the patch to your Colab/Drive copy**: `python scripts/apply_patch.py third_party/PerFit` (it is idempotent; the new v4 part is added on top).
3. Commit and **push to GitHub `main`**. Modal clones from GitHub, not from your laptop.
4. `pip install modal`, then `modal setup`. Create the secret in the **Modal dashboard** (Secrets, Hugging Face template, name `huggingface`, key `HF_TOKEN`). The dashboard is safer than typing the token in a terminal where it stays in shell history.
5. Smoke test 1 (about 10 min, cents):
   `modal run modal_run.py --gpu t4 --minutes 10 --cmd "nvidia-smi && python -c 'import torch, transformers, peft, pyreft; print(torch.cuda.is_available(), torch.__version__, transformers.__version__, peft.__version__)'"`
6. Smoke test 2, the baseline script on a real GPU for the first time (this also downloads Llama-3.2-1B into the volume once, so run it **before** launching parallel jobs):
   `modal run modal_run.py --gpu t4 --minutes 20 --cmd "PYTHONPATH=. python -m src.lora_baselines --mode lora_c --model meta-llama/Llama-3.2-1B --out runs/smoke_lora_c --stage1-adapter runs/smoke_stage1 --seed 1 --dry-run"`
   If it fails, paste me the last 40 lines.
7. Smoke test 3, the PerFit driver (2 test users, 10 stage-1 users, a few minutes):
   `modal run modal_run.py --gpu t4 --minutes 30 --cmd "python scripts/run_perfit.py --name smoke --seed 1 --max-users 2 --s1-users 10"`
8. If all three pass, launch Wave 1 (section 4) before you sleep.

## 3. Day by day
| Date | Modal (runs while you work) | You do | Done when |
|---|---|---|---|
| Dec 30 (tonight) | Smoke tests, then Wave 1 | Section 2 | Wave 1 launched; `docs/log.md` has predictions for C1 |
| Dec 31 | Wave 1 finishes. Launch Wave 2 | Download results, run the harness (`python -m src.eval_harness ...`), paired CIs of PerFit vs each baseline. Colab: nothing heavy | **C1 for seed 42 has a number** and an honest sentence |
| Jan 1 | Wave 2: layer sweep and stage-2-only | Read Table 4 and Table 11 of the paper again and write your predictions before the numbers arrive. Send me wave-1 numbers; I write the δ controls code | Stage-2-only and layer-sweep results in `results/` |
| Jan 2 | Wave 3: cold start 10 and 100, then baselines seed 43 (if C1 is close or surprising) | δ controls on Colab (wrong-user history, split-half) | δ controls done |
| Jan 3 | PerFit 3B, baselines seed 44 | Start the report skeleton from the claim table | 3B number exists or is dropped |
| Jan 4 | Precision check (bf16 vs fp16, seed 42). Anything that failed, re-run | Draft sections: setup, results | All experiments finished or explicitly dropped |
| Jan 5 | **No new experiments from here.** Idle | Report: results tables from JSONs, figures, limitations. README status table | Full draft report |
| Jan 6 | Decide 7B from real Usage. If skipped, nothing running | Report review; me: critical review pass | Draft v2 |
| Jan 7 | | Video script and recording (2 min), demo notebook runs top to bottom on a fresh Colab | Video and notebook done |
| Jan 8 | | Repo clean-up, fresh-clone test (`git clone`, `setup_perfit.sh`, one tiny run), final tag | `git clone` works for a stranger |
| Jan 9 | | Rehearse the explanation with me (I ask you the questions an evaluator would) | You can explain every number |
| Jan 10-11 | | Final evaluation | |

If the real final date is earlier than Jan 10, tell me and we cut from the bottom of the drop order (section 6).

## 4. Experiments and the exact commands
Run from the repo root on Modal with `modal run --detach modal_run.py --gpu t4 --minutes N --cmd "..."`. The same commands work on Colab (use a path on Drive for `--out`).
Results land on the Modal volume. Pull only the small files with `modal volume get perfit-vol runs/results_perfit results_dl` and copy them into `results/`.

**Wave 1 (tonight, four jobs in parallel):**
| Job | Command (after `--cmd`) | `--minutes` |
|---|---|---|
| A: LoRA-C then OPPU | `PYTHONPATH=. python -m src.lora_baselines --mode lora_c --model meta-llama/Llama-3.2-1B --out runs/lora_c_seed42 --stage1-adapter runs/stage1_lora_seed42 --seed 42 && PYTHONPATH=. python -m src.lora_baselines --mode oppu --model meta-llama/Llama-3.2-1B --out runs/oppu_seed42 --stage1-adapter runs/stage1_lora_seed42 --seed 42` | 400 |
| B: LoRA-P | `PYTHONPATH=. python -m src.lora_baselines --mode lora_p --model meta-llama/Llama-3.2-1B --out runs/lora_p_seed42 --seed 42` | 300 |
| C: PerFit regression | `python scripts/run_perfit.py --name main --seed 42 --out runs --results-dir runs/results_perfit` | 120 |
| D: Stage-2-only C+P then P | `python scripts/run_perfit.py --name s2only_cp --seed 42 --fresh-rank 64 --results-dir runs/results_perfit && python scripts/run_perfit.py --name s2only_p --seed 42 --fresh-rank 32 --results-dir runs/results_perfit` | 150 |

*Time one user first.* In job A and B logs, look at the seconds per user. If LoRA-P takes more than about 3 minutes per user, stop and tell me; we run fewer seeds, not shorter training.

**Wave 2:** layer sweep, one job per layer (`--layers 0`, `3`, `6`, `9`, `12`, `15`, name `layerN`):
`python scripts/run_perfit.py --name layer3 --seed 42 --layers 3 --results-dir runs/results_perfit`
**Wave 3:** cold start
`python scripts/run_perfit.py --name cold10 --seed 42 --s1-users 10 --results-dir runs/results_perfit` and the same with `100`.
**Baselines seed 43/44:** same as Wave 1 A and B with the seed changed (also change the out dirs).
**3B:** `python scripts/run_perfit.py --name main_3b --seed 42 --model meta-llama/Llama-3.2-3B --results-dir runs/results_perfit` (try T4 with `--bs 4 --ga 4` first; if it runs out of memory use `--gpu a100`).
**Precision check:** `modal run ... --gpu a100 ... "python scripts/run_perfit.py --name main_bf16 --seed 42 --precision bf16 --results-dir runs/results_perfit"`.
**Stage-1-only from a driver run (optional, you already have 3 seeds):** `--stage1-only --stage1-from runs/main/seed42/stage1`.

### What each experiment is for (so you can explain it)
| Experiment | Question | Paper reference | What I expect (write yours first) |
|---|---|---|---|
| LoRA-C, LoRA-P, OPPU vs PerFit | Does a tiny representation intervention match or beat LoRA-based personalization? | Table 2 / Table 13 | PerFit 0.57, OPPU about 0.53, LoRA-C about 0.40, LoRA-P near 0.1 at 1B |
| Stage-2-only (rank 64 and 32) | Is the collective stage-1 needed? | Table 4 | Slightly below full PerFit; rank 64 above rank 32 |
| Layer sweep | Where in the network does personalization live? | Figure 6, Table 11 | Early and middle layers best; last layer (15) collapses, like layer 31 of 32 in the paper |
| Cold start 10 / 100 users | How much collective data does stage 1 need? | Table 14 | 100 users close to full; 10 users noticeably lower |
| Baselines at 3 seeds | Is the C1 gap bigger than seed noise? | | The gap to LoRA-C and LoRA-P is far larger than the seed spread; OPPU is the close one |
| 3B | Does Table 13 hold at the next size? | Table 13 (3B PerFit 0.644 / 0.550) | Within 5 points of the paper |
| bf16 vs fp16 | Was the T4 fp16 workaround harmless? | | Same within seed noise. This answers your senior's earlier question directly |

## 5. How to read results (do this, do not eyeball)
* Accuracy and macro-F1 with **user-level bootstrap CIs**: `python -m src.eval_harness --task movie_tagging --preds <predictions.json>`.
* A comparison between two runs uses the **paired** command (`--preds2`). A single run has about ±8 points of user-sampling uncertainty, so two overlapping intervals prove nothing; the paired CI is what decides.
* Write each claim as one of: **reproduced / partly reproduced / not reproduced / inconclusive**, with the number and the interval next to it.
* If a baseline beats PerFit, report it. A clean negative result is a good outcome for a reproducibility project.

## 6. Drop order if time or money runs short
Drop from the top, never from the bottom:
1. 7B anchor (not planned)
2. LaMP-2N, demo, frozen random-subspace control
3. bf16 check
4. 3B
5. Cold start
6. Baselines seeds 44, then 43 (keep seed 42; say "single seed" in the report)
7. Layer sweep (keep layers 0, 6 and 15 at least)
8. Stage-2-only
**Never dropped:** C1 seed 42, the report, the README claim table, the video, a fresh-clone test.

## 7. Final deliverables checklist
- [ ] `README.md`: claim table (C1, C2, C3, δ-analysis) with status words and numbers; install and one-command reproduce steps
- [ ] `docs/final_report.md`: setup, methods, results with CIs, deviations from the paper (1B instead of 7B, fp16 on T4, effective batch 16, seeds), limitations, claim verdicts
- [ ] `results/` has config, run_metrics and predictions for every number in the report; `docs/log.md` complete
- [ ] Every command in the README was run once on a fresh clone
- [ ] Library versions recorded (the driver writes them into `config.json`)
- [ ] Video (about 2 minutes) and a rehearsed 5-minute explanation
- [ ] Token never committed; `git log` checked once for secrets

## 8. What I have and have not verified
Verified (CPU, tests in `tests/`): the v4 patch applies on a fresh clone and is idempotent; the stage-1 user cap picks the right users on the real data; the stage-2-only model builds with real pyreft (ranks, trainability, earlier positions untouched, deterministic init); the driver runs end-to-end with stub training scripts and the real upstream evaluator; the baseline script runs end-to-end on a tiny random Llama on CPU including resume and the OPPU merge.
**Not verified on a GPU:** fp16 behaviour of `lora_baselines.py` (GradScaler with fp32 LoRA parameters), memory use of the 3B model, and `modal_run.py` on Modal itself (only imported). The three smoke tests in section 2 exist exactly for this. A failure there is normal, not a sign you did something wrong.
