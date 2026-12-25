# Daily log

## Template
### Day N, DD Mon
- Hours:
- Did:
- Learned (in my own words):
- Blocked / unsure:
- Next:

---

## Day 0 — 17 Dec
- DONE: Initialized public `perfit-reproduction` repo with pinned upstream clone + FP16 patch workflow; added proposal PDF to `docs/`; cleaned `notebooks/perfit_pilot.ipynb`; requested HF gated access for Llama-3.2-1B, Llama-3.2-3B, and Llama-2-7b-hf; messaged DSG seniors to confirm evaluation dates.
- Upstream PerFit repo has no license file (default copyright), so our repo clones at pinned commit `a3fbd8b` and applies our patch rather than copying source files.
- At this point, Meta/HF gated model approval was pending (fallback considered: TinyLlama / Qwen2.5-1.5B).

---

## Step 1 — 20–22 Dec
- Hours: approximately 5–6 hours across paper reading, toy script, and full 1B Colab run.
- Did:
  - Received Hugging Face gated access for all three target backbones (`meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.2-3B`, and `meta-llama/Llama-2-7b-hf`); verified `HF_TOKEN` authentication via Colab Secrets.
  - Ran `toy_intervention.py` and completed Week 1 teach-back Q1–Q4 in `docs/teachback/week1.md`.
  - Finished targeted reading of the PerFit PDF (Sections 1–5 and Appendices B–E); created `docs/paper_spec.md` and consolidated decisions in `docs/decisions.md`.
  - Completed a full 100-user LaMP-2M run on `meta-llama/Llama-3.2-1B` (`7;9;11`, ranks `32/32`, `f7+l7`, `S1=3/S2=2`, micro-batch size `8`, `seed=42`, FP16 base / FP32 intervention parameters):
    - Batch size `16` OOM'd on the T4 at Stage-1 step `500/597` (`14,499 MiB`); the completed run used batch size `8` plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
    - Stage 1: `3,181` samples, `786,630` trainable parameters (`0.0637%`), `1,026 s` (17.1 min), peak VRAM `8,709 MiB`, final train loss `0.7067`.
    - Stage 2: `100` users, `2,071 s` (34.5 min), peak VRAM `7,983 MiB`. Combined Stage-1 + Stage-2 time: `3,097 s` (approximately 51.6 min).
    - Evaluation (`3,302 / 3,302`): accuracy **0.5845** / macro-F1 **0.4816** (full-test majority baseline **0.246**, label `based on a book`; invalid-output rate **0.003**). Paper Table 13 target: **0.563 / 0.448**. This is a preliminary single-seed result; both metrics are within 5 percentage points of the paper targets. Multi-seed validation remains pending.
    - Backed up `stage1_ckpt`, `predictions.json`, and `run_metrics.json` to Google Drive.
- Learned (in my own words):
  - PerFit replaces only the `r`-dimensional subspace component (`R^T(Wx + b - Rx)`) while leaving orthogonal directions untouched; uncentered SVD retains the shared mean direction, which can dominate the first component even when user-specific variation spans additional dimensions.
  - The Llama-3.2-1B model's 128k vocabulary can cause a large FP32 logits allocation during cross-entropy at batch size `16`; the OOM traceback reported the failure at Stage-1 step `500/597`. The approximately `2.3 GiB` logits allocation is an estimate, not a separately measured peak allocation.
  - Table 13's `% Param` values for two-stage methods (PerFit, OPPU) appear to be half of `#Param / total_params`; Table 5's implied `Ratio` denominators match Table 6's Stage-1 user counts. Both are recorded as paper-audit questions, not established explanations.
- Blocked / unsure:
  - Still need exact mid-evaluation and final submission dates confirmed by DSG seniors.
  - Stage 2 currently writes `predictions.json` only at the very end (vulnerable to Colab disconnects); per-user resumable checkpointing is not yet implemented.
  - The runtime trainable-parameter counter reports `786,630`, six more than the simple six-intervention formula (`786,624`); investigate during the code walkthrough.
- Next:
  - Step 2: Read upstream `train/stage1_train.py`, `train/stage2_train.py`, and `lib/reft_module.py`; write `docs/code_walkthrough.md`; patch Stage 2 with per-user incremental checkpointing; inspect whether `gradient_accumulation_steps=2` can be added without changing the intended effective batch size.


---

## Step 2 (Patch & T4 Dry-Run) — 23 Dec
- Did:
  - Purged both PDFs from Git history, committed `seed42_bs8` results, cleaned the Llama notebook, updated `README.md`, and completed `docs/teachback/week1.md` and `docs/code_walkthrough.md`.
  - Installed v2 `scripts/apply_patch.py` (`PERFIT_GRAD_ACCUM` + resumable Stage-2 JSONL) and passed `tests/test_patch_resume.py`.
  - Ran 3-user Colab T4 dry-run (`PERFIT_GRAD_ACCUM=2`, `PERFIT_MAX_USERS=3`) with a manual interrupt after user 0; restart printed `RESUME: 1 users already done` and finished with `124/124` unique predictions (`[0, 1, 2]`).
- Next:
  - Launch 3 headline seeds (`42, 43, 44`) on `Llama-3.2-1B` LaMP-2M with `BS=8 x PERFIT_GRAD_ACCUM=2` (effective batch 16).


  ## 2026-12-25 — Stage-1-only (3 seeds) and zero-shot base 1B ablations complete
- Ran v3 GPU smoke test on T4 (`PERFIT_MAX_USERS=1`): both `stage1only` and `zero_shot` ran with `train_runtime_seen=False` (`42` queries). Verified `lib/utils.py` prompt stripping cleanly removed the prompt in `zero_shot`; base 1B echoed the candidate tag list until `max_new_tokens=200`.
- Completed Stage-1-only across seeds 42, 43, 44 (~19 min/seed, ~4.4 GB VRAM):
  - `seed42_stage1only`: Acc `0.3934` (`0.3464–0.4485`), F1 `0.3595` (`0.3194–0.3976`), invalid `0.0030`
  - `seed43_stage1only`: Acc `0.4446` (`0.4147–0.4698`), F1 `0.3410` (`0.3162–0.3610`), invalid `0.0027`
  - `seed44_stage1only`: Acc `0.4367` (`0.4154–0.4605`), F1 `0.3762` (`0.3445–0.4044`), invalid `0.0033`
  - Mean ± SD: Acc `0.425 ± 0.028`, F1 `0.359 ± 0.018`
- Completed `zero_shot_seed42` (14,676s / ~4.08h on T4, 2,559 MiB VRAM): Acc `0.000`, F1 `0.000`, invalid `1.000`. Normalized `peak_vram_mib` from `[2559]` to `2559` in `run_metrics.json`.
- Paired bootstrap (`src/eval_harness.py`, `preds` minus `preds2`, `B=2000`):
  - Seed 42 Full − S1-only: Acc boot diff `+0.1788` `[0.0638, 0.3045]`, F1 `+0.1031` `[0.0540, 0.1472]`
  - Seed 43 Full − S1-only: Acc boot diff `+0.1109` `[0.0442, 0.1778]`, F1 `+0.0711` `[0.0354, 0.1035]`
  - Seed 44 Full − S1-only: Acc boot diff `+0.1302` `[0.0530, 0.2072]`, F1 `+0.0837` `[0.0452, 0.1211]`
  - **C3 passed** on all 3 seeds.
- Noted `eval_harness.py` prints `aa.mean() - ab.mean()` in `paired_diff` (slight ratio-estimator offset vs. raw observed difference).
- Next: δ-vector SVD design spec in `docs/decisions.md` (Section 3.1 + Appendix B.1) before implementing `src/delta_analysis.py`.