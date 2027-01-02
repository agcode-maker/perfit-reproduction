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
  - Removed both PDFs from the working tree (history purge completed and verified on 26–27 Dec; see below), committed `seed42_bs8` results, cleaned the Llama notebook, updated `README.md`, and completed `docs/teachback/week1.md` and `docs/code_walkthrough.md`.
  - Installed v2 `scripts/apply_patch.py` (`PERFIT_GRAD_ACCUM` + resumable Stage-2 JSONL) and passed `tests/test_patch_resume.py`.
  - Ran 3-user Colab T4 dry-run (`PERFIT_GRAD_ACCUM=2`, `PERFIT_MAX_USERS=3`) with a manual interrupt after user 0; restart printed `RESUME: 1 users already done` and finished with `124/124` unique predictions (`[0, 1, 2]`).
- Next:
  - Launch 3 headline seeds (`42, 43, 44`) on `Llama-3.2-1B` LaMP-2M with `BS=8 x PERFIT_GRAD_ACCUM=2` (effective batch 16).

---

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

---

## 2026-12-26 to 2026-12-27 — δ-vector SVD analysis (`k=1`, `k=4`, random control), repo cleanup, and mid-eval report
- Did:
  - Implemented and tested `src/delta_extract.py` and `tests/test_delta_extract.py` (all 5 CPU test suites pass: `test_patch_resume`, `test_patch_modes`, `test_eval_harness`, `test_delta_analysis`, `test_delta_extract`).
  - Diagnosed a `0.1468` `fp16` `self_test` failure on Colab T4: verified `fp32` `min_cos >= 0.9999999` and `fp16` per-layer relative L2 `<= 0.0060` (`min_cos >= 0.999983`), proving zero padding/indexing leakage; normalized `self_test()` per layer (`0.005994 < 0.02`), fixed float keys in `_plots()`, and added `utf-8` file encoding on Windows.
  - Completed full 829-user Stage-1 `meta-llama/Llama-3.2-1B` δ-vector extraction on LaMP-2M (`3,181` queries, `0.0%` no-signal BM25) for both `k=1` and `k=4` with `--random-control`, plus re-ran `k=1` with `random_control_summary`:
    - `k=1` (layer 8): `mean_energy_fraction = 0.855`, uncentered ranks `1 / 1 / 4 / 16`, centered ranks `36 / 53 / 83 / 149`, PC1 real/random `23.6×` (`PC2 = 5.0×`).
    - `k=4` (layer 8): `mean_energy_fraction = 0.875`, uncentered ranks `1 / 1 / 3 / 14`, centered ranks `40 / 59 / 92 / 164`, PC1 real/random `35.4×` (`PC2 = 3.4×`).
    - Random-prefix control (`k=1`, layer 8): `mean_energy_fraction = 0.833`, uncentered ranks `1 / 2 / 7 / 35`, centered ranks `63 / 89 / 131 / 219`.
    - Layer sweep (`k=1`): uncentered `r@0.8 = 1` across layers `1–10`, rising to `3–6` in layers `11–15` (mean-energy `0.92` at L1 / `0.95` at L2 → `0.63` at L15; L16 excluded as HF post-RMSNorm).
  - Committed compact `summary.json` and `delta_analysis.png` outputs to `results/delta/` (keeping `deltas.npz` gitignored on Drive), stripped saved outputs across all notebooks in `notebooks/`, and added `notebooks/perfit_delta_svd.ipynb`.
  - **Correction to Dec 23 log entry:** The two PDFs were still present in four older commits (`d1b15ae`, `effa8e1`, `ae7cfb6`, `d360f86`, `.git` ~32 MB). Purged them from Git history via `git filter-repo --invert-paths --path-glob "docs/*.pdf"` and verified `.git` size and GitHub history.
  - Finalized `docs/mid_eval_report.md` and synced `README.md` and `docs/decisions.md` for Dec 27 EOD mid-evaluation.
- Learned (in my own words):
  - Uncentered rank-1 alone is a weak test of personalization because even an equal-length random prefix gets uncentered rank `1` at 80% energy (`83.3%` in its mean). Real history shifts `23.6×–35.4×` further along PC1 and has 32–43% lower centered ranks than equal-length random prefixes (`36` vs. `63` at 80% energy), though random prefixes are not a pure sampling-noise baseline so split-half and wrong-user-history controls are needed to isolate ~3.8-query sampling noise.
- Next (post-mid-eval, trying Modal first if available or institute GPUs after Jan 3):
  - Implement and run LoRA-C, LoRA-P, and OPPU (to test C1) + Stage-2-only ablation, add wrong-user-history and split-half δ-vector controls, then run layer sweep, cold-start, `Llama-3.2-3B`, and `Llama-2-7B` / LaMP-2N δ-vector and multi-seed checks.


---

## 2026-12-30 — Modal setup, smoke tests, and Wave 1 predictions (pre-result)
- Did:
  - Set up Modal Starter (`akarshiitr2029`) with $30.00 monthly compute credits (billing cycle Dec 1–31, 2026; resets Jan 1) and usage limit set to $29; added `huggingface` dashboard secret (`HF_TOKEN`).
  - Integrated `step10_final_push.zip` (`modal_run.py`, `docs/final_push_plan.md`, `scripts/run_perfit.py`, v4 `scripts/apply_patch.py`, updated `src/lora_baselines.py`, and test files), added `runs/` to `.gitignore`, applied v4 patch to local `third_party/PerFit`, and pushed repo commit `4307ae9` to `main` (upstream PerFit pinned at `a3fbd8b`).
  - Local Windows CPU tests passed: `test_patch_resume.py`, `test_patch_modes.py`, and `test_lora_baselines.py` (`test_run_perfit.py` and `test_stage1_user_cap.py` skipped locally due to missing `evaluate` / `torch` on Windows Python 3.15).
  - Diagnosed Smoke Test 2 crash (`ap-iBE15yzQgGjDaObJbXRpgv`): unpinned `peft==0.22.0` + `torch==2.16.0` conflicted with `transformers==4.45.1` (`AttributeError: module 'torch.distributed' has no attribute 'tensor'`). Pinned `torch==2.5.1`, `peft==0.13.2`, and `accelerate==1.0.1` in `modal_run.py`.
  - Passed all Modal Tesla T4 smoke tests (`nvidia-smi` absent in slim image, so `peak_vram` logs `0 MiB`):
    - Smoke 1 (`ap-nZdr2F3nUIgzEb4P04AoQU`, pre-pin, exit 0, 128 s): `/dev/nvidia0` visible, `HF_TOKEN=SET`, `test_run_perfit.py` passed (`0.827`), `test_stage1_user_cap.py` passed (`10 -> 44`, `100 -> 336` stage-1 rows).
    - Smoke 2 (`ap-lcePBtmQJLMyaymk03aWzt`, pinned, exit 0, 124 s): `lora_c --dry-run` finished Stage 1 (`32` rows, `2.18 s` train / `11 s` total) and 2-user inference (`92` predictions in `115 s`).
    - Smoke 3 (`ap-bL1vEFQRs1gZDb4zXHjfM6`, pinned, exit 0, 95 s): `run_perfit.py --name smoke --seed 1 --max-users 2 --s1-users 10` finished Stage 1 (`35 s`, `44` rows, `786,630` trainable params / `0.0637%`) and Stage 2 (`55 s`, 2 users with `71` and `84` samples).
    - OPPU dry-run (`ap-lTxe9a2W27rX8PcrODKeDA`, pinned, exit 0, 107 s): loaded `runs/smoke_stage1`, ran `merge_and_unload()` + per-user `fp16` LoRA (`3.67 s` and `4.16 s` train), and saved `92` predictions in `99 s`.
- Predictions before Wave 1 results (seed 42, `meta-llama/Llama-3.2-1B`, LaMP-2M, Modal T4 FP16):
  - **C1 — `lora_c_seed42` vs. PerFit:** Expect LoRA-C to land around ~`0.39–0.44` accuracy, close to our Stage-1-only 1B results (seed 42 `0.3934 / 0.3595`; 3-seed mean `0.425 ± 0.028 / 0.359 ± 0.018`), because a collective-only LoRA adapter has no user-specific adaptation at test time.
  - **C1 — `oppu_seed42` vs. PerFit:** Expect OPPU to be the closest baseline (likely low-to-mid `0.50s` accuracy) since it also uses collective Stage-1 warmup followed by per-user adaptation. PerFit probably edges it out, though the gap may be close relative to user-level bootstrap uncertainty depending on how much full LoRA overfits ~70–85 training examples per user.
  - **C1 — `lora_p_seed42` vs. PerFit:** Expect LoRA-P to trail sharply (probably ~`0.1–0.2` accuracy, with a higher invalid-output rate) because personalizing the 1B base model from scratch with no collective task warmup leaves output formatting fragile—similar to `zero_shot_seed42` (`0.000`, invalid `1.000`).
  - **PerFit regression (`main`, seed 42):** Expect to land within about ±`0.01–0.02` of the existing seed-42 result (`0.581` Acc / `0.470` F1; `seed42_bs8` was `0.5845 / 0.4816`, paper Table 13 target `0.563 / 0.448`), allowing for minor variation from pinned `torch==2.5.1` / `peft==0.13.2` / `accelerate==1.0.1` and Modal T4 kernels. Will verify with paired bootstrap CIs (`src/eval_harness.py`), not point estimates.
  - **Stage-2-only (`s2only_cp` rank 64 vs. `s2only_p` rank 32):** Expect both to fall slightly below full PerFit (maybe low-to-mid `0.50s` accuracy) since Stage-1-only already lifted base 1B to `0.425` mean accuracy while Stage-2 added `+0.1788` Acc / `+0.1031` F1 on seed 42. Rank 64 matches full PerFit's combined `32+32` capacity so it probably edges out rank 32, unless extra rank overfits small per-user histories.
- Blocked / unsure:
  - `lora_p` has not run on GPU yet (shares the verified LoRA loop); check `user 1/100` to `user 2/100` timing ~15 min after launch and stop if >3 min/user.
  - Still need exact final-evaluation date and remaining Colab Pro compute units confirmed.
  - Re-run `python scripts/apply_patch.py third_party/PerFit` on the Colab/Drive copy before running any Colab jobs (e.g., δ controls).
- Next:
  - Commit and push `modal_run.py` + `docs/log.md` to `main`, then launch all four detached Wave 1 jobs on Modal (`lora_c` + `oppu`, `lora_p`, `main` regression, `s2only_cp` + `s2only_p`) and monitor Modal Usage after ~30 min.

---

## 2026-12-31 — Wave 1 results complete & Wave 2 predictions (pre-result)
- Wave 1 results (`meta-llama/Llama-3.2-1B`, LaMP-2M, seed 42, 3,302 queries / 100 users, Modal T4 FP16):
  - **PerFit (`main_seed42`, Modal regression):** Acc `0.5784` (`0.4955–0.6540`), F1 `0.4692` (`0.4288–0.4945`), invalid `0.0030` (paired vs. Colab `seed42_effbs16`: Acc `-0.0021` `[-0.0083, +0.0039]`, F1 `-0.0006` `[-0.0093, +0.0088]`).
  - **OPPU (`oppu_seed42`):** Acc `0.5497` (`0.4652–0.6302`), F1 `0.4303` (`0.3911–0.4518`), invalid `0.0006` (PerFit − OPPU: Acc `+0.0288` `[+0.0060, +0.0553]`, F1 `+0.0389` `[+0.0081, +0.0678]`; suggestive pending seeds 43–44).
  - **LoRA-C (`lora_c_seed42`):** Acc `0.3967` (`0.3418–0.4602`), F1 `0.3503` (`0.3109–0.3893`), invalid `0.0006` (PerFit − LoRA-C: Acc `+0.1817`, F1 `+0.1190`).
  - **LoRA-P (`lora_p_seed42`):** Acc `0.1575` (`0.0000–0.3253`), F1 `0.0508` (`0.0000–0.0619`), invalid `0.8050` (PerFit − LoRA-P: Acc `+0.4210`, F1 `+0.4184`; 98/100 users emit invalid tags).
  - **Stage-2-only rank 64 (`s2only_cp`):** Acc `0.3789` (`0.2482–0.5000`), F1 `0.2442` (`0.1955–0.2690`), invalid `0.2520` (PerFit − `s2only_cp`: Acc `+0.1996`, F1 `+0.2251`).
  - **Stage-2-only rank 32 (`s2only_p`):** Acc `0.3128` (`0.1647–0.4497`), F1 `0.1997` (`0.1419–0.2293`), invalid `0.4694` (PerFit − `s2only_p`: Acc `+0.2656`, F1 `+0.2696`).
  - **Diagnosis note:** Stage-2-only invalid rate strongly tracks profile size (Spearman `-0.82` for r64, `-0.79` for r32; 73% invalid in smallest third vs. 10% in largest third for r64), pointing to under-training of the output format in 2 epochs without Stage-1 warmup.
- Infrastructure & launch notes:
  - Applied absolute-path fix in `scripts/run_perfit.py` + regression test `7c` in `tests/test_run_perfit.py`; added `scripts/launch_wave.py` and `logs/` to `.gitignore`; kept `torch==2.5.1`, `peft==0.13.2`, `accelerate==1.0.1` pins in `modal_run.py`.
  - Pushed commit `76c2cc9` and verified `tests/test_run_perfit.py` on Modal (`ap-S1RNfmwh1Iyh36Vhwy2tFd`, `ALL run_perfit TESTS PASSED`, exit 0 in 125 s).
  - Launched all 10 Wave 2 jobs (`layer0/3/6/9/12/15`, `cold10`, `cold100`, `s2only_cp_e6`, `base43_c_oppu`) and all 4 Wave 3 jobs (`base43_p`, `base44_c_oppu`, `base44_p`, `main_3b`), staggering retries after hitting Modal's `AppCreate` burst rate limit (`RESOURCE_EXHAUSTED`). Stopped a duplicate `base44_p` container (`ap-74YPvvWlMnJTRUqdl5u4DG`) while keeping the original (`ap-ScVzxmLXLBumNLvTVHmNcz`); verify `3302` queries on `lora_p_seed44` when scoring.
- Predictions before Wave 2 results (`Llama-3.2-1B`, LaMP-2M, seed 42):
  - **Layer 15 collapse (`layer15` vs. `layer0..12`):** Expect `layer15` (final transformer block of 16) to degrade noticeably compared to mid-layers (`layer6`/`layer9`)—likely collapsing or dropping sharply just like layer 31/32 in the paper's Table 11, consistent with our δ-vector layer sweep showing mean-energy fraction falling from `0.95` at L2 to `0.63` at L15 and uncentered rank rising at L11–15.
  - **Cold start (`cold100` vs. `cold10` vs. full PerFit):** Expect `cold100` (100 of 829 Stage-1 users, ~336 rows) to come within a few percentage points of full PerFit (`~0.54–0.57` Acc) because ~336 examples should be enough to lock in the 15-tag output format and general task structure, while `cold10` (~44 rows) will trail significantly due to weaker format warmup.
  - **6-epoch Stage-2-only (`s2only_cp_e6`):** Expect 6 epochs (3× more gradient steps per user) to sharply cut the `25.2%` invalid-output rate—especially on the smallest-profile users—and lift accuracy into the mid-`0.40s` to low-`0.50s`, though probably still slightly below full PerFit if small-history users overfit their own label distribution.



---

## 2026-12-31 (later) — Wave 2 & Wave 3 complete (14/14 scored)
- All 14 Wave 2 + Wave 3 jobs completed cleanly on Modal (`3,302` queries / `100` users each) and scored via `src/eval_harness.py` (`B=2000` user-level bootstrap).
- Resumption & deviation notes:
  - `layer15` and `main_3b` were interrupted mid-Stage-2 at `05:52 IST` (`RemoteError` cancellation signal; billing fine at `$8.73 / $25` limit at interruption time, `$21.27` credits left before resuming) and resumed cleanly from `predictions.partial.jsonl` (`layer15` resumed T4 → T4 from user 38, `ap-xGhLje31IQwm4HwdydnqqG`, finished `07:57 IST`; `main_3b` briefly stopped again at user 16, then resumed on A100-40GB, `ap-w4ZqHsf2zmWUrrfx8I9lJ6`, finished `07:13 IST`, same `--bs 4 --ga 4`, FP16 base). **Deviation:** `main_3b` switched GPUs mid-run (T4 → A100-40GB); `fp16` numerics differ slightly between GPU architectures (unlikely to affect a ~6-point margin, recorded as a deviation).
  - `lora_p` seed sanity check: exact string agreement `1628/3302` (`49.3%`, seed 42 vs. 43) and `1653/3302` (`50.1%`, seed 43 vs. 44); identical accuracy (`0.1575`) and invalid rate (`0.8050`) across all 3 seeds likely reflect the same large-profile users remaining valid while ~80.5% of queries fail format.
- **C1 3-seed baselines (`meta-llama/Llama-3.2-1B`, LaMP-2M, seeds 42–44, Modal T4 FP16):**
  - **PerFit (`effbs16`, Colab reference 3-seed mean ± SD):** Acc `0.571 ± 0.011`, F1 `0.451 ± 0.029`, invalid `0.0026` (seed 42 Modal regression: `0.5784 / 0.4692`, invalid `0.0030`).
  - **OPPU:** seed 42 `0.5497 / 0.4303`, seed 43 `0.5557 / 0.4361`, seed 44 `0.5566 / 0.4369` → mean ± SD **`0.554 ± 0.004` / `0.434 ± 0.004`**, invalid `0.0006`.
  - **LoRA-C:** seed 42 `0.3967 / 0.3503`, seed 43 `0.3985 / 0.3476`, seed 44 `0.4025 / 0.3534` → mean ± SD **`0.399 ± 0.003` / `0.350 ± 0.003`**, invalid `0.0006`.
  - **LoRA-P:** seed 42 `0.1575 / 0.0508`, seed 43 `0.1575 / 0.0515`, seed 44 `0.1575 / 0.0515` → mean ± SD **`0.158 ± 0.000` / `0.051 ± 0.000`**, invalid `0.8050`.
  - **Paired PerFit − OPPU:** seed 42 (vs. Modal `main_seed42`) Acc `+0.0288 [+0.0060, +0.0553]`, F1 `+0.0389 [+0.0081, +0.0678]`; seed 43 (vs. Colab `effbs16`) Acc `+0.0039 [-0.0172, +0.0301]`, F1 `-0.0191 [-0.0524, +0.0140]`; seed 44 (vs. Colab `effbs16`) Acc `+0.0154 [-0.0058, +0.0423]`, F1 `+0.0282 [-0.0016, +0.0587]`.
- **Single-layer sweep (`Llama-3.2-1B`, seed 42, Modal T4 FP16):**
  - `layer0`: Acc `0.5460` (`0.4674–0.6184`), F1 `0.4021` (`0.3656–0.4254`), invalid `0.0051`
  - `layer3`: Acc `0.5899` (`0.5145–0.6555`), F1 `0.4726` (`0.4333–0.4974`), invalid `0.0024` (`layer3 − main`: Acc `+0.0115 [-0.0041, +0.0295]`, F1 `+0.0034 [-0.0186, +0.0252]`)
  - `layer6`: Acc `0.5896` (`0.5110–0.6613`), F1 `0.4757` (`0.4353–0.5007`), invalid `0.0024` (`layer6 − main`: Acc `+0.0112 [-0.0019, +0.0264]`, F1 `+0.0065 [-0.0144, +0.0274]`)
  - `layer9`: Acc `0.5581` (`0.4747–0.6317`), F1 `0.4164` (`0.3759–0.4410`), invalid `0.0030`
  - `layer12`: Acc `0.4830` (`0.3892–0.5679`), F1 `0.3240` (`0.2875–0.3469`), invalid `0.0045`
  - `layer15`: Acc `0.0000` (`0.0000–0.0000`), F1 `0.0000` (`0.0000–0.0000`), invalid `1.0000` (`layer15 − main`: Acc `-0.5784 [-0.6540, -0.4955]`, F1 `-0.4692 [-0.4945, -0.4288]`; echoed candidate tag list like `zero_shot_seed42`)
- **Cold-start & 6-epoch Stage-2-only (`Llama-3.2-1B`, seed 42, Modal T4 FP16):**
  - `cold10` (10 S1 users / 44 rows): Acc `0.4718` (`0.3658–0.5698`), F1 `0.3264` (`0.2810–0.3517`), invalid `0.0424`
  - `cold100` (100 S1 users / 336 rows): Acc `0.5194` (`0.4278–0.6029`), F1 `0.4071` (`0.3621–0.4332`), invalid `0.0112` (`main − cold100`: Acc `+0.0591 [+0.0423, +0.0793]`, F1 `+0.0622 [+0.0426, +0.0850]`)
  - `s2only_cp_e6` (rank 64, 6 epochs, 0 S1 users): Acc `0.4794` (`0.3718–0.5804`), F1 `0.3436` (`0.2978–0.3668`), invalid `0.0182` (`main − s2only_cp_e6`: Acc `+0.0990 [+0.0661, +0.1404]`, F1 `+0.1256 [+0.0964, +0.1602]`)
- **3B scaling check (`main_3b`, `meta-llama/Llama-3.2-3B`, seed 42, LaMP-2M, `--bs 4 --ga 4`, T4 → A100-40GB resume deviation):**
  - Acc `0.6405` (`0.5754–0.6987`), F1 `0.5370` (`0.5021–0.5602`), invalid `0.0030` (`main_3b − 1B main_seed42`: Acc `+0.0621 [+0.0417, +0.0860]`, F1 `+0.0677 [+0.0515, +0.0874]`).
- **Pre-result prediction review:**
  - `layer15` collapse: confirmed (`0.0000`, `100%` invalid), with an unexpected early-mid single-layer peak (`layer3`/`layer6` show no detectable difference from 3-layer `7;9;11` at 1/3 params, single seed).
  - `s2only_cp_e6`: format-collapse hypothesis supported (`25.2% -> 1.82%` invalid, `+10.1` pts Acc), yet full PerFit still leads by `+9.9` pts Acc / `+12.6` pts F1.
  - `cold100`: lower than predicted (`0.54–0.57` predicted vs. `0.5194` actual). Combined with `s2only_cp_e6`, this supports (single seed, single configuration)—rather than proves—that Stage 1 provides both format warmup (addressed by 10–100 S1 users or 6 S2 epochs) and ~6–10 pts Acc of collective generalization that per-user training does not recover alone.

---

## 2026-12-31 (Wave 4 prep) — δ-vector controls integrated & pre-result predictions
- Integrated `step12.zip` (`modal_run.py`, `scripts/launch_wave.py`, `src/delta_analysis.py`, `src/delta_extract.py`, `tests/test_delta_controls.py`).
- Verified `modal_run.py` preserves `gpu="A100-40GB"` and package pins (`torch==2.5.1`, `peft==0.13.2`, `accelerate==1.0.1`) while adding `memory=32768` for `delta7b`; verified `python scripts/launch_wave.py 4 --dry-run` matches all 7 priority-ordered jobs (no full 7B PerFit run).
- Local Windows CPU tests (`Python 3.15`, no `torch`): `tests/test_delta_analysis.py` and `tests/test_delta_extract.py` passed; the NumPy/CPU portion of `tests/test_delta_controls.py` passed (`signal top1 1.00`, `noise 0.017`, `chance 0.008`, `true/true 1.0`, `rand/rand 0.017`, `true/wrong 0.0`, `wrong-user records OK`); full `test_delta_controls.py` (including `torch` section) will be verified on Modal immediately after pushing.
- Applied wording caveats in `README.md` and `docs/log.md`: `L3`/`L6` vs. `7;9;11` framed as "no detectable difference, single seed"; `main_3b` T4 → A100-40GB resume noted as an `fp16` GPU-change deviation; Stage-1 two-role finding framed as "supported (single seed, single configuration), not proven."
- **Predictions before Wave 4 results:**
  - **δ-vector split-half & wrong-user controls (`delta1b_ctrl`, 1B L8):**
    - `true/true`: Expect user identification well above chance (`1/n`), indicating the centered δ-vector subspace (`r@0.8 = 36`) carries real user-consistent signal rather than pure 3.8-query sampling noise, though well below `1.00` given small per-user query counts.
    - `rand/rand`: Expect to sit right near chance (`~1/n`), confirming equal-length random prefixes carry no user-identifiable signal.
    - `true/wrong`: Expect to drop sharply below `true/true` toward chance if the centered signal is driven by the user's retrieved history; if `true/wrong` stays materially above chance, it would indicate a substantial part of the "user-specific" shift comes from user-correlated query content rather than history.
  - **`delta7b` (`Llama-2-7B`, L16, Paper Table 5 target `1/1/3/12`):** Expect uncentered ranks closely matching Table 5 (`~1/1/3–4/12–16`) with a high mean-energy share (`~0.85+`), and centered ranks in the tens (similar to 1B) with `true/true >> rand/rand`.
  - **`base3b_c_oppu` and `base3b_p` (3B baselines vs. 3B PerFit `0.6405 / 0.5370`):** Expect the same ordering as 1B (`PerFit ≈ OPPU > LoRA-C >> LoRA-P`), with 3B lifting OPPU into the low `0.60s` (likely within ~1–3 pts of 3B PerFit), LoRA-C into the mid-`0.40s`, and LoRA-P still trailing heavily on invalid outputs though higher than 1B's `0.158`.
  - **`main_3b_s43` / `main_3b_s44`:** Expect both seeds to land within ~±`0.015–0.025` of seed 42 (`0.6405 / 0.5370`), running purely on A100-40GB so we can also check whether seed 42's T4 → A100 split introduced any visible offset.
  - **`smoke7b` (3 users, A100-40GB, `--bs 2 --ga 8`):** Expect it to fit in 40 GB VRAM under FP16 (`~14 GB` weights + activations) and report per-user Stage-2 timing to plan a 7B run on the Jan 1 credit reset (no full 7B PerFit run tonight).

---

## 2026-12-31 (Wave 4 complete) — δ-vector controls, 7B Table 5 + smoke test, and 3B C1 + 3-seed PerFit (7/7 scored)
- All 7 Wave 4 jobs completed cleanly on Modal (`exit code 0` each; total Wave 4 spend `$9.35`, `$9.02` December credits left unspent, `0` active containers). Verified `tests/test_delta_controls.py` end-to-end on Modal T4 (`ap-TcnqKBfHFxN1J3NUDiAKpo`, `ALL DELTA CONTROL TESTS PASSED`, exit 0 in `8 s`) before launch.
- **δ-vector split-half & wrong-user controls (`LaMP-2M`, `k=1`, 829 S1 users, `n=287` split-half users, chance `1/287 = 0.0035`):**
  - **`delta1b_ctrl` (`meta-llama/Llama-3.2-1B`, L8, T4, `355 s`):**
    - Mean-energy `0.855`; uncentered ranks `1 / 1 / 4 / 16`; centered ranks `36 / 53 / 83 / 149` (matches prior 1B run).
    - Split-half top-1: `true/true` **`0.167`** (`~48×` chance, `se 0.022`, `same-cos +0.337`, `diff-cos -0.001`); `rand/rand` **`0.007`** (`se 0.005`, `+0.027`); `true/wrong` **`0.000`** (`se 0.000`, `-0.004`); `wrong/wrong` **`0.003`** (`se 0.003`, `+0.004`).
  - **`delta7b` (`meta-llama/Llama-2-7b-hf`, L16, A100-40GB, `527 s`):**
    - Mean-energy `0.865`; uncentered ranks **`1 / 1 / 3 / 14`** (Paper Table 5 reproduced, with the 95% rank 2 above the paper's `12`); centered ranks **`41 / 65 / 110 / 209`**.
    - Split-half top-1: `true/true` **`0.195`** (`~56×` chance, `se 0.023`, `same-cos +0.375`, `diff-cos -0.001`); `rand/rand` **`0.007`** (`se 0.005`, `+0.039`); `true/wrong` **`0.000`** (`se 0.000`, `+0.020`); `wrong/wrong` **`0.007`** (`se 0.005`, `+0.016`).
- **3B PerFit 3-seed & seed-42 C1 baselines (`meta-llama/Llama-3.2-3B`, LaMP-2M, A100-40GB, `3,302` queries / `100` users):**
  - **PerFit (`main_3b`, `--bs 4 --ga 4`):**
    - Seed 42 *(T4 → A100 deviation)*: Acc `0.6405` (`0.5754–0.6987`), F1 `0.5370` (`0.5021–0.5602`), inv `0.0030`
    - Seed 43 *(pure A100, `4,623 s`)*: Acc `0.6451` (`0.5779–0.7046`), F1 `0.5312` (`0.4973–0.5531`), inv `0.0027`
    - Seed 44 *(pure A100, `4,000 s`)*: Acc `0.6457` (`0.5791–0.7054`), F1 `0.5382` (`0.5018–0.5621`), inv `0.0027`
    - **3-seed mean ± SD:** Acc **`0.6438 ± 0.0028`**, F1 **`0.5355 ± 0.0037`**, inv `0.0028`.
    - Pairwise seed diffs (no detectable difference across any pair): `s42 − s43` Acc `-0.0045 [-0.0129, +0.0049]`, F1 `+0.0058 [-0.0078, +0.0195]`; `s42 − s44` Acc `-0.0051 [-0.0147, +0.0051]`, F1 `-0.0013 [-0.0162, +0.0137]`; `s43 − s44` Acc `-0.0006 [-0.0106, +0.0092]`, F1 `-0.0070 [-0.0214, +0.0078]`.
  - **3B baselines (seed 42, A100-40GB):**
    - `oppu_3b_seed42` (`357 s` S2): Acc `0.5975` (`0.5206–0.6672`), F1 `0.4920` (`0.4545–0.5155`), inv `0.0006` (`3B PerFit − OPPU`: Acc `+0.0430 [+0.0215, +0.0703]`, F1 `+0.0449 [+0.0181, +0.0721]`).
    - `lora_c_3b_seed42`: Acc `0.4567` (`0.4009–0.5218`), F1 `0.4095` (`0.3610–0.4577`), inv `0.0006` (`3B PerFit − LoRA-C`: Acc `+0.1838 [+0.0716, +0.2926]`, F1 `+0.1274 [+0.0687, +0.1692]`).
    - `lora_p_3b_seed42` (`3,096 s`): Acc `0.1638` (`0.0000–0.3416`), F1 `0.0624` (`0.0000–0.0853`), inv `0.8047` (`3B PerFit − LoRA-P`: Acc `+0.4767 [+0.3504, +0.6020]`, F1 `+0.4746 [+0.4297, +0.5355]`).
- **7B smoke test (`smoke7b`, `meta-llama/Llama-2-7b-hf`, `--layers "14;18;22" --bs 2 --ga 8 --max-users 3 --s1-users 10`, A100-40GB):**
  - Stage 1 (`10` S1 users / `44` rows): `231 s` total (`train_runtime 19.55 s`, `6.75 samples/s`), `peak_vram = 15,589 MiB`.
  - Stage 2 (`3` test users): `247 s` total (~`82 s/user` end-to-end incl. load; per-user `train_runtime` `15.61 s`, `18.22 s`, `11.03 s`), `peak_vram = 15,469 MiB`.
  - Total runtime `480 s`; fits comfortably in 40 GB VRAM (~15.2 GiB).
- **Pre-result prediction review:**
  - `delta1b_ctrl` & `delta7b`: All three control predictions confirmed—`true/true` (`0.167` ≈ `48×` chance at 1B, `0.195` ≈ `56×` chance at 7B vs. `1/287 = 0.0035`) sits far above the `rand/rand` floor (`0.007`), and `true/wrong` drops to **`0.000`** on both models, showing the centered user-specific shift depends on which history was retrieved rather than query content. 7B uncentered ranks reproduced (`1/1/3/14`), with the 95% rank 2 above Paper Table 5's `12`.
  - `base3b_*`: Ordering confirmed (`PerFit > OPPU > LoRA-C >> LoRA-P`); 3B PerFit beats 3B OPPU by `+4.3` Acc / `+4.5` F1 (wider than the predicted `1–3` pts on seed 42), while `lora_p_3b` fails to improve from 1B to 3B (`0.158 -> 0.164`, invalid `80.5% -> 80.5%`).
  - `main_3b_s43` / `s44`: Landed tighter than predicted (`±0.003` Acc / `±0.004` F1 SD) with no detectable offset from seed 42's T4 → A100 split.

---

## 2026-12-31 (Wave 5 prep) — Wave 4 caveats recorded & 7B anchor launch (`main_7b`)
- **Wave 4 reporting caveats recorded:**
  - **7B Table 5 δ-vector SVD (`1/1/3/14`, mean-energy `0.865`):** State as "reproduced, with the 95% rank 2 above the paper's 12" (not an exact match).
  - **δ-vector split-half & wrong-user controls (`n=287`, chance `1/287 = 0.0035`; `true/true` `0.167` ≈ `48×` at 1B, `0.195` ≈ `56×` at 7B; `rand/rand` `0.007`; `true/wrong` `0.000`):**
    1. Split-half uses only the `287` users with `>= 4` queries, leaving `2–3` queries per half, so true reliability is underestimated.
    2. `true/wrong = 0.000` shows a user's centered δ depends on which history was retrieved rather than query content, **but that alone does not show it encodes user preferences** (do not claim preference encoding).
    3. Single-seed, single-task result (`LaMP-2M`).
  - **3B C1 & LoRA-P:** 3B PerFit (`0.644 ± 0.003` over 3 seeds) beats 3B OPPU (`0.598`, paired `+4.3 [+2.2, +7.0]`), making C1 clear at 3B, though OPPU's own seed variance at 3B is still single-seed (`seed 42`). LoRA-P does not improve from 1B to 3B (`invalid rate 80.5% -> 80.5%`), showing its failure is about training from a tiny history rather than model size.
- **Wave 5 setup (`main_7b`, seed 42, Modal A100-40GB, 200-min cap ≈ `$7.3` max from `$9.02` remaining December credit):**
  - Updated `scripts/launch_wave.py` with `WAVES["5"]` using the upstream Movie Tagging preset from `third_party/PerFit/run.sh`: `meta-llama/Llama-2-7b-hf`, `--layers "14;15"`, `--rank 32`, `--user-rank 4`, 3 Stage-1 epochs / 4 Stage-2 epochs, `--bs 4 --ga 4` (effective batch 16).
  - Intentionally differs from our 1B/3B setup (`7;9;11`, ranks `32/32`, 2 S2 epochs) so the 7B anchor tests C2 under the paper's own settings.
- **Prediction before Wave 5 result (`main_7b`, seed 42):**
  - Expect `Llama-2-7b-hf` to fit comfortably in A100-40GB at `--bs 4 --ga 4` (`smoke7b` peaked at `15.6 GiB` at `--bs 2`).
  - Expect Stage 1 to take ~`25–30 min` and Stage 2 ~`1.5–2 hr` (~`55–70 s/user`, ~$5.5–7 estimated, extrapolated from 3 users); if the 200-min cap hits before user 100, Stage 1 and `predictions.partial.jsonl` persist on `perfit-vol` and re-running the same command on the Jan 1 credit resumes cleanly.
  - Will compare the single-seed 7B score against Paper Table 2's 7B row accounting for ~±8 pts of user-sampling 95% CI uncertainty.


  ---

## 2026-12-31 (Wave 5 complete) — 7B anchor (`main_7b`, seed 42) reproduces Table 2
- **`main_7b` (`meta-llama/Llama-2-7b-hf`, seed 42, upstream Movie Tagging preset `14;15`, ranks `32/4`, 3 S1 / 4 S2 epochs, `--bs 4 --ga 4`, Modal A100-40GB, `ap-gXwOL6yok30IpEPkLYTj63`, repo commit `184ba5b`):**
  - **Runtime & VRAM:** Stage 1 `624 s` (`10.4 min`, `17,569 MiB` peak VRAM); Stage 2 `4,914 s` (`81.9 min`, `~49.1 s/user`, `17,241 MiB` peak VRAM); total `5,554 s` (`92.6 min`, `exit code 0`).
  - **Cost:** `$3.85` spent (`$9.02 -> $5.17` remaining on December credit; `$24.83 / $29.00` total December spend; `0` active apps).
  - **Evaluation (`3,302` queries, `100` users, `B=2000` user-level bootstrap):**
    - Accuracy **`0.6302`** (`95% CI 0.5587–0.6930`) vs. Paper Table 2 **`0.630`** (`+0.0002`, paper inside 95% CI).
    - Macro-F1 **`0.5278`** (`95% CI 0.4890–0.5542`) vs. Paper Table 2 **`0.518`** (`+0.0098`, paper inside 95% CI).
    - Invalid-output rate **`0.0018`** (`6 / 3,302` queries—lowest PerFit invalid rate across 1B, 3B, and 7B).
  - **Verdict:** C2 passes on the paper's own 7B backbone (single seed, ~±6–7 pts user-sampling 95% CI uncertainty).

---

## 2026-12-31 (Wave 6 complete) — 7B C1 baselines (`lora_c_7b_seed42` & `oppu_7b_seed42`)
- **`base7b_c_oppu` (`meta-llama/Llama-2-7b-hf`, seed 42, `--micro-batch 2 --grad-accum 8 --gen-batch 4`, Modal A100-40GB, `ap-wF6sGTCCFvCW50FzannuEN`, 110-min cap):**
  - Completed cleanly in `1,646 s` (`27.4 min`, `exit code 0`) for `$1.14` (`$5.17 -> $4.03` remaining on December credit; `$25.97 / $29.00` total December spend; `0` active apps).
  - LoRA-P was intentionally skipped at 7B (identical `80.5%` invalid-output failure at 1B and 3B).
- **Evaluation (`3,302` queries, `100` users, `B=2000` user-level bootstrap):**
  - **`lora_c_7b_seed42`:** Acc **`0.4715`** (`0.4180–0.5327`), F1 **`0.4214`** (`0.3739–0.4674`), invalid `0.0009`.
  - **`oppu_7b_seed42`:** Acc **`0.6114`** (`0.5371–0.6790`), F1 **`0.5025`** (`0.4666–0.5252`), invalid `0.0009`.
- **Paired comparisons vs. `main_7b` (`0.6302 / 0.5278`):**
  - `main_7b − oppu_7b_seed42`: Acc **`+0.0188`** `[+0.0025, +0.0376]`, F1 **`+0.0253`** `[+0.0043, +0.0453]` (both 95% CIs exclude 0).
  - `main_7b − lora_c_7b_seed42`: Acc **`+0.1587`** `[+0.0405, +0.2684]`, F1 **`+0.1063`** `[+0.0477, +0.1472]` (both 95% CIs exclude 0).
- **Verdict:** C1 holds at 7B on seed 42 (single-seed comparison).
- **Next:** Run the Colab `bf16` check, then freeze experiments by Jan 4 and begin writing the final report.

---

## 2027-01-01 (Waves 7 & 8 complete) — 3-seed 7B C1 & Table 2 reproduction settled
- **Wave 7 (`base7b_43` & `base7b_44`, `meta-llama/Llama-2-7b-hf`, Modal A100-40GB, remaining December credit):**
  - Completed cleanly in `1,630 s` (`base7b_43`) and `1,653 s` (`base7b_44`, `exit code 0` each) before the Jan 1 UTC credit reset.
  - **`lora_c_7b` (seeds 42–44):** `0.4715 / 0.4214` (42), `0.4549 / 0.4082` (43), `0.4609 / 0.4188` (44) → 3-seed mean ± SD **`0.4624 ± 0.0084` / `0.4161 ± 0.0070`**, invalid `0.0011`.
  - **`oppu_7b` (seeds 42–44):** `0.6114 / 0.5025` (42), `0.6127 / 0.5025` (43), `0.6118 / 0.4986` (44) → 3-seed mean ± SD **`0.6120 ± 0.0007` / `0.5012 ± 0.0023`**, invalid `0.0009`.
- **Wave 8 (`main_7b_s43` & `main_7b_s44`, upstream preset `14;15`, `32/4`, 4 S2 ep, `--bs 4 --ga 4`, Modal A100-40GB, fresh January credit):**
  - Completed cleanly in `5,547 s` (`main_7b_s43`) and `3,335 s` (`main_7b_s44`, `exit code 0` each) for `$7.56` total (`$22.44` remaining on January credit; `0` active apps).
  - **`main_7b` (seeds 42–44):** `0.6302 / 0.5278` (42, inv `0.0018`), `0.6345 / 0.5276` (43, inv `0.0012`), `0.6326 / 0.5339` (44, inv `0.0009`) → 3-seed mean ± SD **`0.6324 ± 0.0022` / `0.5298 ± 0.0036`**, invalid `0.0013` (vs. Paper Table 2 `0.630 / 0.518`).
- **Paired `main_7b − oppu_7b` (`B=2000` user-level bootstrap, 3/3 seeds exclude 0):**
  - Seed 42: Acc `+0.0188 [+0.0025, +0.0376]`, F1 `+0.0253 [+0.0043, +0.0453]`
  - Seed 43: Acc `+0.0218 [+0.0045, +0.0439]`, F1 `+0.0250 [+0.0007, +0.0496]`
  - Seed 44: Acc `+0.0209 [+0.0037, +0.0430]`, F1 `+0.0352 [+0.0136, +0.0563]`
- **Paired `main_7b − lora_c_7b` (3/3 seeds exclude 0):**
  - Seed 42: Acc `+0.1587 [+0.0405, +0.2684]`, F1 `+0.1063 [+0.0477, +0.1472]`
  - Seed 43: Acc `+0.1796 [+0.0548, +0.2974]`, F1 `+0.1194 [+0.0591, +0.1620]`
  - Seed 44: Acc `+0.1717 [+0.0441, +0.2909]`, F1 `+0.1151 [+0.0515, +0.1570]`
- **Verdict:** C1 and C2 are supported across 3 seeds on the paper's own 7B backbone (paired CIs cover test-user sampling per seed; 7B LoRA-P queued in Wave 9) (LoRA-P skipped on purpose).


---

## 2027-01-01 (Wave 9 prep) — Pre-result predictions (`s2only7b`, `base7b_p`, `base3b_43/44`)
- **Wave 9 scope (`$22.44` January credit remaining; estimated `~$13–14` total, leaving `~$9` cushion):**
  - `s2only7b_cp` (`Llama-2-7b-hf`, seed 42, `14;15`, `--fresh-rank 36`, 4 S2 ep, A100, 150-min cap): Paper Table 4 "Stage-2 (C+P)" (`LRank 32 + ULRank 4`).
  - `s2only7b_p` (`Llama-2-7b-hf`, seed 42, `14;15`, `--fresh-rank 4`, 4 S2 ep, A100, 150-min cap): Paper Table 4 "Stage-2 (P)".
  - `base7b_p` (`Llama-2-7b-hf`, seed 42, LoRA-P, A100, 200-min cap): Completes the C1 baseline table at 7B.
  - `base3b_43`, `base3b_44` (`Llama-3.2-3B`, seeds 43 & 44, LoRA-C + OPPU, A100, 100-min cap each): Completes 3-seed C1 baselines at 3B.
- **Predictions before Wave 9 results:**
  - **`s2only7b_cp` & `s2only7b_p` (Paper Table 4 targets: `0.62` and `0.60` at 7B):** Expect both to land much closer to the paper's `0.60–0.62` range than 1B (`0.38` / `0.31`), with low invalid-output rates, because `Llama-2-7b-hf` with 4 Stage-2 epochs should lock onto the 15-tag format from a small user history far more easily than 1B with 2 epochs. If they still collapse far below `0.60` with high invalid rates, that would point to a bug in the `--fresh-rank` Stage-2-only patch rather than 1B capacity.
  - **`base7b_p` (7B LoRA-P, seed 42):** Expect it to either remain weak with a high invalid-output rate (like 1B `0.158` and 3B `0.164`, both `80.5%` invalid) if per-user LoRA without Stage-1 warmup fails on tiny histories regardless of scale, or jump modestly if 7B's stronger base formatting rescues more small-profile users—still well below 7B PerFit (`0.632`) and OPPU (`0.612`).
  - **`base3b_43` & `base3b_44` (3B LoRA-C & OPPU):** Expect tight cross-seed consistency similar to 1B and 7B—3B OPPU around `0.595–0.605` Acc (keeping the ~`+4` pt gap below 3B PerFit's `0.644 ± 0.003`) and 3B LoRA-C around `0.45–0.46` Acc.

  ---

## 2027-01-01 (Wave 9 complete) — 3B 3-seed C1, 7B LoRA-P, and 7B Table 4 Stage-2-only (5/5 scored + audit)
- **Platform, runtime & spend:** All 5 Modal A100 jobs completed (`exit code 0`, `3,302` queries / `100` users, `3,302` unique query IDs verified on every run). Workspace spend reached `$26.30 / $29.00` (`$3.70` credits remaining) at `23:14 IST`, 3 minutes before the last job (`s2only7b_p`) stopped at `23:17 IST` (`0` active apps).
- **3B C1 baselines completed (`meta-llama/Llama-3.2-3B`, LaMP-2M, seeds 42–44, Modal A100, `B=2000` user bootstrap):**
  - `base3b_43` (`659 s`) & `base3b_44` (`664 s`):
    - **`lora_c_3b`:** seed 42 `0.4567 / 0.4095`, seed 43 `0.4525` (`0.3936–0.5213`) / `0.4077` (`0.3593–0.4572`), seed 44 `0.4509` (`0.3923–0.5189`) / `0.4075` (`0.3618–0.4548`) → 3-seed mean ± SD **`0.4534 ± 0.0030` / `0.4082 ± 0.0011`**, invalid `0.0006`.
    - **`oppu_3b`:** seed 42 `0.5975 / 0.4920`, seed 43 `0.5942` (`0.5160–0.6648`) / `0.4882` (`0.4487–0.5145`), seed 44 `0.5978` (`0.5217–0.6660`) / `0.4907` (`0.4518–0.5171`) → 3-seed mean ± SD **`0.5965 ± 0.0020` / `0.4903 ± 0.0019`**, invalid `0.0006`.
  - **Paired `main_3b − oppu_3b` (3/3 seeds exclude 0):**
    - Seed 42: Acc `+0.0430 [+0.0215, +0.0703]`, F1 `+0.0449 [+0.0181, +0.0721]`
    - Seed 43: Acc `+0.0509 [+0.0302, +0.0781]`, F1 `+0.0430 [+0.0176, +0.0701]`
    - Seed 44: Acc `+0.0478 [+0.0270, +0.0748]`, F1 `+0.0476 [+0.0201, +0.0750]`
  - **Paired `main_3b − lora_c_3b` (3/3 seeds exclude 0):**
    - Seed 42: Acc `+0.1838 [+0.0716, +0.2926]`, F1 `+0.1274 [+0.0687, +0.1692]`
    - Seed 43: Acc `+0.1926 [+0.0743, +0.3063]`, F1 `+0.1236 [+0.0669, +0.1650]`
    - Seed 44: Acc `+0.1947 [+0.0758, +0.3071]`, F1 `+0.1307 [+0.0705, +0.1729]`
  - **Verdict:** C1 is supported across 3/3 seeds at 3B (`main_3b` `0.6438 ± 0.0028 / 0.5355 ± 0.0037`), resolving the earlier single-seed OPPU caveat.
- **7B LoRA-P & 7B Table 4 Stage-2-only (`meta-llama/Llama-2-7b-hf`, seed 42, `14;15`, `f7+l7`, `eff_bs=16`, `lr=1e-4`):**
  - **`lora_p_7b_seed42`** (`base7b_p`, `6,280 s`, LoRA `r=8`, `q/v`, 2 ep, `--micro-batch 8 --grad-accum 2`): Acc **`0.1660`** (`0.0000–0.3460`), F1 **`0.0667`** (`0.0000–0.0960`), invalid **`0.8047`** (`2,657 / 3,302`). Paired `main_7b − lora_p_7b`: Acc `+0.4643 [+0.3410, +0.5890]`, F1 `+0.4610 [+0.4093, +0.5261]`.
  - **`s2only7b_cp`** (`--fresh-rank 36`, 4 S2 ep, `--bs 4 --ga 4`, `peak_vram 16,739 MiB`, `A100-SXM4-80GB`): Acc **`0.4437`** (`0.3239–0.5502`), F1 **`0.3236`** (`0.2680–0.3502`), invalid **`0.2305`** (`761 / 3,302`; implied valid-only Acc `~0.577` on `2,541` queries). Paired `main_7b − s2only7b_cp`: Acc `+0.1866 [+0.1364, +0.2494]`, F1 `+0.2041 [+0.1744, +0.2458]`. Paper Table 4 target: `~0.62` (**not reproduced**).
  - **`s2only7b_p`** (`--fresh-rank 4`, 4 S2 ep, `--bs 4 --ga 4`, `peak_vram 17,046 MiB`, `A100 80GB PCIe`): Acc **`0.2105`** (`0.0330–0.3780`), F1 **`0.1217`** (`0.0437–0.1619`), invalid **`0.7153`** (`2,362 / 3,302`; implied valid-only Acc `~0.739` on `940` queries, selection-biased toward largest-history users). Paired `main_7b − s2only7b_p`: Acc `+0.4197 [+0.3076, +0.5387]`, F1 `+0.4060 [+0.3515, +0.4795]`. Paper Table 4 target: `~0.60` (**not reproduced**).
- **Code audit, step-cliff diagnosis & documented bugs/quirks:**
  - **`--fresh-rank` math verified clean:** Audited `scripts/run_perfit.py`, `scripts/apply_patch.py` (`stage2_v4`), `third_party/PerFit/lib/reft_module.py` (`forward()`), and `third_party/PerFit/run.sh`. Hyperparameters match upstream `run.sh` (`eff_bs=16`, `max_epoch=4`, `lr=1e-4`, `wd=1e-2`, `warmup=0.1`, `layers=14;15`, `positions=f7+l7`, `--share_weights`); upstream ships no Stage-2-only script.
  - **Sharp per-user step-count cliff without Stage-1 warmup:**
    - `lora_p` (1B, 3B, 7B): `2,657 / 2,657` identical invalid query IDs between 3B and 7B (`2,657 / 2,658` with 1B), while emitting distinct base-model prompt echoes/hallucinations per backbone. Across all three scales, **98 / 100 users are 0% valid**; only Users 23 (`hist=774`, `451/452` valid) and 35 (`hist=333`, `194/195` valid) emit valid tags, while user #3 (`hist=150`) is `0/88`.
    - `s2only7b_p` (`r=4`, 4 ep): **91 / 100 users are 0% valid** (`8` mixed, `1` all-valid); cutoff at `hist >= 96` (user #10 with `hist=90` is `0/53`). Across all 100 users, optimizer steps are `min=4, median=8, max=192` with mean `train_loss` `2.546 / 2.437 / 2.205` across small/mid/large thirds.
    - `s2only7b_cp` (`r=36`, 4 ep): **31 / 100 users are 0% valid** (`56` mixed, `13` all-valid); all top 12 users (`hist >= 84`) valid.
  - **Implementation bugs & logging quirks found:**
    1. **`src/lora_baselines.py` `grad_accum` epoch truncation (real confounder):** With `micro_batch=8, grad_accum=2` and `personal_epochs=2`, HF `Trainer` drops trailing incomplete accumulation cycles on small users (`logs/base7b_p.log` shows users 94–99 stopping at `epoch=1.45–1.78`, `~2–4` optimizer steps). Frame `lora_p`'s `80.5%` invalid rate as step starvation + `grad_accum` truncation under Appendix D.4/D.5 defaults, and note the same Stage-2 loop applies to `oppu` on small users (though merged LoRA-C Stage 1 prevents format collapse).
    2. **Stale rank metadata (`run_perfit.py`):** `config.json` / `run_metrics.json` still record default `collective_rank: 32, personal_rank: 32` alongside `fresh_rank: 36` or `4` (cosmetic; runtime uses `PERFIT_FRESH_RANK`).
    3. **Understated `stage2_seconds` on resumed runs:** Modal preempted `s2only7b_cp` (resumed at 95 and 98 users) and `s2only7b_p` (resumed at 37 and 40 users); `run_metrics.json` logged only the final resumed segment (`65.2 s` vs. `~102 min` app lifetime; `7,405 s` vs. `~226 min` app lifetime). All `3,302` unique query IDs verified intact.
    4. **Stage-2 checkpoint directory collisions:** Shared `stage2/outputs/` causes `intervenable_model already exists ... Skipping save` whenever two users share a step count (`checkpoint-8/12/20`); save-only quirk since generation uses the in-memory model.
    5. **Hardware & untested minor confounders:** Modal provisioned `A100-SXM4-80GB` (`s2only7b_cp`) and `A100 80GB PCIe` (`s2only7b_p`) vs. `A100-SXM4-40GB` (`main_7b` seed 42); both `s2only7b_*` runs are single-seed (`42`), used `bs=4, ga=4` rather than native `bs=16, ga=1`, and did not log live `trainable_parameters` counts.
- **Pre-result prediction review:**
  - `base3b_43` & `base3b_44`: Confirmed tightly — 3B OPPU landed at `0.5965 ± 0.0020` (predicted `0.595–0.605`), 3B LoRA-C at `0.4534 ± 0.0030` (predicted `0.45–0.46`).
  - `base7b_p`: Remained weak (`0.1660 / 0.0667`, `80.47%` invalid), revealing the exact `98/100`-user cutoff and `grad_accum` epoch-truncation confounder.
  - `s2only7b_cp` & `s2only7b_p`: **Disconfirmed** — instead of approaching Paper Table 4 (`0.62 / 0.60`), both collapsed (`0.4437` / `0.2105`) with high invalid rates (`23.1%` / `71.5%`). Auditing ruled out a LoReFT math bug and pointed to step starvation under `run.sh`'s Stage-2 budget (median `8` steps); why Paper Table 4 reached `0.62 / 0.60` remains open.

---

## 2027-01-02 — Audit addendum (7B LoRA-P mismatch & universal grad-accum truncation) + Colab pre-result predictions
- **Code fixes integrated (before Colab runs):**
  - Updated `scripts/run_perfit.py` and `tests/test_run_perfit.py`: `--fresh-rank` runs now record `collective_rank: null` and `personal_rank: <fresh_rank>` (removing stale `32/32` defaults), and resumed runs record `stage2_wall_seconds_since_first_start` via `stage2_first_start.txt` alongside `stage2_seconds_note`.
  - Added `scripts/check_trainer_steps.py` to count real HF `Trainer` optimizer steps in `transformers==4.45.1`.
- **Two audit corrections from independent review:**
  1. **7B LoRA-P failed to reproduce Paper Table 4:** Paper Table 4 reports `Llama-2-7B` LoRA-P at `0.528 / 0.383` on Movie Tagging, whereas ours scored `0.166 / 0.067` (`80.47%` invalid). By contrast, our LoRA-P closely matches the paper at 1B (`0.158` vs. `0.105`) and 3B (`0.164` vs. `0.163`). "PerFit beats LoRA-P" still holds, though the paper's gap at 7B is much smaller. Even at native `bs=16`, 2 epochs on a median user (~36 rows) is only ~6 optimizer steps—yet the paper's 7B LoRA-P works under that nominal setting, indicating the paper's recipe differs somewhere unspecified.
  2. **Invalid outputs are not a parsing artifact:** Prediction inspection confirms the dominant invalid output is echoing the prompt's candidate tag list (`[sci-fi, based on a book, ...]`). Taking only the first line lifts accuracy by at most a few points (`s2only7b_cp` `0.444 -> 0.459`, `lora_p_7b` `0.166 -> 0.252`), and the authors' evaluator uses exact match after `.strip()`.
  3. **Gradient-accumulation step truncation affects EVERY per-user run (not just LoRA-P):** Counting real optimizer steps in `transformers==4.45.1` (`scripts/check_trainer_steps.py`) shows small users lose up to half their updates under `grad_accum > 1`:
     - `21` rows, `4` epochs: native `bs16 x ga1` = `8` steps vs. `bs8 x ga2` = `4` (`2.67` ep) vs. `bs4 x ga4` = `4` (`2.67` ep).
     - `36` rows, `4` epochs: native `bs16 x ga1` = `12` steps vs. `bs8 x ga2` = `8` (`3.2` ep) vs. `bs4 x ga4` = `8` (`3.56` ep).
     - `90` rows, `4` epochs: native `bs16 x ga1` = `24` steps vs. `bs8 x ga2` = `24` vs. `bs4 x ga4` = `20` (`3.48` ep).
     - **Limitation policy:** Every per-user run so far (PerFit Stage 2 at `bs 4 x ga 4` or `bs 8 x ga 2`, OPPU, and LoRA-P) is affected. PerFit vs. OPPU remains a like-for-like comparison under the same recipe, but neither is native-batch faithful; do not claim which direction this biases the PerFit–OPPU gap. Also note the paper's layer choice and exact step recipe may differ from what `third_party/PerFit/run.sh` ships.
- **Colab Pro diagnostic plan (Jan 2–3; ~192 Colab units available; do NOT spend remaining `$3.47` Modal credit; hard stop night of Jan 3; freeze Jan 4):**
  1. `main_bf16` (1B, seed 42, `--precision bf16`, `--bs 8 --ga 2`, Colab L4/A100, ~40 min)
  2. `main_bs16` (1B, seed 42, `--precision fp16`, `--bs 16 --ga 1`, Colab L4/A100, ~60 min; requires >=24 GB VRAM since `bs=16` OOM'd on T4 on Dec 20)
  3. `s2only_cp_bs2` (1B, seed 42, `--fresh-rank 64 --bs 2 --ga 1`, Colab T4/L4, ~40–60 min)
  4. `s2only7b_cp_bs2` (7B, seed 42, `--layers "14;15" --s2-epochs 4 --bs 2 --ga 1 --fresh-rank 36`, Colab A100 only if available, ~2 hr)
- **Pre-result predictions (written BEFORE running):**
  - **`main_bf16` vs. Modal `main_seed42` (`fp16`, `0.5784 / 0.4692`):** Expect no meaningful divergence—within 1B seed noise (`±0.011` Acc / `±0.029` F1), with paired 95% CIs likely including 0 or showing at most a ~`1–2` pt drift, confirming the T4 `fp16` + `fp32`-param workaround did not distort our main 1B results.
  - **`main_bs16` (native `bs=16, ga=1`) vs. Modal `main_seed42` (`bs=8, ga=2`, `0.5784 / 0.4692`):** Expect a modest positive lift or parity (~`0` to `+2` pts Acc) since small users recover `33–50%` more Stage-2 optimizer steps without truncation while Stage 1 (`3,181` rows) is nearly unaffected. If the paired difference is small/inside seed noise, our `grad_accum` shortcut did not materially move the headline PerFit number; if larger, we report the exact offset.
  - **`s2only_cp_bs2` (1B, `fresh_rank=64`, 2 ep, `--bs 2 --ga 1`):** Giving a median user (~36 rows) ~`36` steps (vs. `~4–6` in `s2only_cp` and `~12` in `s2only_cp_e6`) should collapse the invalid-output rate from `25.2%` down to `<2%` and push accuracy above `s2only_cp` (`0.379`) and likely near/above `s2only_cp_e6` (`0.479`, maybe low-`0.50s`), though still below full 1B PerFit (`0.578`) if Stage-1 collective generalization is genuinely needed.
  - **`s2only7b_cp_bs2` (7B, `fresh_rank=36`, 4 ep, `--bs 2 --ga 1`, if A100 available):** Giving a median user ~`72` steps (vs. `8` in `s2only7b_cp`) should collapse the invalid rate from `23.05%` to `<2%`. If accuracy climbs toward Paper Table 4 (`~0.58–0.62`), that confirms step count is the primary mechanism and the paper's Stage-2-only recipe is under-specified; if accuracy stalls well below `0.60` despite `<2%` invalid outputs, then another unspecified factor (e.g., layer choice, LR, or training details not in `run.sh`) is responsible and remains unexplained.