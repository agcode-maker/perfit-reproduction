# PerFit under constraints: a reproducibility study
Reproducing and stress-testing **PerFit: Exploring Personalization Shifts in Representation Space of LLMs** (ICLR 2026) on free-tier GPUs. DSG BYOP 2026-27, Reproducibility Track.

- Paper: https://openreview.net/pdf/d02beab7753d640da1f4b85602bba376edb8806e.pdf
- Authors' code: https://github.com/JiahongLiu21/PerFit (no license file; not copied here, cloned at a pinned commit `a3fbd8b`)
- Mid-evaluation report: [`docs/mid_eval_submission.md`](docs/mid_eval_submission.md)

## Status
| Claim | Planned check | Status |
|---|---|---|
| PerFit beats LoRA-C / LoRA-P, close to OPPU (LaMP-2M, 1B) | C1, C2 | **C2 passed** (within ±5 pts of Table 13); **C1: reproduced at 1B, single baseline seed** (seed 42 beats OPPU, LoRA-C, and LoRA-P; seeds 43–44 running to settle the OPPU gap) |
| Stage 1 only is clearly worse than full | C3 | **C3 passed** (all 3 seeds; paired 95% CIs exclude 0) |
| Stage-2-only (rank C+P / rank P, Table 4) | stage-2-only ablation | **not reproduced at 1B, diagnosis in progress** (seed 42: rank 64 `0.379 / 0.244`, `25.2%` invalid; rank 32 `0.313 / 0.200`, `46.9%` invalid; 6-epoch test `s2only_cp_e6` running) |
| Personalization shifts are low-rank, split into collective + personal | delta-vector SVD | **done on 1B**: uncentered ranks `1/1/4/16` at `k=1` and `1/1/3/14` at `k=4` (paper, 7B: `1/1/3/12`); mean shift carries `85.5%` of energy; centered ranks `36/53/83/149` vs. `63/89/131/219` random-prefix control; random-prefix control `23.6×` smaller on PC1 (`results/delta/`) |
| Seed variance in the paper's Table 10 | multi-seed rerun | **1B done** (paired seed 42 vs. 43 differs by −2.1 Acc / −5.3 F1; 7B multi-seed needed to settle Table 10) |
| Table 13: identical PerFit rows for 3B and 8B | measure 1B, 3B | **1B done**; 3B running on Modal (Wave 3) |

## Results (`meta-llama/Llama-3.2-1B`, LaMP-2M)
95% confidence intervals are computed via user-level bootstrap resampling (`src/eval_harness.py`, `B=2000`) over all 100 test users (3,302 queries).

| Run | Eff. BS | Status | Accuracy (95% User-Bootstrap CI) | Macro-F1 (95% User-Bootstrap CI) | Invalid Rate |
| :--- | :---: | :--- | :--- | :--- | :---: |
| Paper Table 13 (`LLaMA3-1B`, PerFit) | 16 | Reference | 0.563 | 0.448 | — |
| Paper Table 13 (`LLaMA3-1B`, OPPU / LoRA-C / LoRA-P) | 16 | Reference | 0.529 / 0.402 / 0.105 | 0.405 / 0.349 / 0.041 | — |
| Majority class (full test set) | — | Baseline | 0.246 (`based on a book`) | — | 0.000 |
| `zero_shot_seed42` (base 1B) | — | Done | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1.000 |
| `lora_p_seed42` (Modal T4) | 16 | Done | 0.158 (0.000–0.325) | 0.051 (0.000–0.062) | 0.8050 |
| `s2only_p` (rank 32, seed 42, Modal T4) | 16 | Done | 0.313 (0.165–0.450) | 0.200 (0.142–0.229) | 0.4694 |
| `s2only_cp` (rank 64, seed 42, Modal T4) | 16 | Done | 0.379 (0.248–0.500) | 0.244 (0.196–0.269) | 0.2520 |
| `lora_c_seed42` (Modal T4) | 16 | Done | 0.397 (0.342–0.460) | 0.350 (0.311–0.389) | 0.0006 |
| `seed42_stage1only` | 16 | Done | 0.393 (0.346–0.448) | 0.359 (0.319–0.398) | 0.0030 |
| `seed43_stage1only` | 16 | Done | 0.445 (0.415–0.470) | 0.341 (0.316–0.361) | 0.0027 |
| `seed44_stage1only` | 16 | Done | 0.437 (0.415–0.460) | 0.376 (0.345–0.404) | 0.0033 |
| **Stage-1-only 3-seed mean ± SD** | 16 | Done | **0.425 ± 0.028** | **0.359 ± 0.018** | **0.0030** |
| `oppu_seed42` (Modal T4) | 16 | Done | 0.550 (0.465–0.630) | 0.430 (0.391–0.452) | 0.0006 |
| `main_seed42` (PerFit Modal T4 regression) | 16 | Done | 0.578 (0.496–0.654) | 0.469 (0.429–0.495) | 0.0030 |
| `seed42_effbs16` (Colab T4) | 16 | Done | 0.581 (0.499–0.655) | 0.470 (0.428–0.497) | 0.0027 |
| `seed43_effbs16` (Colab T4) | 16 | Done | 0.560 (0.477–0.634) | 0.417 (0.376–0.444) | 0.0027 |
| `seed44_effbs16` (Colab T4) | 16 | Done | 0.572 (0.495–0.639) | 0.465 (0.423–0.494) | 0.0024 |
| **Full PerFit 3-seed mean ± SD (`effbs16`)** | 16 | Done | **0.571 ± 0.011** | **0.451 ± 0.029** | **0.0026** |
| `seed42_bs8` (sensitivity) | 8 | Done | 0.585 | 0.482 | 0.0027 |

### δ-vector SVD summary (`meta-llama/Llama-3.2-1B`, LaMP-2M, 829 stage-1 users, layer 8)
| Run | Mean-Energy Share | Uncentered Ranks (80/85/90/95%) | Centered Ranks (80/85/90/95%) | PC1 Real / Random | Artifacts |
|---|:---:|:---:|:---:|:---:|---|
| Paper Table 5 (`Llama-2-7B`, L16) | — | `1 / 1 / 3 / 12` | — | — | Reference |
| `movie_llama32_1b_k1` | `0.855` | `1 / 1 / 4 / 16` | `36 / 53 / 83 / 149` | `23.6×` | [`results/delta/movie_llama32_1b_k1/`](results/delta/movie_llama32_1b_k1/) |
| `movie_llama32_1b_k4` | `0.875` | `1 / 1 / 3 / 14` | `40 / 59 / 92 / 164` | `35.4×` | [`results/delta/movie_llama32_1b_k4/`](results/delta/movie_llama32_1b_k4/) |
| Random-prefix control (`k=1`) | `0.833` | `1 / 2 / 7 / 35` | `63 / 89 / 131 / 219` | — | in `k1/summary.json` |

**Key findings so far:**
- **C1 (reproduced at 1B, single baseline seed):** On seed 42 (Modal T4 FP16), all methods land within ~5 pts of Paper Table 13 and PerFit (`0.578 / 0.469`) beats OPPU (`0.550 / 0.430`; paired `+2.9` pts Acc `[+0.6, +5.5]`, `+3.9` pts F1 `[+0.8, +6.8]`), LoRA-C (`0.397 / 0.350`; `+18.2` pts Acc, `+11.9` pts F1), and LoRA-P (`0.158 / 0.051`; `+42.1` pts Acc, `+41.8` pts F1; `80.5%` invalid outputs). The OPPU gap is treated as suggestive pending baseline seeds 43–44 because PerFit's own seed spread is ~2 pts. The Modal regression run (`main_seed42`) matches Colab `seed42_effbs16` within `−0.2` pts Acc / `−0.1` pts F1 (paired CIs include zero).
- **C2 passes:** Every individual seed and the 3-seed mean (`0.571` Acc, `0.451` Macro-F1) fall within the ±5-point band of Paper Table 13 (`0.563` Acc, `0.448` Macro-F1).
- **C3 passes:** Paired user-level bootstrap comparisons (Full minus Stage-1-only, computed from unrounded values) exclude zero on all three seeds — observed gains of `+18.7 / +11.5 / +13.5` pts Acc (3-seed mean `+14.6` pts; 95% CIs: `[+6.4, +30.4]`, `[+4.4, +17.8]`, `[+5.3, +20.7]`) and `+11.0 / +7.6 / +8.9` pts Macro-F1 (mean `+9.2` pts; 95% CIs: `[+5.4, +14.7]`, `[+3.5, +10.3]`, `[+4.5, +12.1]`), consistent in direction and scale with the paper's 7B gap (`+16.4` pts Acc).
- **Stage-2-only (not reproduced at 1B, diagnosis in progress):** Without Stage 1, rank-64 (`s2only_cp`) drops to `0.379 / 0.244` (`25.2%` invalid) and rank-32 (`s2only_p`) to `0.313 / 0.200` (`46.9%` invalid)—preserving the `64 > 32` ordering from Paper Table 4 (`0.620 / 0.599` at 7B) but failing largely on output formatting. Invalid-output rate drops sharply with user profile size (Spearman `−0.82` for rank 64, `−0.79` for rank 32; `73%` invalid in the smallest third vs. `10%` in the largest third for rank 64), motivating the 6-epoch test (`s2only_cp_e6`).
- **Stage 1 vs. Stage 2 decomposition:** Plain base `Llama-3.2-1B` produces `1.000` invalid outputs (`0.000` Acc/F1) because it echoes the prompt tag list instead of following the output format. Stage 1 alone restores format adherence (`0.0030` invalid rate) and sits `+17.9` pts above the full-test majority baseline (`0.246`) on 3-seed mean accuracy (`0.425`), while Stage 2 personalization adds the remaining `+14.6` pts Acc / `+9.2` pts Macro-F1.
- **δ-vector structure:** Uncentered ranks on 1B closely match Paper Table 5 (`1/1/4/16` at `k=1`, `1/1/3/14` at `k=4`), driven by the shared mean shift carrying `85.5–87.5%` of total energy. Removing the mean shows user-specific variation spreads across tens of dimensions (`36/53/83/149` at `k=1`) rather than 1–4. Compared to equal-length random prefixes (`63/89/131/219` centered), real history yields 32–43% lower centered ranks and projects `23.6×` (`k=1`) to `35.4×` (`k=4`) stronger along PC1—though random prefixes also put `83.3%` of their energy into their mean (`1/2/7/35` uncentered) and are not a pure sampling-noise baseline, so split-half and wrong-user controls are planned next.
- **User-sampling uncertainty vs. seed spread:** A single full PerFit run carries roughly ±7–8 points of user-sampling uncertainty on accuracy (95% CI width ~0.14–0.16), much wider than the cross-seed SD (`±0.011`). On a paired bootstrap test, seed 43 trails seed 42 by `−2.1` pts Acc (`[−3.8, −0.5]`) and `−5.3` pts Macro-F1 (`[−7.3, −3.4]`), with 73–83% exact output agreement across seeds.
- **Batch-size sensitivity (`effbs16` vs. `bs8`, seed 42):** Moving from `BS=8` to effective `BS=16` (`BS=8 × grad_accum=2`) changed accuracy by `−0.4` pts (`[−1.4, +0.6]`) and Macro-F1 by `−1.2` pts (`[−2.6, +0.3]`), with paired 95% CIs including zero (logged in `docs/decisions.md` #5).

## Quick start
```bash
bash scripts/setup_perfit.sh        # clones upstream PerFit at pinned commit a3fbd8b and applies the T4/fp16/v3 patch
python tests/test_patch_resume.py   # verifies crash-safe Stage-2 resumption (no GPU needed)
python tests/test_patch_modes.py    # verifies stage-1-only and zero-shot Stage-2 modes (no GPU needed)
python tests/test_eval_harness.py   # verifies user-bootstrap evaluator against upstream definitions
python tests/test_delta_analysis.py # verifies SVD rank, mean-energy share, and random-prefix control math
python tests/test_delta_extract.py  # verifies BM25 retrieval, anti-leakage, and upstream prompt parity

# Evaluate a run or compare two runs with paired user-level bootstrap CIs:
python -m src.eval_harness --task movie_tagging \
  --preds results/movie_tagging_llama32_1b/seed42_effbs16/predictions.json \
  --preds2 results/movie_tagging_llama32_1b/seed43_effbs16/predictions.json

# Run delta-vector extraction + SVD + random-prefix control (GPU):
python -m src.delta_extract --task movie_tagging --model meta-llama/Llama-3.2-1B \
  --out results/delta/movie_llama32_1b_k1 --main-layer 8 --random-control
```
See `notebooks/perfit_llama32_1b_seeds_effbs16.ipynb` (3-seed headline runs), `notebooks/perfit_llama32_1b_ablations.ipynb` (Stage-1-only & zero-shot), `notebooks/perfit_delta_svd.ipynb` (δ-vector extraction), and `notebooks/perfit_pilot.ipynb` (earlier TinyLlama pilot).

## Repository layout
- `configs/` — run configuration templates
- `scripts/` — upstream setup (`setup_perfit.sh`) and idempotent T4/resume/ablation patcher (`apply_patch.py`)
- `src/` — run logging (`runlog.py`), user-bootstrap evaluation harness (`eval_harness.py`), δ-vector SVD core (`delta_analysis.py`), and extraction runner (`delta_extract.py`)
- `tests/` — 5 CPU-only unit-test suites covering patch modes, crash resumption, evaluator parity, SVD math, and prompt/BM25 extraction
- `results/` — committed `config.json`, `run_metrics.json`, `predictions.json`, and compact δ-vector `summary.json` / `delta_analysis.png` outputs (`deltas.npz` gitignored)
- `docs/` — mid-eval report (`mid_eval_report.md`), daily log, design decisions, paper spec, upstream code walkthrough, and weekly teach-backs
- `notebooks/` — Colab T4 execution notebooks (outputs cleared)

## Credits and honesty notes
This is an independent reproduction. The method and the original code belong to the PerFit authors. Parts I reimplement (baselines, evaluation harness, delta-vector analysis) are marked as such.