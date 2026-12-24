# PerFit under constraints: a reproducibility study
Reproducing and stress-testing **PerFit: Exploring Personalization Shifts in Representation Space of LLMs** (ICLR 2026) on free-tier GPUs. DSG BYOP 2026-27, Reproducibility Track.

- Paper: https://openreview.net/pdf/d02beab7753d640da1f4b85602bba376edb8806e.pdf
- Authors' code: https://github.com/JiahongLiu21/PerFit (no license file; not copied here, cloned at a pinned commit `a3fbd8b`)

## Status
| Claim | Planned check | Status |
|---|---|---|
| PerFit beats LoRA-C / LoRA-P, close to OPPU (LaMP-2M, 1B) | C1, C2 | **C2 passed** (within ±5 pts of Table 13); **C1 in progress** (zero-shot next, LoRA-C optional) |
| Stage 1 only is clearly worse than full | C3 | next (v3 patch ready; running seeds 42–44) |
| Personalization shifts are low-rank, split into collective + personal | delta-vector SVD | planned (design spec next) |
| Seed variance in the paper's Table 10 | multi-seed rerun | **1B done** (seeds differ significantly on paired test; 7B multi-seed needed to settle Table 10) |
| Table 13: identical PerFit rows for 3B and 8B | measure 1B, 3B | **1B done**; 3B deferred/planned |

## Results (`meta-llama/Llama-3.2-1B`, LaMP-2M)
95% confidence intervals are computed via user-level bootstrap resampling (`src/eval_harness.py`) over all 100 test users (3,302 queries).

| Run | Eff. BS | Status | Accuracy (95% User-Bootstrap CI) | Macro-F1 (95% User-Bootstrap CI) |
| :--- | :---: | :--- | :--- | :--- |
| Paper Table 13 (`LLaMA3-1B`) | 16 | Reference | 0.563 | 0.448 |
| `seed42_effbs16` | 16 | Done | 0.581 (0.50–0.66) | 0.470 (0.43–0.50) |
| `seed43_effbs16` | 16 | Done | 0.560 (0.48–0.63) | 0.417 (0.38–0.44) |
| `seed44_effbs16` | 16 | Done | 0.572 (0.50–0.64) | 0.465 (0.42–0.49) |
| **3-seed mean ± SD (`effbs16`)** | 16 | Done | **0.571 ± 0.011** | **0.451 ± 0.029** |
| `seed42_bs8` (sensitivity) | 8 | Done | 0.585 | 0.482 |
| Stage-1-only (seeds 42–44) | 16 | Next | — | — |
| Zero-shot base 1B | — | Next | — | — |
| δ-vector SVD analysis | — | Planned | — | — |

**Key findings so far:**
- **C2 passes:** Every individual seed and the 3-seed mean (`0.571` Acc, `0.451` Macro-F1) fall within the ±5-point band of Paper Table 13 (`0.563` Acc, `0.448` Macro-F1).
- **User-sampling uncertainty vs. seed spread:** A single run has roughly ±8 points of user-sampling uncertainty on accuracy (95% CI width ~0.14–0.16), much wider than the cross-seed SD (`±0.011`). Both are reported above.
- **Seeds differ measurably:** On a paired user-bootstrap comparison, seed 43 trails seed 42 by `−2.1` accuracy points and `−5.3` Macro-F1 points, with only 73–83% exact output agreement across seeds (partly driven by `temperature=0.1` generation sampling). While consistent with our concern about Table 10's near-zero variance, a 7B multi-seed run would be needed to test Table 10 directly.
- **Batch-size sensitivity (`effbs16` vs. `bs8`, seed 42):** Moving from `BS=8` to effective `BS=16` (`BS=8 × grad_accum=2`) changed accuracy by `−0.4` pts and Macro-F1 by `−1.2` pts, with paired 95% CIs including zero (not statistically detectable here; logged in `docs/decisions.md` #5).

## Quick start
```bash
bash scripts/setup_perfit.sh      # clones upstream PerFit at pinned commit a3fbd8b and applies the T4/fp16/v3 patch
python tests/test_patch_resume.py # verifies crash-safe Stage-2 resumption (no GPU needed)
python tests/test_patch_modes.py  # verifies stage-1-only and zero-shot Stage-2 modes (no GPU needed)
python tests/test_eval_harness.py # verifies user-bootstrap evaluator against upstream definitions

# Evaluate a run or compare two runs with paired user-level bootstrap CIs:
python -m src.eval_harness --task movie_tagging \
  --preds results/movie_tagging_llama32_1b/seed42_effbs16/predictions.json \
  --preds2 results/movie_tagging_llama32_1b/seed43_effbs16/predictions.json
```
See `notebooks/perfit_llama32_1b_seeds_effbs16.ipynb` for the 3-seed `Llama-3.2-1B` Colab T4 workflow and `notebooks/perfit_pilot.ipynb` for the earlier TinyLlama-1.1B pilot.

## Repository layout
- `configs/` — run configuration templates
- `scripts/` — upstream setup (`setup_perfit.sh`) and idempotent T4/resume/ablation patcher (`apply_patch.py`)
- `src/` — run logging (`runlog.py`) and user-bootstrap evaluation harness (`eval_harness.py`)
- `tests/` — CPU-only unit tests for patch modes, crash resumption, and evaluator parity
- `results/` — committed `config.json`, `run_metrics.json`, and `predictions.json` per run
- `docs/` — daily log, design decisions, paper spec, upstream code walkthrough, and weekly teach-backs
- `notebooks/` — Colab T4 execution notebooks (outputs cleared)

## Credits and honesty notes
This is an independent reproduction. The method and the original code belong to the PerFit authors. Parts I reimplement (baselines, evaluation harness, delta-vector analysis) are marked as such.