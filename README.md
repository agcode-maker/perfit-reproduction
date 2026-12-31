# PerFit under constraints: a reproducibility study
Reproducing and stress-testing **PerFit: Exploring Personalization Shifts in Representation Space of LLMs** (ICLR 2026) on free-tier GPUs. DSG BYOP 2026-27, Reproducibility Track.

- Paper: https://openreview.net/pdf/d02beab7753d640da1f4b85602bba376edb8806e.pdf
- Authors' code: https://github.com/JiahongLiu21/PerFit (no license file; not copied here, cloned at a pinned commit `a3fbd8b`)
- Mid-evaluation report: [`docs/mid_eval_submission.md`](docs/mid_eval_submission.md)

## Status
| Claim | Planned check | Status |
|---|---|---|
| PerFit beats LoRA-C / LoRA-P, close to OPPU (LaMP-2M, 1B) | C1, C2 | **C2 passed** (within ±5 pts of Table 13); **C1 reproduced on 3-seed ordering** (decisively beats LoRA-C/LoRA-P on every seed; leads OPPU on 3-seed means `+1.7` Acc / `+1.6` F1, though 2/3 paired PerFit − OPPU CIs include 0 and OPPU has 3–7× tighter seed SD) |
| Stage 1 only is clearly worse than full | C3 | **C3 passed** (all 3 seeds; paired 95% CIs exclude 0) |
| Stage-2-only (rank C+P / rank P, Table 4) | stage-2-only + 6-epoch + cold-start | **Not reproduced at 1B (diagnosed):** 6 epochs cuts invalid outputs `25.2% → 1.82%` (`0.479 / 0.344`), yet full PerFit still leads by `+9.9` Acc / `+12.6` F1 (and `+5.9` Acc over `cold100`) |
| Single-layer sensitivity / late-layer collapse (Table 11) | layer sweep `0,3,6,9,12,15` | **Done on 1B:** inverted-U peaking at `L3`/`L6` (`0.590`, matching 3-layer `7;9;11` at 1/3 params) and collapsing completely at `L15` (`0.000`, `100%` invalid) |
| Personalization shifts are low-rank, split into collective + personal | delta-vector SVD | **Done on 1B**: uncentered ranks `1/1/4/16` (`k=1`) and `1/1/3/14` (`k=4`); mean shift carries `85.5%` of energy; centered ranks `36/53/83/149` vs. `63/89/131/219` random-prefix control; PC1 real/random `23.6×` (`results/delta/`) |
| Seed variance in the paper's Table 10 | multi-seed rerun | **1B done** (paired seed 42 vs. 43 differs by −2.1 Acc / −5.3 F1; 7B multi-seed needed to settle Table 10) |
| Table 13: identical PerFit rows for 3B and 8B | measure 1B, 3B | **1B & 3B seed 42 done:** 3B scores `0.6405 / 0.5370` (`+6.2` Acc / `+6.8` F1 over 1B, paired 95% CIs exclude 0) |

## Results (`meta-llama/Llama-3.2-1B` & `3B`, LaMP-2M)
95% confidence intervals are computed via user-level bootstrap resampling (`src/eval_harness.py`, `B=2000`) over all 100 test users (3,302 queries). All runs use `eff. BS=16` unless noted.

### Headline & 3-Seed C1 Baselines (`Llama-3.2-1B` + `Llama-3.2-3B`)
| Run | Model | Status | Accuracy (95% CI or SD) | Macro-F1 (95% CI or SD) | Invalid Rate |
| :--- | :---: | :--- | :--- | :--- | :---: |
| Paper Table 13 (PerFit) | 1B | Reference | 0.563 | 0.448 | — |
| Paper Table 13 (OPPU / LoRA-C / LoRA-P) | 1B | Reference | 0.529 / 0.402 / 0.105 | 0.405 / 0.349 / 0.041 | — |
| Majority class (`based on a book`) | — | Baseline | 0.246 | — | 0.000 |
| `zero_shot_seed42` | 1B | Done | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1.0000 |
| **LoRA-P (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.158 ± 0.000** | **0.051 ± 0.000** | **0.8050** |
| **LoRA-C (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.399 ± 0.003** | **0.350 ± 0.003** | **0.0006** |
| **Stage-1-only (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.425 ± 0.028** | **0.359 ± 0.018** | **0.0030** |
| **OPPU (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.554 ± 0.004** | **0.434 ± 0.004** | **0.0006** |
| `main_seed42` (PerFit Modal T4 regression) | 1B | Done | 0.578 (0.496–0.654) | 0.469 (0.429–0.495) | 0.0030 |
| **Full PerFit (`effbs16`, 3-seed mean ± SD, Colab T4)** | 1B | Done | **0.571 ± 0.011** | **0.451 ± 0.029** | **0.0026** |
| `seed42_bs8` (sensitivity, BS=8) | 1B | Done | 0.585 | 0.482 | 0.0027 |
| **`main_3b` (seed 42, T4 S1 + T4/A100 S2)** | **3B** | **Done** | **0.641 (0.575–0.699)** | **0.537 (0.502–0.560)** | **0.0030** |

*Per-seed Modal baseline scores (Acc / F1): OPPU `0.550/0.430` (42), `0.556/0.436` (43), `0.557/0.437` (44); LoRA-C `0.397/0.350` (42), `0.399/0.348` (43), `0.403/0.353` (44); LoRA-P `0.158/0.051` (42), `0.158/0.052` (43), `0.158/0.052` (44).*

### Wave 2 Ablations (`Llama-3.2-1B`, seed 42, Modal T4)
| Group | Run | Setting | Accuracy (95% CI) | Macro-F1 (95% CI) | Invalid Rate |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Layer sweep | `layer0` | Layer `0` | 0.546 (0.467–0.618) | 0.402 (0.366–0.425) | 0.0051 |
| Layer sweep | **`layer3`** | Layer `3` | **0.590 (0.515–0.656)** | **0.473 (0.433–0.497)** | **0.0024** |
| Layer sweep | **`layer6`** | Layer `6` | **0.590 (0.511–0.661)** | **0.476 (0.435–0.501)** | **0.0024** |
| Layer sweep | `layer9` | Layer `9` | 0.558 (0.475–0.632) | 0.416 (0.376–0.441) | 0.0030 |
| Layer sweep | `layer12` | Layer `12` | 0.483 (0.389–0.568) | 0.324 (0.288–0.347) | 0.0045 |
| Layer sweep | `layer15` | Layer `15` | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1.0000 |
| Stage-2-only | `s2only_p` | r32, 2 ep, 0 S1 users | 0.313 (0.165–0.450) | 0.200 (0.142–0.229) | 0.4694 |
| Stage-2-only | `s2only_cp` | r64, 2 ep, 0 S1 users | 0.379 (0.248–0.500) | 0.244 (0.196–0.269) | 0.2520 |
| Stage-2-only | `s2only_cp_e6` | r64, 6 ep, 0 S1 users | 0.479 (0.372–0.580) | 0.344 (0.298–0.367) | 0.0182 |
| Cold-start | `cold10` | 10 S1 users (44 rows) | 0.472 (0.366–0.570) | 0.326 (0.281–0.352) | 0.0424 |
| Cold-start | `cold100` | 100 S1 users (336 rows) | 0.519 (0.428–0.603) | 0.407 (0.362–0.433) | 0.0112 |
| Reference | `main_seed42` | `7;9;11`, 829 S1 users | 0.578 (0.496–0.654) | 0.469 (0.429–0.495) | 0.0030 |

### δ-vector SVD summary (`meta-llama/Llama-3.2-1B`, LaMP-2M, 829 stage-1 users, layer 8)
| Run | Mean-Energy Share | Uncentered Ranks (80/85/90/95%) | Centered Ranks (80/85/90/95%) | PC1 Real / Random | Artifacts |
|---|:---:|:---:|:---:|:---:|---|
| Paper Table 5 (`Llama-2-7B`, L16) | — | `1 / 1 / 3 / 12` | — | — | Reference |
| `movie_llama32_1b_k1` | `0.855` | `1 / 1 / 4 / 16` | `36 / 53 / 83 / 149` | `23.6×` | [`results/delta/movie_llama32_1b_k1/`](results/delta/movie_llama32_1b_k1/) |
| `movie_llama32_1b_k4` | `0.875` | `1 / 1 / 3 / 14` | `40 / 59 / 92 / 164` | `35.4×` | [`results/delta/movie_llama32_1b_k4/`](results/delta/movie_llama32_1b_k4/) |
| Random-prefix control (`k=1`) | `0.833` | `1 / 2 / 7 / 35` | `63 / 89 / 131 / 219` | — | in `k1/summary.json` |

**Key findings:**
- **C1 (3-seed verdict at 1B):** PerFit (`0.571 ± 0.011 / 0.451 ± 0.029`) decisively beats LoRA-C (`0.399 ± 0.003 / 0.350 ± 0.003`) and LoRA-P (`0.158 ± 0.000 / 0.051 ± 0.000`, `80.5%` invalid) on every seed, and leads OPPU (`0.554 ± 0.004 / 0.434 ± 0.004`) on 3-seed means (`+1.7` pts Acc / `+1.6` pts F1). However, PerFit does not beat OPPU reliably per seed: paired CIs exclude zero only on seed 42 (`+2.9 [+0.6, +5.5]` Acc, `+3.9 [+0.8, +6.8]` F1) and include zero on seeds 43 (`+0.4 / −1.9`) and 44 (`+1.5 / +2.8`). OPPU also shows 3–7× lower seed SD and 4× fewer invalid outputs (`0.0006` vs. `0.0026`). Exact prediction agreement across `lora_p` seeds is `49.3–50.1%`, confirming seed variation behind the identical aggregate scores.
- **C2 & C3 pass:** Every PerFit 1B seed and the 3-seed mean fall within ±5 pts of Paper Table 13 (`0.563 / 0.448`), and Full PerFit beats Stage-1-only on all 3 seeds (paired mean `+14.6` pts Acc / `+9.2` pts F1, all 95% CIs excluding 0).
- **Stage 1 does two distinct jobs (`s2only_cp_e6` + `cold100`):** At 2 epochs without Stage 1, rank-64 (`0.379`, `25.2%` invalid) and rank-32 (`0.313`, `46.9%` invalid) suffer severe profile-size-dependent format collapse (Spearman `−0.82` / `−0.79`). Tripling Stage-2 epochs (`s2only_cp_e6`) cuts invalid outputs `~14×` to `1.82%` and lifts accuracy to `0.479`, yet full PerFit still beats it by `+9.9` pts Acc (`[+6.6, +14.0]`) and `+12.6` pts F1 (`[+9.6, +16.0]`). Similarly, `cold100` cuts invalid outputs to `1.12%` yet still trails full 829-user Stage 1 by `−5.9` pts Acc (`[+4.2, +7.9]`) and `−6.2` pts F1 (`[+4.3, +8.5]`). Stage 1 therefore provides both format warmup and ~6–10 pts of collective task generalization.
- **Single-layer sweep & final-block collapse:** Single-layer PerFit at `layer3` (`0.590 / 0.473`) or `layer6` (`0.590 / 0.476`) statistically matches 3-layer `7;9;11` (`+1.1` pts Acc, 95% CIs include 0) using 1/3 the trainable parameters. Accuracy falls past mid-layers (`L9`: `0.558`, `L12`: `0.483`) and collapses at the final block (`L15`: `0.000`, `100%` invalid, echoing the tag list like `zero_shot_seed42`), tracking the δ-vector mean-energy curve (`0.95` at L2 → `0.63` at L15).
- **3B scaling (`main_3b` vs. 1B):** Scaling to `meta-llama/Llama-3.2-3B` (seed 42, `--bs 4 --ga 4`) lifts accuracy to `0.6405` and Macro-F1 to `0.5370` (`+6.2` pts Acc `[+4.2, +8.6]`, `+6.8` pts F1 `[+5.2, +8.7]` over 1B `main_seed42`).
- **δ-vector structure:** Uncentered ranks on 1B match Paper Table 5 (`1/1/4/16` at `k=1`, `1/1/3/14` at `k=4`), driven by the shared mean shift carrying `85.5–87.5%` of total energy. Removing the mean reveals user-specific variation spanning tens of dimensions (`36/53/83/149` at `k=1`), with 32–43% lower centered ranks and `23.6×–35.4×` stronger PC1 projection than equal-length random prefixes (`63/89/131/219` centered). Split-half and wrong-user-history controls are planned next to isolate sampling noise.
- **Modal vs. Colab parity & uncertainty:** Modal `main_seed42` matches Colab `seed42_effbs16` (`−0.2` pts Acc / `−0.1` pts F1; CIs include 0). User-sampling 95% CI width (~0.14–0.16 on Acc) dwarfs cross-seed SD (`±0.011`).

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