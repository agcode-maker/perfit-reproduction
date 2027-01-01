# PerFit under constraints: a reproducibility study
Reproducing and stress-testing **PerFit: Exploring Personalization Shifts in Representation Space of LLMs** (ICLR 2026) on free-tier GPUs. DSG BYOP 2026-27, Reproducibility Track.

- Paper: https://openreview.net/pdf/d02beab7753d640da1f4b85602bba376edb8806e.pdf
- Authors' code: https://github.com/JiahongLiu21/PerFit (no license file; not copied here, cloned at a pinned commit `a3fbd8b`)
- Mid-evaluation report: [`docs/mid_eval_submission.md`](docs/mid_eval_submission.md)

## Status
| Claim | Planned check | Status |
|---|---|---|
| PerFit beats LoRA-C / LoRA-P, close to OPPU (LaMP-2M, 1B) | C1, C2 | **C2 passed** (within ±5 pts of Table 13); **C1 reproduced on 3-seed ordering** (decisively beats LoRA-C/LoRA-P on every seed; leads OPPU on 3-seed means `+1.7` Acc / `+1.6` F1 unrounded, though 2/3 paired PerFit − OPPU CIs include 0 and OPPU has ~3–8× tighter seed SD) |
| Stage 1 only is clearly worse than full | C3 | **C3 passed** (all 3 seeds; paired 95% CIs exclude 0) |
| Stage-2-only (rank C+P / rank P, Table 4) | 1B (2 ep / 6 ep / cold-start) + 7B (`r36` / `r4`, 4 ep) | **Not reproduced at 1B or 7B:** At 7B (seed 42, upstream `run.sh` Stage-2 recipe), `s2only7b_cp` hits `0.444 / 0.324` (`23.1%` invalid; `31/100` users `0%` valid) and `s2only7b_p` hits `0.211 / 0.122` (`71.5%` invalid; `91/100` users `0%` valid) vs. Table 4 `~0.62 / ~0.60`. At 1B, 6 epochs cuts invalid outputs `25.2% → 1.82%` (`0.479 / 0.344`), yet full PerFit still leads by `+9.9` Acc / `+12.6` F1 (and `+5.9` Acc over `cold100`) |
| Single-layer sensitivity / late-layer collapse (Table 11) | layer sweep `0,3,6,9,12,15` | **Done on 1B:** inverted-U peaking at `L3`/`L6` (`0.590`, no detectable difference vs. 3-layer `7;9;11` at 1/3 params, single seed) and collapsing completely at `L15` (`0.000`, `100%` invalid) |
| Personalization shifts are low-rank, split into collective + personal | delta-vector SVD + controls | **Done on 1B & 7B:** 7B L16 uncentered ranks reproduced (`1/1/3/14`, with the 95% rank 2 above Table 5's `12`); split-half identification shows history-dependent centered user shift (`true/true` `0.167` ≈ `48×` at 1B, `0.195` ≈ `56×` at 7B vs. `0.000` `true/wrong` and `0.007` `rand/rand`, chance `1/287 = 0.0035`; single seed/task) |
| Seed variance in the paper's Table 10 & 7B Table 2 anchor | multi-seed rerun + 7B 3-seed C1 | **1B, 3B & 7B 3-seed done; 7B Table 2 reproduced & C1 supported across 3 seeds:** 1B SD `±0.011/±0.029`, 3B SD `±0.003/±0.004`, 7B SD `±0.002/±0.004`; `main_7b` (`14;15`, `32/4`, 4 S2 ep) averages `0.6324 ± 0.0022` Acc / `0.5298 ± 0.0036` F1 vs. Table 2 `0.630 / 0.518` (`0.0013` invalid) and beats 7B OPPU (`+1.9` to `+2.2` Acc / `+2.5` to `+3.5` F1) and LoRA-C (`+15.9` to `+18.0` Acc) on 3/3 seeds, plus LoRA-P (`+46.4` Acc, seed 42; all paired 95% CIs exclude 0) |
| Table 13: identical PerFit rows for 3B and 8B | measure 1B, 3B + 3B 3-seed C1 | **1B & 3B 3-seed done (+ 3B 3-seed C1 baselines):** 3B PerFit 3-seed mean `0.644 ± 0.003 / 0.536 ± 0.004` (`+7.3` Acc / `+8.5` F1 over 1B 3-seed mean); C1 is supported across 3/3 seeds at 3B (`+4.3` to `+5.1` Acc / `+4.3` to `+4.8` F1 over OPPU `0.597 ± 0.002`, all paired 95% CIs exclude 0) |

## Results (`Llama-3.2-1B`, `Llama-3.2-3B` & `Llama-2-7B`, LaMP-2M)
95% confidence intervals are computed via user-level bootstrap resampling (`src/eval_harness.py`, `B=2000`) over all 100 test users (3,302 queries). All runs use `eff. BS=16` unless noted.

### Headline & 3-Seed C1 Baselines (`Llama-3.2-1B`, `Llama-3.2-3B` & `Llama-2-7B`)
| Run | Model | Status | Accuracy (95% CI or SD) | Macro-F1 (95% CI or SD) | Invalid Rate |
| :--- | :---: | :--- | :--- | :--- | :---: |
| Paper Table 13 (PerFit) | 1B | Reference | 0.563 | 0.448 | — |
| Paper Table 13 (OPPU / LoRA-C / LoRA-P) | 1B | Reference | 0.529 / 0.402 / 0.105 | 0.405 / 0.349 / 0.041 | — |
| Majority class (`based on a book`) | — | Baseline | 0.246 | — | 0.000 |
| `zero_shot_seed42` | 1B | Done | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1.0000 |
| **LoRA-P (3-seed mean ± SD, seeds 42–44)**\* | 1B | Done | **0.158 ± 0.000** | **0.051 ± 0.000** | **0.8050** |
| **LoRA-C (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.399 ± 0.003** | **0.350 ± 0.003** | **0.0006** |
| **Stage-1-only (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.425 ± 0.028** | **0.359 ± 0.018** | **0.0030** |
| **OPPU (3-seed mean ± SD, seeds 42–44)** | 1B | Done | **0.554 ± 0.004** | **0.434 ± 0.004** | **0.0006** |
| `main_seed42` (PerFit Modal T4 regression) | 1B | Done | 0.578 (0.496–0.654) | 0.469 (0.429–0.495) | 0.0030 |
| **Full PerFit (`effbs16`, 3-seed mean ± SD, Colab T4)** | 1B | Done | **0.571 ± 0.011** | **0.451 ± 0.029** | **0.0026** |
| `seed42_bs8` (sensitivity, BS=8) | 1B | Done | 0.585 | 0.482 | 0.0027 |
| `lora_p_3b_seed42` (A100)\* | 3B | Done | 0.164 (0.000–0.342) | 0.062 (0.000–0.085) | 0.8047 |
| **LoRA-C (3B, 3-seed mean ± SD, seeds 42–44, A100)** | 3B | Done | **0.453 ± 0.003** | **0.408 ± 0.001** | **0.0006** |
| **OPPU (3B, 3-seed mean ± SD, seeds 42–44, A100)** | 3B | Done | **0.597 ± 0.002** | **0.490 ± 0.002** | **0.0006** |
| **Full PerFit (`main_3b`, 3-seed mean ± SD, seeds 42–44)** | **3B** | **Done** | **0.644 ± 0.003** | **0.536 ± 0.004** | **0.0028** |
| Paper Table 2 (PerFit, upstream preset) | 7B | Reference | 0.630 | 0.518 | — |
| `lora_p_7b_seed42` (A100)\* | 7B | Done | 0.166 (0.000–0.346) | 0.067 (0.000–0.096) | 0.8047 |
| **LoRA-C (7B, 3-seed mean ± SD, seeds 42–44, A100)** | 7B | Done | **0.462 ± 0.008** | **0.416 ± 0.007** | **0.0011** |
| **OPPU (7B, 3-seed mean ± SD, seeds 42–44, A100)** | 7B | Done | **0.612 ± 0.001** | **0.501 ± 0.002** | **0.0009** |
| **Full PerFit (`main_7b`, 3-seed mean ± SD, `14;15`, `32/4`, 4 S2 ep, A100)** | **7B** | **Done** | **0.632 ± 0.002** | **0.530 ± 0.004** | **0.0013** |

*Per-seed Modal 1B baseline scores (Acc / F1): OPPU `0.550/0.430` (42), `0.556/0.436` (43), `0.557/0.437` (44); LoRA-C `0.397/0.350` (42), `0.399/0.348` (43), `0.403/0.353` (44); LoRA-P `0.158/0.051` (42), `0.158/0.052` (43), `0.158/0.052` (44). 3B per-seed (Acc / F1): PerFit `0.641/0.537` (42, T4 → A100 deviation), `0.645/0.531` (43, A100), `0.646/0.538` (44, A100); OPPU `0.598/0.492` (42), `0.594/0.488` (43), `0.598/0.491` (44); LoRA-C `0.457/0.410` (42), `0.453/0.408` (43), `0.451/0.408` (44). 7B per-seed (Acc / F1): PerFit `0.630/0.528` (42), `0.635/0.528` (43), `0.633/0.534` (44); OPPU `0.611/0.503` (42), `0.613/0.503` (43), `0.612/0.499` (44); LoRA-C `0.472/0.421` (42), `0.455/0.408` (43), `0.461/0.419` (44).*

*\*`lora_p` caveat: across 1B, 3B, and 7B, `lora_p` fails on the exact same `98/100` short-history users (`2,657` identical invalid query IDs between 3B and 7B; `2,657/2,658` with 1B). Under `src/lora_baselines.py` (`micro_batch=8, grad_accum=2`, `personal_epochs=2`), HF `Trainer` drops trailing incomplete accumulation cycles on small users (`1.45–1.78` effective epochs, `~2–4` optimizer steps), so `lora_p`'s `80.5%` invalid rate reflects severe step starvation + `grad_accum` truncation rather than a tuned personalized-LoRA baseline. (`oppu` shares the same Stage-2 loop on small users, though its merged LoRA-C Stage 1 prevents format collapse.)*

### Wave 1 & 2 Ablations (`Llama-3.2-1B`, seed 42, Modal T4)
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

### Wave 9 Stage-2-Only Ablation (`Llama-2-7b-hf`, seed 42, Modal A100 — Paper Table 4)
| Run | Setting | Accuracy (95% CI) | Macro-F1 (95% CI) | Invalid Rate | Users `0%` Valid | Paper Table 4 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `s2only7b_cp` | `14;15`, `fresh_rank=36`, 4 S2 ep | `0.444 (0.324–0.550)` | `0.324 (0.268–0.350)` | `0.2305` | `31 / 100` | `~0.62` |
| `s2only7b_p` | `14;15`, `fresh_rank=4`, 4 S2 ep | `0.211 (0.033–0.378)` | `0.122 (0.044–0.162)` | `0.7153` | `91 / 100` | `~0.60` |
| Reference (`main_7b`, s42) | `14;15`, `32/4`, 3 S1 + 4 S2 ep | `0.630 (0.559–0.693)` | `0.528 (0.489–0.554)` | `0.0018` | `0 / 100` | `0.630` |

*Hardware/quirk notes: `s2only7b_cp` ran on `A100-SXM4-80GB` and `s2only7b_p` on `A100 80GB PCIe` (vs. `A100-SXM4-40GB` on `main_7b` seed 42); both resumed cleanly after Modal container preemptions (`3,302` unique IDs verified, though `run_metrics.json` `stage2_seconds` records only the final resumed segment and `config.json` leaves default `collective_rank/personal_rank: 32` alongside `fresh_rank`).*

### δ-vector SVD & Control Summary (`Llama-3.2-1B` L8 & `Llama-2-7B` L16, LaMP-2M, 829 S1 users)
| Run | Mean-Energy Share | Uncentered Ranks (80/85/90/95%) | Centered Ranks (80/85/90/95%) | Control / Split-Half Top-1 (`n=287`, chance `0.0035`) | Artifacts |
|---|:---:|:---:|:---:|---|---|
| Paper Table 5 (`Llama-2-7B`, L16) | — | `1 / 1 / 3 / 12` | — | — | Reference |
| `movie_llama32_1b_k1` (1B, L8) | `0.855` | `1 / 1 / 4 / 16` | `36 / 53 / 83 / 149` | PC1 real/random `23.6×` | [`results/delta/movie_llama32_1b_k1/`](results/delta/movie_llama32_1b_k1/) |
| `movie_llama32_1b_k4` (1B, L8) | `0.875` | `1 / 1 / 3 / 14` | `40 / 59 / 92 / 164` | PC1 real/random `35.4×` | [`results/delta/movie_llama32_1b_k4/`](results/delta/movie_llama32_1b_k4/) |
| Random-prefix control (`k=1`, 1B L8) | `0.833` | `1 / 2 / 7 / 35` | `63 / 89 / 131 / 219` | — | in `k1/summary.json` |
| `movie_1b_k1_ctrl` (1B, L8) | `0.855` | `1 / 1 / 4 / 16` | `36 / 53 / 83 / 149` | `true/true` **`0.167`** (`~48×`) vs. `true/wrong` **`0.000`** / `rand` `0.007` | [`results/delta/movie_1b_k1_ctrl/`](results/delta/movie_1b_k1_ctrl/) |
| `movie_7b_k1_ctrl` (7B, L16) | `0.865` | `1 / 1 / 3 / 14` | `41 / 65 / 110 / 209` | `true/true` **`0.195`** (`~56×`) vs. `true/wrong` **`0.000`** / `rand` `0.007` | [`results/delta/movie_7b_k1_ctrl/`](results/delta/movie_7b_k1_ctrl/) |

**Key findings:**
- **C1 (3-seed verdict at 1B):** PerFit (`0.571 ± 0.011 / 0.451 ± 0.029`) decisively beats LoRA-C (`0.399 ± 0.003 / 0.350 ± 0.003`) and LoRA-P (`0.158 ± 0.000 / 0.051 ± 0.000`, `80.5%` invalid) on every seed, and leads OPPU (`0.554 ± 0.004 / 0.434 ± 0.004`) on 3-seed means (`+1.7` pts Acc / `+1.6` pts F1 unrounded). However, PerFit does not beat OPPU reliably per seed (paired using Modal `main_seed42` on seed 42 and Colab `effbs16` on seeds 43–44): paired CIs exclude zero only on seed 42 (`+2.9 [+0.6, +5.5]` Acc, `+3.9 [+0.8, +6.8]` F1) and include zero on seeds 43 (`+0.4 / −1.9`) and 44 (`+1.5 / +2.8`). OPPU also shows ~3–8× lower seed SD and 4× fewer invalid outputs (`0.0006` vs. `0.0026`). Exact prediction agreement across `lora_p` seeds is `49.3–50.1%`, confirming seed variation behind the identical aggregate scores.
- **C2 & C3 pass:** Every PerFit 1B seed and the 3-seed mean fall within ±5 pts of Paper Table 13 (`0.563 / 0.448`), and Full PerFit beats Stage-1-only on all 3 seeds (paired mean `+14.6` pts Acc / `+9.2` pts F1, all 95% CIs excluding 0).
- **Stage-2-only (Table 4 not reproduced at 1B or 7B) & Stage-1 two-role hypothesis:** At 1B (2 ep, no Stage 1), rank-64 (`0.379`, `25.2%` invalid) and rank-32 (`0.313`, `46.9%` invalid) suffer profile-size-dependent format collapse (Spearman `−0.82` / `−0.79`); tripling Stage-2 epochs (`s2only_cp_e6`) cuts invalid outputs `~14×` to `1.82%` (`0.479`), yet full PerFit still leads by `+9.9` pts Acc (`[+6.6, +14.0]`) and `+12.6` pts F1 (`[+9.6, +16.0]`), and by `+5.9` pts Acc over `cold100`. Moving to the paper's 7B backbone and `run.sh` Stage-2 preset (`14;15`, `eff_bs=16`, 4 ep, `lr=1e-4`, seed 42) still fails to reproduce Paper Table 4 (`~0.62` / `~0.60`): `s2only7b_cp` (`r=36`) scores `0.4437 / 0.3236` (`23.05%` invalid; `31/100` users `0%` valid; paired `main_7b − s2only7b_cp`: `+18.7 [+13.6, +24.9]` Acc) and `s2only7b_p` (`r=4`) scores `0.2105 / 0.1217` (`71.53%` invalid; `91/100` users `0%` valid; paired `+42.0 [+30.8, +53.9]` Acc). Auditing `apply_patch.py`, `reft_module.py`, and `run.sh` found no LoReFT math bug—instead, median users get only **8 optimizer steps** (`min=4, max=192`) at `eff_bs=16`, creating a sharp per-user history cliff (`hist >= 96` at `r=4`). Upstream ships no Stage-2-only script, so why Table 4 reached `~0.62 / ~0.60` remains open (untested confounders: single seed, `bs=4, ga=4` vs. native `bs=16, ga=1`, and no live `trainable_parameters` printout).
- **Single-layer sweep & final-block collapse:** Single-layer PerFit at `layer3` (`0.590 / 0.473`) or `layer6` (`0.590 / 0.476`) shows no detectable difference from 3-layer `7;9;11` (`+1.1` pts Acc, 95% CIs include 0; single seed) using 1/3 the trainable parameters. Accuracy falls past mid-layers (`L9`: `0.558`, `L12`: `0.483`) and collapses at the final block (`L15`: `0.000`, `100%` invalid, echoing the tag list like `zero_shot_seed42`), tracking the δ-vector mean-energy curve (`0.95` at L2 → `0.63` at L15).
- **3B scaling & 3-seed C1 (`Llama-3.2-3B`):** 3B PerFit averages `0.6438 ± 0.0028` Acc / `0.5355 ± 0.0037` F1 across seeds 42–44 (`+7.3` pts Acc / `+8.5` pts F1 over 1B 3-seed means, with ~4–8× tighter cross-seed SD). *Deviation check:* Seed 42 (T4 S1 + T4/A100 S2) shows no detectable difference from pure-A100 seeds 43 (`−0.45` pts Acc) and 44 (`−0.51` pts Acc; all pairwise 95% CIs include 0). Across all 3 seeds, 3B PerFit beats 3B OPPU (`0.5965 ± 0.0020 / 0.4903 ± 0.0019`; paired `+4.3` to `+5.1` pts Acc and `+4.3` to `+4.8` pts F1, 3/3 CIs excluding 0) and 3B LoRA-C (`0.4534 ± 0.0030 / 0.4082 ± 0.0011`; `+18.4` to `+19.5` pts Acc, 3/3 CIs excluding 0), plus seed-42 LoRA-P (`+47.7` pts Acc), supporting C1 across 3 seeds at 3B.
- **δ-vector structure & controls (1B + 7B):** `Llama-2-7B` L16 reproduces Paper Table 5 uncentered ranks (`1/1/3/14`, with the 95% rank 2 above the paper's `12`; mean-energy `0.865`) with centered ranks `41/65/110/209`. Split-half identification (`n=287`, chance `1/287 = 0.0035`) shows `true/true` reaches `0.167` (`~48×` chance, `same-cos +0.337`) on 1B and `0.195` (`~56×` chance, `+0.375`) on 7B, while `rand/rand` sits at `0.007` and `true/wrong` drops to **`0.000`** on both backbones. *Caveats:* split-half uses only the 287 users with ≥4 queries (`2–3` queries/half, underestimating true reliability); `true/wrong = 0.000` shows a user's centered δ depends on which history was retrieved rather than query content, but that alone does not show it encodes user preferences; single-seed, single-task result.
- **7B Table 2 anchor & 3-seed C1 (`main_7b`, `Llama-2-7b-hf`, seeds 42–44):** Using the upstream Movie Tagging preset (`14;15`, ranks `32/4`, 3 S1 / 4 S2 epochs, `--bs 4 --ga 4`, A100-40GB), PerFit averages **`0.6324 ± 0.0022`** Acc and **`0.5298 ± 0.0036`** F1 (`0.0013` invalid), reproducing Paper Table 2 (`0.630 / 0.518`). Across all 3 seeds, 7B PerFit beats 7B OPPU (`0.6120 ± 0.0007 / 0.5012 ± 0.0023`; paired `+1.9` to `+2.2` pts Acc and `+2.5` to `+3.5` pts F1, all 3/3 paired 95% CIs excluding 0) and 7B LoRA-C (`0.4624 ± 0.0084 / 0.4161 ± 0.0070`; `+15.9` to `+18.0` pts Acc), plus seed-42 LoRA-P (`0.1660 / 0.0667`, `80.47%` invalid, paired `+46.4` pts Acc), supporting C1 across 3 seeds at 7B (paired CIs cover test-user sampling per seed; see `lora_p`/`oppu` `grad_accum` truncation caveat above).
- **Modal vs. Colab parity & uncertainty:** Modal `main_seed42` shows no detectable difference from Colab `seed42_effbs16` (`−0.2` pts Acc / `−0.1` pts F1; CIs include 0). User-sampling 95% CI width (~0.14–0.16 on Acc) dwarfs cross-seed SD (`±0.011` at 1B, `±0.003` at 3B, `±0.002` at 7B).

## Quick start
```bash
bash scripts/setup_perfit.sh         # clones upstream PerFit at pinned commit a3fbd8b and applies the T4/fp16/v4 patch
python tests/test_patch_resume.py    # verifies crash-safe Stage-2 resumption (no GPU needed)
python tests/test_patch_modes.py     # verifies stage-1-only and zero-shot Stage-2 modes (no GPU needed)
python tests/test_eval_harness.py    # verifies user-bootstrap evaluator against upstream definitions
python tests/test_delta_analysis.py  # verifies SVD rank, mean-energy share, and random-prefix control math
python tests/test_delta_extract.py   # verifies BM25 retrieval, anti-leakage, and upstream prompt parity
python tests/test_delta_controls.py  # verifies split-half and wrong-user delta-vector controls

# Evaluate a run or compare two runs with paired user-level bootstrap CIs:
python -m src.eval_harness --task movie_tagging \
  --preds results/movie_tagging_llama32_1b/seed42_effbs16/predictions.json \
  --preds2 results/movie_tagging_llama32_1b/seed43_effbs16/predictions.json

# Run delta-vector extraction + SVD + random-prefix and wrong-user controls (GPU):
python -m src.delta_extract --task movie_tagging --model meta-llama/Llama-3.2-1B \
  --out results/delta/movie_1b_k1_ctrl --main-layer 8 --random-control --wrong-control