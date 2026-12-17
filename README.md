# PerFit under constraints: a reproducibility study
Reproducing and stress-testing **PerFit: Exploring Personalization Shifts in Representation Space of LLMs** (ICLR 2026) on free-tier GPUs. DSG BYOP 2026-27, Reproducibility Track.

- Paper: https://openreview.net/pdf/d02beab7753d640da1f4b85602bba376edb8806e.pdf
- Authors' code: https://github.com/JiahongLiu21/PerFit (no license file; not copied here, cloned at a pinned commit)

## Status
| Claim | Planned check | Status |
|---|---|---|
| PerFit beats LoRA-C / LoRA-P, close to OPPU (LaMP-2M, 1B) | C1, C2 | not started |
| Stage 1 only is clearly worse than full | C3 | not started |
| Personalization shifts are low-rank, split into collective + personal | delta-vector SVD | not started |
| Seed variance in the paper's Table 10 | multi-seed rerun | not started |
| Table 13: identical PerFit rows for 3B and 8B | measure 1B, 3B | not started |

## Quick start
```bash
bash scripts/setup_perfit.sh   # clones the authors' repo at a pinned commit and applies the T4/fp16 patch
```
See `notebooks/perfit_pilot.ipynb` for the working pilot (TinyLlama-1.1B, free Colab T4).

## Repository layout
`configs/` run configs - `scripts/` setup and patch - `src/` run logging, evaluation - `results/` one folder per run - `docs/` daily log, decisions, weekly teach-backs - `notebooks/` Colab notebooks

## Credits and honesty notes
This is an independent reproduction. The method and the original code belong to the PerFit authors. Parts I reimplement (baselines, delta-vector analysis) will be marked as such.
