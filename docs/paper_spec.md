# PerFit paper specification — experiment register

Paper source: *PerFit: Exploring Personalization Shifts in Representation Space of LLMs*, ICLR 2026. Pages 6–9 and 28–33 reviewed for this register.

| Experiment | Backbone | Task | Layers | Rank (C / P) | Positions | Epochs (S1 / S2) | LR / BS | Test Users | Target Metric | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Main 1B (Table 13) | `meta-llama/Llama-3.2-1B` (paper row: LLaMA3-1B) | LaMP-2M | `7;9;11` | `32 / 32` | `f7+l7` | `3 / 2*` | `1e-4 / 8**` | 100 | Acc **0.563** / F1 **0.448** | Completed: Seed 42; see `log.md` for observed metrics. |
| Main 1B (Table 13) | `meta-llama/Llama-3.2-1B` (paper row: LLaMA3-1B) | LaMP-2N | `7;9;11` | `32 / 32` | `f7+l7` | `3 / 2*` | `1e-4 / 8†` | 49 (Table 6) | Acc **0.796** / F1 **0.577** | Planned; not yet run locally. |
| Main 7B (Table 2; stretch anchor) | `meta-llama/Llama-2-7b-hf` | LaMP-2M | `14;15` (Table 9) | `32 / 4` (Table 9) | `f7+l7` | `3 / 4***` | `1e-4 / 16` | approximately 100 | Acc **0.630** / F1 **0.518** | Stretch anchor; not yet run locally. |

## Table 13 baseline targets — LLaMA3-1B, LaMP-2M

| Method | Accuracy | F1 |
| :--- | ---: | ---: |
| LoRA-C | 0.402 | 0.349 |
| LoRA-P | 0.105 | 0.041 |
| OPPU | 0.529 | 0.405 |
| PerFit | 0.563 | 0.448 |

## Reading notes tied to the requested sections

- **Tables 2–3 (pp. 7–8):** Main 7B PerFit results include LaMP-2N 0.818 / 0.586 and LaMP-2M 0.630 / 0.518. Table 3 reports generation results: LaMP-4 0.207 / 0.186; LaMP-5 0.521 / 0.451; LaMP-7 0.525 / 0.472 (R-1 / R-L).
- **Table 4 (p. 9):** LaMP-2M full PerFit = 0.630 / 0.518; Stage-1 only = 0.466 / 0.415; Stage-2 (C+P) = 0.620 / 0.496; Stage-2 (P) = 0.599 / 0.473.
- **Figure 5 (p. 8):** Increasing collective or personal rank generally helps; personal-rank increases appear more influential, and a sufficiently large personal rank can approach strong performance even with lower collective rank.
- **Figure 6 (p. 9) and Table 11 (p. 31):** The layer sweep favors earlier/middle layers. Movie Tagging peaks around layer 10 (Acc 0.634, F1 0.523); News Categorization peaks around layer 10 (0.817, 0.603); News Headline Generation peaks around layer 5 (R-1 0.208, R-L 0.187). Layer 31 collapses.
- **Appendix D.4–D.5 (pp. 28–30):** AdamW, learning rate `1e-4`, weight decay `1e-2`, warmup ratio `0.1`, gradient clip `0.3`, linear scheduler, BF16 in the paper; batch size generally 16 (exceptions by task). Stage-specific default: base stage 3 epochs, personal stage 2 epochs. LoRA baselines use `r=8`, `alpha=8`, dropout `0.05`.
- **Table 9 (p. 30):** Movie Tagging task-optimized preset is LRank 32, ULRank 4, layers `14;15`, positions `f7+l7`, EP 4. This differs from the LLaMA3-1B backbone-ablation configuration in E.4.
- **Appendix E.1 / Table 10 (p. 31):** PerFit vs OPPU p-values: LaMP-2N Acc 0.026, F1 0.089; LaMP-2M Acc 0.007, F1 0.003; LaMP-4 R-1 0.024; LaMP-5 R-L 0.011. Table gives mean ± standard deviation across runs.
- **Appendix E.2 / Table 11 (p. 31):** Layer-wise comparisons as summarized above.
- **Appendix E.4 / Table 13 (pp. 32–33):** All LLaMA3 backbone sizes use C/P ranks 32/32, layers `7;9;11`, positions `f7+l7`, and the prose says 2 epochs. The LLaMA3-1B row targets LaMP-2M 0.563 / 0.448 and LaMP-2N 0.796 / 0.577.
- **Appendix E.5 / Table 14 (p. 33):** For LaMP-2M, PerFit with 10 Stage-1 users scores 0.535 / 0.398; with 100 Stage-1 users, 0.587 / 0.464. This is the limited-collective-user comparison, not the Table 13 backbone row.

## Notes on this constrained run

- `N_S1=100000` is a **maximum loader sample cap**, not the available row count. The Stage-1 loader used **3,181** samples in the completed LaMP-2M Seed 42 run.
- For the completed T4 run, `BS=16` OOM'd at Stage-1 step `500/597` (`14,499 MiB`) during the Llama-3.2-1B vocabulary-sized FP32 cross-entropy allocation. The successful Seed 42 run used **micro-batch size 8** with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- The runtime trainable-parameter counter reported **786,630** parameters (`0.0637%` of `1,235,814,400` base-model parameters). The simple six-intervention formula gives `786,624`; investigate the six-parameter difference during the code walkthrough.
- The T4 run used the notebook's FP16 base-model compatibility path with FP32 trainable intervention parameters, rather than the paper's BF16 setting. Record this as a hardware-driven deviation.
- The completed LaMP-2M Seed 42 metrics were accuracy **0.5845**, macro-F1 **0.4816**, majority baseline **0.246**, and invalid-output rate **0.003**. Stage 1 took **1,026 s** and Stage 2 took **2,071 s**. The run is a preliminary single-seed reproduction; multi-seed validation is pending. Full execution details are in `docs/log.md`.

`*` The selected runnable pair `(S1,S2)=(3,2)` follows the explicit stage-specific split in D.5.1. E.4's phrase “trained for 2 epochs” does not say how its count maps to separate stages; this interpretation is recorded in `decisions.md`.

`†` Planned T4 batch size for LaMP-2N is 8 based on the observed LaMP-2M OOM at batch size 16. This LaMP-2N run has not yet been executed; record its actual batch size and any deviations after running.

`**` Batch size 16 is the general D.4 paper setting. For the completed LLaMA3-1B LaMP-2M T4 run, batch size 16 OOM'd and batch size 8 completed. Future T4 runs should record the actual micro-batch size and gradient-accumulation setting separately.

`***` Table 9 lists `EP=4` for the 7B Movie Tagging task-optimized preset, but does not provide an explicit S1/S2 split in that table. The 7B anchor's stage mapping must be checked against the upstream launcher before running; treat this row as provisional.

## PDF audit notes — questions for independent verification

1. **Table 13:** LLaMA3-3B and LLaMA3-8B report identical PerFit scores across all eight metrics despite different backbone sizes and parameter counts. The reported `% Param` for two-stage methods (PerFit and OPPU) also appears to be half of `#Param / total_params`. For example, `0.79M / 1.2358B` is approximately `0.064%`, while Table 13 reports `0.032%`. Investigate the counting convention or reporting discrepancy; do not assume the explanation.
2. **Table 10:** Investigate the small reported PerFit standard deviations for LaMP-2M, LaMP-2N, and LaMP-4 (approximately `3e-5` to `9e-5`), and the identical LaMP-3 PerFit/OPPU means and standard deviations (`0.179 ± 5.2e-3`, `0.443 ± 5.9e-3`) alongside reported p-values `0.256 / 0.632`.
3. **Table 5:** The implied `Ratio` denominators are `829`, `274`, and `1543`, matching Table 6's Stage-1 user counts for LaMP-2M, LaMP-2N, and LaMP-4. Verify this relationship during the delta-vector reproduction. These are inferred denominators, not explicitly printed denominator labels.
