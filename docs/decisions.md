# Decisions and Ambiguities

Record every judgment call, paper ambiguity, and hardware-driven deviation here before or immediately upon running.

| # | Question | Options | What I chose | Why | Sensitivity check planned |
|---|----------|---------|--------------|-----|---------------------------|
| 1 | Is the paper's SVD centered? | centered / uncentered | Uncentered (provisional reading of paper) | Section 3.1 defines per-user difference-in-means vectors and applies SVD without describing an across-user mean-subtraction step; Figure 2 shows a non-zero mean along PC0 (collective shift). | Compute and report **both** uncentered and column-mean-centered SVD in Week 2 (same matrix definition, explicit cumulative squared-singular-value energy). |
| 2 | Appendix E.4 "2 epochs": stage 1 or stage 2? | `(3, 2)` vs `(2, 2)` | `(S1=3, S2=2)` | Appendix D.5.1 explicitly specifies 3 epochs for Stage 1 and 2 epochs for Stage 2. Table 9's `EP=4` is for the 7B task-optimized preset, not E.4's LLaMA3 ablation. E.4 says "trained for 2 epochs" without mapping it to stages. | Run a `(2, 2)` sensitivity check on 1B if time permits after 3 seeds and baselines. |
| 3 | Which users go into the delta-vector analysis? | test only / Stage-1 users / all | Stage-1 users (provisional reading of paper) | Table 5's `Ratio` values imply denominators of `829` (LaMP-2M), `274` (LaMP-2N), and `1543` (LaMP-4), matching the exact Stage-1 user counts in Table 6 rather than test-user counts. | Compare Stage-1 users vs. test-100 users in Week 2 SVD analysis. |
| 4 | T4 has no native BF16 | `bf16` / `fp16` base + `fp32` params | `fp16` base + `fp32` intervention params (`fp16` AMP) | Tesla T4 (compute capability 7.5) does not support BF16; FP32 trainable intervention weights preserve AMP stability. | Short `bf16` vs. `fp16` sanity check on A100 in Week 3, if available. |
| 5 | Batch size OOM on T4 (`Llama-3.2-1B`) | `BS=16` / `BS=8` / `BS=8 + grad_accum=2` | `BS=8` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Seed 42) | `BS=16` OOM'd at Stage-1 step 500/597 (`14,499 MiB`) during Llama-3's 128k-vocabulary FP32 cross-entropy logits allocation. `BS=8` completed (`8,709 MiB` S1 / `7,983 MiB` S2). | Check wiring `gradient_accumulation_steps=2` in Step 2 so subsequent runs can match the intended effective batch size; record micro-batch and accumulation separately. |
| 6 | Invalid tag outputs during evaluation | drop / count wrong | Count as wrong + log `invalid_output_rate` separately | This is the chosen strict evaluation policy. Verify the exact upstream `LaMPEvaluation` behavior during the code walkthrough rather than assuming it matches. | Track on every run (Seed 42 measured `0.003`, approximately 10/3,302). |

## Logged Setup & Paper Audit Notes (2026-12-20 to 2026-12-22)

- **1B Backbone & Ranks:** Used `meta-llama/Llama-3.2-1B` (paper Table 13 label: `LLaMA3-1B`), layers `7;9;11`, positions `f7+l7`, collective/personal ranks `32 / 32` (explicitly overriding Table 9's 7B `ULRank=4` preset to match Appendix E.4).
- **Stage-1 sample count:** `N_S1=100000` is a loader cap; actual Stage-1 dataset size confirmed from the loader log is **3,181** samples.
- **Trainable parameter count:** Runtime counter reported **786,630** trainable parameters (`0.0637%` of `1,235,814,400` base-model parameters). A simple six-intervention calculation using `2rd+r` per intervention, with `d=2048` and `r=32`, gives `786,624`; investigate the six-parameter difference during the Step 2 code walkthrough. Retain the runtime count as the measured value unless the source of the difference is identified.
- **Artifact namespacing:** All Llama-3.2-1B outputs live under `llama32_1b` directories so historical TinyLlama pilot artifacts remain untouched.

## PDF audit notes — questions for independent testing

- **Table 13:** `LLaMA3-8B` and `LLaMA3-3B` report identical PerFit scores across all eight metrics despite different backbone sizes and parameter counts. The reported `% Param` for two-stage methods (PerFit, OPPU) also appears to be half of `#Param / total_params`. For example, `0.79M / 1.2358B` is approximately `0.064%`, while Table 13 reports `0.032%`. Investigate the counting convention or possible reporting discrepancy; do not assume the explanation.
- **Table 10:** The reported PerFit standard deviations for LaMP-2M, LaMP-2N, and LaMP-4 are approximately `3e-5` to `9e-5`. LaMP-3 reports identical PerFit/OPPU means and standard deviations (`0.179 ± 5.2e-3`, `0.443 ± 5.9e-3`) alongside `p = 0.256 / 0.632`. Verify these entries and their interpretation against the table and, if possible, the authors' implementation.
- **Table 5:** The implied `Ratio` denominators are `829`, `274`, and `1543`, matching Table 6's Stage-1 user counts for LaMP-2M, LaMP-2N, and LaMP-4. Verify this relationship during the delta-vector reproduction. These are inferred denominators, not explicitly printed denominator labels.
