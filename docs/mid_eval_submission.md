# Mid-Evaluation Report: PerFit under Constraints (Reproducibility Track)
Akarsh Garg · Repo: https://github.com/agcode-maker/perfit-reproduction · Full notes and logs: `docs/mid_eval_report.md`

## 1. Work completed so far

**Setup and evaluation harness**
- Built the repository around the authors' pinned commit (`a3fbd8b`) with a patch for free-T4 runs. The basic `bf16 → fp16` switch was completed on Dec 17; in the last two weeks I extended that patch with gradient accumulation (`batch 8 × 2` to match the paper's effective batch size of 16), per-user resumable Stage-2 saving (JSONL), and `stage-1-only` and `zero-shot` flags.
- Wrote an evaluation harness (`src/eval_harness.py`) computing accuracy, macro-F1, invalid-output rate, user-level bootstrap 95% CIs (`B = 2000`), and paired comparisons matching upstream `LaMPEvaluation` definitions (invalid outputs count as wrong), along with 5 CPU unit-test suites. All 5 pass.

**Main results (`meta-llama/Llama-3.2-1B`, LaMP-2M, 100 test users, 3,302 queries)**

| Run | Eff. BS | Accuracy (95% User-Bootstrap CI) | Macro-F1 (95% User-Bootstrap CI) | Invalid Rate |
| :--- | :---: | :--- | :--- | :---: |
| Paper Table 13 (`LLaMA3-1B`, reference) | 16 | 0.563 | 0.448 | — |
| Majority class (`based on a book`, full test set) | — | 0.246 | — | 0.000 |
| `zero_shot_seed42` (base 1B) | — | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 1.000 |
| `seed42_stage1only` | 16 | 0.393 (0.346–0.448) | 0.359 (0.319–0.398) | 0.0030 |
| `seed43_stage1only` | 16 | 0.445 (0.415–0.470) | 0.341 (0.316–0.361) | 0.0027 |
| `seed44_stage1only` | 16 | 0.437 (0.415–0.460) | 0.376 (0.345–0.404) | 0.0033 |
| **Stage-1-only 3-seed mean ± SD** | 16 | **0.425 ± 0.028** | **0.359 ± 0.018** | **0.0030** |
| `seed42_effbs16` | 16 | 0.581 (0.499–0.655) | 0.470 (0.428–0.497) | 0.0027 |
| `seed43_effbs16` | 16 | 0.560 (0.477–0.634) | 0.417 (0.376–0.444) | 0.0027 |
| `seed44_effbs16` | 16 | 0.572 (0.495–0.639) | 0.465 (0.423–0.494) | 0.0024 |
| **Full PerFit 3-seed mean ± SD (`effbs16`)** | 16 | **0.571 ± 0.011** | **0.451 ± 0.029** | **0.0026** |
| `seed42_bs8` (batch-size check) | 8 | 0.585 | 0.482 | 0.0027 |

- Every `effbs16` seed and the 3-seed mean fall within ±5 points of Paper Table 13 (`0.563` Acc / `0.448` Macro-F1).
- On paired user-level bootstrap tests (Full minus Stage-1-only, computed from unrounded values), Stage 2 adds **+18.7 / +11.5 / +13.5** accuracy points (mean +14.6; 95% CIs: `[+6.4, +30.4]`, `[+4.4, +17.8]`, `[+5.3, +20.7]`) and **+11.0 / +7.6 / +8.9** macro-F1 points (mean +9.2; 95% CIs: `[+5.4, +14.7]`, `[+3.5, +10.3]`, `[+4.5, +12.1]`). All intervals exclude zero; the paper's reported 7B gap is +16.4 accuracy points.
- Zero-shot base 1B scores `0.000` (100% invalid outputs) because it echoes the candidate tag list instead of outputting a single tag.
- Effective batch 16 vs. batch 8 on seed 42 differs by `−0.4` pts Acc (`[−1.4, +0.6]`) and `−1.2` pts Macro-F1 (`[−2.6, +0.3]`), with paired 95% CIs including zero.

**δ-vector SVD analysis (Paper Observations 1 and 2, `Llama-3.2-1B`, LaMP-2M, 829 Stage-1 users, layer 8 of 16)**

| Setting | Mean-Energy Share | Uncentered Ranks (80/85/90/95%) | Centered Ranks (80/85/90/95%) | PC1 Real / Random |
| :--- | :---: | :---: | :---: | :---: |
| Paper Table 5 (`Llama-2-7B`, layer 16) | — | 1 / 1 / 3 / 12 | — | — |
| `Llama-3.2-1B`, `k = 1` (layer 8) | 0.855 | 1 / 1 / 4 / 16 | 36 / 53 / 83 / 149 | 23.6× |
| `Llama-3.2-1B`, `k = 4` (layer 8) | 0.875 | 1 / 1 / 3 / 14 | 40 / 59 / 92 / 164 | 35.4× |
| Random-prefix control, `k = 1` (layer 8) | 0.833 | 1 / 2 / 7 / 35 | 63 / 89 / 131 / 219 | — |

- Uncentered ranks closely match Paper Table 5, and `k = 1` and `k = 4` give very similar results.
- The across-user mean carries 85.5% of total energy (`k = 1`; 87.5% at `k = 4`), which drives the uncentered rank-1 result at 80% and 85%. After subtracting that shared mean, user-specific variation spreads across 36 / 53 / 83 / 149 dimensions (`k = 1`) rather than 1–4.
- Against an equal-length random-text prefix (`k = 1`), real history shifts 23.6× more along PC1 (35.4× at `k = 4`) and 5.0× more along PC2 (3.4× at `k = 4`), and has lower centered ranks (36 vs. 63 at 80%). However, random text also puts 83.3% of its energy into its mean (`1 / 2 / 7 / 35` uncentered), so uncentered rank-1 alone is partly just the effect of prepending context. Random text is also not a pure sampling-noise baseline, so finite-sample noise from ~3.8 queries per user is not isolated yet.
- Layer sweep (`k = 1`): uncentered rank at 80% energy is `1` for layers 1–10 and rises to `3–6` for layers 11–15 (`3` at L11–13, `4` at L14, `6` at L15). Mean-energy share drops from `0.92` at layer 1 (`0.95` at layer 2) to `0.63` at layer 15. Layer 16 is excluded because Hugging Face Llama applies its final RMSNorm there (`r@0.8 = 4`, mean-energy `0.71`).

**Documentation**
- Maintained a daily log (`docs/log.md`), decisions log (`docs/decisions.md`), paper spec (`docs/paper_spec.md`), upstream code walkthrough (`docs/code_walkthrough.md`), Week 1 write-up (`docs/teachback/week1.md`), and detailed report (`docs/mid_eval_report.md`).

## 2. Self-assessment against mid-evaluation goals (~75–80%)

| Goal in my proposal | Achieved |
| :--- | :--- |
| Working repository with a documented free-T4 setup | 100% |
| LaMP-2M reproduced on a small backbone, with baselines and 3 seeds | ~60% (3 PerFit seeds, zero-shot, and Stage-1-only done; LoRA-C, LoRA-P, and OPPU not yet built or run) |
| δ-vector analysis on a small backbone | 100% (plus `k = 4`, random-prefix control, and layer sweep) |
| Stage ablation compared with the paper | ~60% (Stage-1-only done for 3 seeds; Stage-2-only not yet run) |

- **C2 (within 5 points of Paper Table 13):** passed on every seed and the 3-seed mean.
- **C3 (Stage-1-only clearly worse than full PerFit):** passed on all 3 seeds (paired 95% CIs exclude zero).
- **C1 (beats LoRA-C and LoRA-P, close to OPPU):** not yet testable until those baselines are run.

## 3. Challenges I did not anticipate in the last 2 weeks

- **Memory limits and disconnects on free T4:** After the earlier Dec 17 `fp16` setup, batch size 16 still ran out of memory during Stage 1 on `Llama-3.2-1B` (large logits allocation for the 128k vocabulary), so I added gradient accumulation (`8 × 2`) and checked it against batch 8 on seed 42. Free Colab disconnects also required adding per-user resumable saving in Stage 2.
- **Larger seed spread than expected:** On a paired bootstrap test, seed 43 trails seed 42 by `−2.1` pts Acc (`[−3.8, −0.5]`) and `−5.3` pts Macro-F1 (`[−7.3, −3.4]`), with only 73–83% exact output agreement across seeds (partly from `temperature = 0.1` sampling). Paper Table 10 reports SDs of `~3e-5` to `9e-5` on LaMP-2M/2N/4 (over two orders of magnitude smaller than our 1B accuracy SD of `0.011`), though for a 7B model. Single-run full PerFit accuracy CIs are also wide (~±7–8 points), so comparisons require paired tests.
- **Slow, uninformative zero-shot baseline:** Zero-shot generation took about 4.08 hours on a T4 and returned 0% accuracy (100% invalid outputs). I now smoke-test formatting and runtime on 1–2 users before launching full generation baselines.
- **Bugs caught in my own scripts:** My first paired-bootstrap code reported the bootstrap mean instead of the exact observed difference, and my first δ-vector sanity check tripped at `0.1468` in `fp16` due to large activation scale differences across layers (`fp32` check gave `min cosine >= 0.9999999`; `fp16` per-layer relative L2 `<= 0.0060`). Both are fixed and covered by unit tests.
- **Unspecified details in the paper:** The paper does not specify retrieval count `k`, the movie-tagging retrieval prompt, layer indexing, or whether SVD is centered. In Hugging Face Llama, the final hidden state (layer 16 on 1B, layer 32 on 7B) is post-RMSNorm and not directly comparable to raw residual layers. I also noted that Table 5's ratio column matches `r / #users` even though its caption says `4096`, and Table 13 lists identical PerFit scores for 3B and 8B. I logged these rather than guessing.

## 4. Plan going forward

Rather than waiting until Jan 3 for institute GPUs, I plan to try Modal first (if I can set up billing/credits cleanly) and use institute GPUs after Jan 3 as a fallback or for heavier runs.

**Immediate (Dec 28 – Jan 3, CPU prep + Modal if available):**
- Implement and unit-test LoRA-C, LoRA-P, and OPPU baseline scripts, Stage-2-only mode, and stronger δ-vector controls (wrong-user-history control and split-half reliability to separate ~3.8-query sampling noise from real user structure).
- If Modal is set up, start running LoRA-C, LoRA-P, OPPU, and the Stage-2-only ablation right away.

**Next (on Modal or institute GPUs after Jan 3):**
1. Finish LoRA-C, LoRA-P, and OPPU (to test C1) and the Stage-2-only ablation.
2. Run the PerFit layer sweep and low-user cold-start experiments (Tables 11 and 14) with paired user-level bootstrap CIs.
3. Run the δ-vector analysis with the stronger controls on `Llama-2-7B` and LaMP-2N to compare directly with Paper Table 5.
4. Check the remaining paper anomalies: `Llama-3.2-3B` (Table 13's identical 3B and 8B rows), a `Llama-2-7B` multi-seed run (Table 10 variance), and a frozen random-subspace control.
5. Finish the final report, polish the README, and record the 2-minute walkthrough video.