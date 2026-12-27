# Mid-Evaluation Report: PerFit under Constraints (Reproducibility Track)
Akarsh Garg · Repo: https://github.com/agcode-maker/perfit-reproduction · Full tables and CIs: `docs/mid_eval_report.md`

## 1. Work completed so far
- Built a reproducible free-T4 setup around the authors' pinned commit (`a3fbd8b`) with a patch for fp16, gradient accumulation to match the paper's batch size of 16, crash-safe per-user resume in Stage 2, and ablation flags. Added a user-level bootstrap evaluation harness (matching upstream metrics) and 5 unit-test suites.
- Reproduced PerFit on `Llama-3.2-1B` (LaMP-2M, 3 seeds): got 0.571 ± 0.011 accuracy and 0.451 ± 0.029 macro-F1, closely matching Paper Table 13 (0.563 and 0.448).
- Ran Stage-1-only (3 seeds) and zero-shot ablations: Stage 1 alone gets 0.425 accuracy (0.359 F1), so Stage 2 adds 11.5 to 18.7 accuracy points across seeds (statistically significant on paired user bootstrap, similar to the paper's 16.4-point gap on 7B). Zero-shot base 1B gets 0% because it copies the prompt's tag list instead of outputting a single tag.
- Completed the δ-vector SVD analysis (Paper Observations 1 and 2) across all 829 Stage-1 users at layer 8. Uncentered effective ranks are 1 / 1 / 4 / 16 for 80 / 85 / 90 / 95% of energy (close to the paper's 1 / 1 / 3 / 12 on 7B), and 1 / 1 / 3 / 14 with k = 4 retrieved items.
  - Looking deeper, 86% of the total energy comes from a single shared shift across all users—that is why the uncentered rank is 1. After removing that shared mean, user-specific differences need 36 / 53 / 83 / 149 dimensions (close to PerFit's personal rank of 32).
  - Against a random-text prefix of the same length, real history shifts the model 24× more along the main direction (35× at k = 4) and needs fewer user-specific dimensions (36 vs. 63 at 80%). However, random text also creates a shared shift (83% of its energy is in its mean), so uncentered rank-1 alone is partly just the effect of prepending context.
- Kept the repo documented with a daily log, a decisions log for every paper ambiguity, a walkthrough of the authors' code, and Week 1 notes.

## 2. Self-assessment against mid-evaluation goals (~75–80%)
| Proposal goal | Achieved |
|---|---|
| Working repository with a documented T4 setup | 100% |
| LaMP-2M reproduced on a small backbone, with baselines and 3 seeds | ~60% (3 PerFit seeds + zero-shot & Stage-1-only done; LoRA-C, LoRA-P, and OPPU still pending) |
| δ-vector analysis on a small backbone | 100%, plus k = 4, random-prefix control, and layer sweep |
| Stage ablation compared with the paper | ~60% (Stage-1-only done; Stage-2-only pending) |

Success criteria C2 (within 5 points of the paper) and C3 (Stage 1 only is clearly worse) both passed. C1 (beating LoRA-C and LoRA-P, close to OPPU) cannot be tested yet until those baselines are implemented.

## 3. Unexpected challenges in the last two weeks
- **T4 hardware constraints:** The authors' scripts hard-code bf16 (not supported on T4), and batch size 16 ran out of memory during Stage 1. I patched the code to fp16 with gradient accumulation (8 × 2) and verified on seed 42 that batch size 8 vs. effective 16 barely changed the result. Frequent free-Colab disconnects also forced me to add per-user checkpointing so Stage 2 can resume safely.
- **Higher seed variance than expected:** Seed 43 came in 5.3 macro-F1 points (2.1 accuracy points) below seed 42, and only 73–83% of predictions matched between seeds.
- **Slow, uninformative baseline:** Zero-shot generation took ~4 hours on a T4 only to return 0% invalid outputs. I now check output formatting and runtime on a small subset before running full generation baselines.
- **Bugs caught in my own scripts:** My first paired-bootstrap script reported the bootstrap mean instead of the exact observed difference, and my first δ-extraction sanity check tripped in fp16 due to large scale differences across layers. Both are fixed and covered by tests.
- **Unspecified details in the paper:** The paper leaves open the retrieval count k, the movie-tagging retrieval prompt, layer indexing, and whether SVD is centered. In addition, Hugging Face Llama's final hidden state is post-norm, so layer 16 isn't directly comparable to raw residual layers. I logged each decision and checked sensitivity where possible (k = 4, centered vs. uncentered, layer sweep).

## 4. Plan going forward
I will get access to institute GPUs after Jan 3, which removes the T4 bottleneck.
1. **Week 1 (after Jan 3):** Implement and run LoRA-C, LoRA-P, and OPPU to test C1, along with the Stage-2-only ablation.
2. **Week 2:** Run the PerFit layer sweep and low-user cold-start experiments (Tables 11 and 14) using the same user-level bootstrap setup.
3. **Week 3:** Add stronger δ-vector controls (wrong-user history and split-half reliability to separate sampling noise from true user structure), then run the δ-vector analysis on Llama-2-7B and LaMP-2N to compare directly with Paper Table 5.
4. **Week 4:** Check the remaining paper anomalies—a Llama-3.2-3B run (Table 13 lists identical 3B and 8B rows), a 7B multi-seed run (Table 10's near-zero variance), and a frozen random-subspace control.
5. **Final wrap-up:** Write the final report, polish the README, record the 2-minute walkthrough video, and build a small demo if time permits.