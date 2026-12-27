# Mid-Evaluation Report: PerFit under constraints (Reproducibility Track)
Akarsh Garg · Repo: [GitHub link] · Detailed write-up with all tables: `docs/mid_eval_report.md` in the repo

## 1. Work completed so far
- **Setup on a free T4.** I run the authors' code at a pinned commit and apply my own patch (fp16 instead of bf16, gradient accumulation to match the paper's batch size, a resumable stage 2, and stage-1-only and zero-shot modes). I also wrote an evaluation harness (accuracy, macro-F1, invalid-output rate, bootstrap intervals over users, paired comparisons) that matches the authors' evaluator, and 5 unit-test suites.
- **PerFit reproduced on Llama-3.2-1B, LaMP-2M, 3 seeds:** accuracy 0.571 ± 0.011 and macro-F1 0.451 ± 0.029, against the paper's 0.563 and 0.448.
- **Stage-1-only ablation (3 seeds):** accuracy 0.425. Adding stage 2 gains 11.5 to 18.7 points with intervals excluding zero (the paper's 7B gap is 16.4). A zero-shot base model scores 0%, because it copies the tag list instead of answering.
- **δ-vector analysis** (the paper's Observations 1 and 2) on 829 users: effective ranks 1 / 1 / 4 / 16 at 80 / 85 / 90 / 95% of the variance, against the paper's 1 / 1 / 3 / 12 on 7B. I also ran k = 4 retrieved items, a random-prefix control and a layer-by-layer sweep.
- **Documentation:** daily log, a decisions log for every point where the paper is unclear, a walkthrough of the authors' code, and weekly write-ups of what I learned.

## 2. Self-assessment against my mid-evaluation goals: about 80%
| Goal in my proposal | Achieved |
|---|---|
| Working repository with a documented T4 setup | 100% |
| LaMP-2M reproduced on a small backbone, with baselines and 3 seeds | about 60%: 3 seeds and 2 baselines done; LoRA-C, LoRA-P and OPPU not yet run |
| δ-vector analysis on a small backbone | 100%, with extras (k = 4, control, layer sweep) |
| Stage ablation compared with the paper | about 60%: stage-1-only done; stage-2-only not yet |

My success criterion C2 (within 5 points of the paper) and C3 (stage 1 only is clearly worse) passed. C1 (beats LoRA-C and LoRA-P) can't be tested until those baselines exist.

**What the analysis shows.** The rank-1 result mostly reflects the shared (mean) shift, which carries 86% of the energy. After removing it, the user-specific part needs 36 / 53 / 83 / 149 dimensions. Real history shifts the model's state about 24 times more than random text of the same length along the main direction, but random text also produces a mostly shared shift. Real history is lower-dimensional than random text (36 vs 63 dimensions at 80%), but random text is not a pure noise floor, so I have not isolated sampling noise.

## 3. Challenges I did not anticipate
- The authors' scripts hard-code bf16, which a T4 doesn't support, and a batch of 16 doesn't fit in memory. I patched it to fp16 with accumulation and checked the batch-size change doesn't matter at this resolution.
- Seed-to-seed variation was larger than expected: seed 43 is 5.3 macro-F1 points below seed 42, and only 73–83% of generated outputs match between seeds.
- The zero-shot baseline took about 4 hours of T4 time and returned 0%, so it's uninformative. I now check cost before running generation baselines.
- My first version of the paired-comparison estimate was biased (it used the bootstrap mean). I caught it and fixed it, with a test.
- The δ analysis needed care: BM25 is unstable on very small per-user histories, the last hidden state in Hugging Face Llama is after the final norm, and the paper leaves several choices open (how many history items, prompt template, centered or uncentered SVD, layer indexing). I recorded each choice in my decisions log.
- Free T4 sessions disconnect, which is why stage 2 now saves progress per user.

## 4. Plan going forward (moving to institute GPUs after Jan 3)
1. **Baselines and ablation:** implement LoRA-C, LoRA-P and OPPU to test C1, and run the stage-2-only ablation.
2. **PerFit experiments:** layer sweep and cold-start with few users, using the same user-level intervals.
3. **Stronger δ-vector controls:** a wrong-user-history control and split-half reliability, then the same analysis on Llama-2-7B and LaMP-2N to compare with the paper's Table 5.
4. **Checks of the paper's tables:** a 3B run (Table 13's identical 3B and 8B rows), a 7B multi-seed run (Table 10's tiny variance), and a frozen random-subspace control.
5. **Deliverables:** final report, cleaned README, 2-minute video and a small demo if time allows. [Add dates.]
