# PerFit Upstream Code Walkthrough

**Target revision:** `a3fbd8b`  
**Task/backbone discussed:** LaMP-2M (Movie Tagging), `meta-llama/Llama-3.2-1B`  
**Configuration discussed:** layers `7;9;11`, collective rank `32`, personal rank `32`, positions `f7+l7`, `share_weights=True`.

> **Source-integrity note:** The three files supplied for this walkthrough are *patched working-tree snapshots*, not pristine upstream files. `stage1_train.py` and `stage2_train.py` contain `# [perfit-patch]` and `# [perfit-patch-v2]` markers; `reft_module.py` contains `# [perfit-patch]`. The walkthrough below therefore describes the uploaded snapshots and explicitly identifies patch-added behavior. Before labelling this as a verified walkthrough of pristine commit `a3fbd8b`, compare the relevant sections against `git show a3fbd8b:<path>` from the clean upstream clone. The core model/data-flow sections below are visible in these supplied files; gradient accumulation, sample/user caps, dtype overrides, and JSONL resume logic are patch additions.

## End-to-end data flow

### Stage 1 — shared task intervention (`train/stage1_train.py`)

1. `DataProcessor.load()` reads `./data/<task_name>/user_others.json` and `./configs/prompt.json` (`DataProcessor`, `load`, lines 151–162). `process_train_data()` iterates over each training user's `query` samples, extracts/truncates the article to 768 tokens, and builds `prompt` and `full_prompt` rows (lines 164–178). The uploaded patch applies `PERFIT_MAX_S1` after constructing the rows (lines 176–177); it is a cap, not a target sample count.
2. `create_dataset()` converts the rows to a Hugging Face `Dataset` and wraps it in `LampReftGenerationDataset` (lines 180–190). That dataset tokenizes the prompt and full prompt; its labels mask the prompt portion with `IGNORE_INDEX=-100` so the loss is computed on the completion (see `lib/reft_module.py`, `LampReftGenerationDataset.tokenize`, lines 31–60).
3. `ModelManager` loads the tokenizer and base causal LM, then `setup_reft_model()` creates one `GlobalLocalUnOrthIterativeLoreftIntervention` per configured intervention layer and wraps the base model using `pyreft.ReftConfig` / `pyreft.get_reft_model()` (lines 47–103). `setup_trainer()` configures `ReftTrainerForCausalLM`, the collator, and `TrainingArguments` (lines 105–140). `main()` seeds, trains, and saves the ReFT intervention checkpoint at `run_dir/ckpt/k0-<task>-<task>-task_reft_ckpt` (lines 194–224).

For the user's run, `7;9;11` with `share_weights=True` produces **three** representation entries: the code duplicates the layer list for `f7+l7` only when `share_weights` is false (lines 78–99). The uploaded patch adds `PERFIT_GRAD_ACCUM` to the Trainer arguments (line 109) and the sample cap (lines 176–177); these should not be attributed to the pristine upstream revision without checking it.

### Stage 2 — per-user adaptation and generation (`train/stage2_train.py`)

1. `Trainer.__init__()` initializes the tokenizer and base model once, loads prompt templates and `./data/<task_name>/<data_type>.json`, selects the task's article extractor, and (in the uploaded patch) loads any partial prediction journal (lines 41–55, 57–104, 231–244).
2. `run()` iterates over test users. For each index not already completed, `process_user(index)` loads the Stage-1 ReFT checkpoint onto the existing `self.base_model`, enables the local branch and freezes the global branch, builds a dataset from that user's `profile`, and trains a `ReftTrainerForCausalLM` (lines 190–217). It then generates outputs for that user's `query` examples and appends `{id, output}` records to `self.pred_all` (lines 204–212).
3. After each user, the uploaded v2 patch appends that user's predictions to `predictions.partial.jsonl`; after the loop it writes the consolidated `predictions.json` (lines 246–257). The partial JSONL and resume helpers are patch additions, not part of the pristine upstream flow.

## Q1. In `process_user`, what is reloaded for each user, and what is frozen?

`Trainer.__init__()` calls `_init_model()` once (lines 41–55 and 64–75). That creates `self.base_model` using `AutoModelForCausalLM.from_pretrained()`. `process_user(index)` does **not** call `from_pretrained()` again. Instead, it calls:

```python
reft_model = pyreft.ReftModel.load(self.args.task_reft, self.base_model)
```

This loads the Stage-1 ReFT checkpoint/intervention state for the current user's adaptation while reusing the already-loaded base-model object (`stage2_train.py`, `process_user`, lines 190–197). The same Stage-1 checkpoint is the initialization point for each user's local adaptation; the script does not load a previously personalized checkpoint for each user.

The method then calls `enable_local_update()` and `freeze_global_params()` on each `GlobalLocalUnOrthIterativeLoreftIntervention` (lines 192–195). In `reft_module.py`, `freeze_global_params()` sets `requires_grad=False` for every parameter under `global_param` (lines 208–211). `enable_local_update()` sets `update_local=True` (lines 213–214). Therefore, **the global intervention is explicitly frozen and the local branch is enabled for per-user fine-tuning**.

Important precision about the base LLM: these three training files do not themselves show an explicit `self.base_model.requires_grad_(False)` call. The expected freezing of the base-model weights is delegated to the `pyreft` ReFT model/trainer implementation. Do not claim that this is explicitly done by `process_user()`; verify it in the installed `pyreft` implementation or inspect `requires_grad` on `self.base_model.named_parameters()` immediately before `trainer.train()`. The source does explicitly freeze the intervention's global branch.

After training and generation, the code deletes `trainer`, `train_dataset`, and `reft_model` and empties the CUDA cache (lines 214–217). It does not delete `self.base_model`, which remains owned by the `Trainer` and is reused for the next user.

## Q2. Where do the collective and local interventions live, and how are they combined?

Both components live inside one custom composite class: `GlobalLocalUnOrthIterativeLoreftIntervention` (`lib/reft_module.py`, lines 76–139). For each selected layer, Stage 1 creates an instance of this class (see `stage1_train.py`, lines 78–101).

The class contains:

- `global_param`, a `ModuleDict` with a low-rank `linear` map and an orthogonally parametrized `rotate` layer (lines 96–100, 110).
- `local_param`, another `ModuleDict` with its own low-rank `linear` map and `rotate` layer (lines 103–107, 111).
- `alpha`, a two-element trainable `Parameter` (line 113).

In `forward()` (lines 118–139), the global path is applied first. It computes the difference between the low-rank transformed representation and its rotated projection, maps that difference back to the hidden dimension using the transpose of the rotation matrix, scales it by `alpha[0]` when alpha scaling is enabled, and adds it residually to the input. If `update_local` is true, the local path is then applied to this **already globally transformed output**: it computes its own transformed-minus-rotated difference, maps it back, scales it by `alpha[1]`, and adds it residually. Thus the implementation is sequential: base representation → global residual intervention → local residual intervention.

The Stage-2 `process_user()` call enables the local path and freezes the global parameters. The module's `load_state_dict()` restores both global and local state from the Stage-1 intervention checkpoint (lines 159–206). In the supplied Stage-1 script, `update_local` defaults to `1` (argument parser, lines 38–43) and the recorded run passed `--update_local 1`; therefore the local branch is active in that Stage-1 configuration too. This is worth documenting rather than simplifying the implementation to “Stage 1 only contains global parameters.”

## Q3. What does `group_by_length=True` do, and could it make seeds differ?

Both scripts pass `group_by_length=True` to Hugging Face `TrainingArguments` (`stage1_train.py`, line 119; `stage2_train.py`, line 93). Length grouping batches examples with similar sequence lengths together. This generally reduces padding within a batch, which avoids wasting GPU memory and compute on padding tokens.

It can affect the optimization trajectory because changing batch composition or batch order changes which examples contribute to each gradient update. Different random seeds can lead to different shuffled/grouped batches and therefore different training trajectories. With the same seed, data order, dataset contents, Transformers/Datasets versions, hardware, and deterministic-kernel behavior held fixed, the sampler should be reproducible to the extent supported by the training stack; `group_by_length=True` does **not** automatically make every run nondeterministic. However, merely reusing the same seed does not guarantee bit-identical results across different software versions, hardware, worker counts, or data ordering.

Seed handling visible in the supplied files: Stage 1 imports `transformers.set_seed` and calls it in `main()` (lines 15 and 194–196). Stage 2 defines a helper that seeds Python, NumPy, Torch, and CUDA and sets cuDNN deterministic/benchmark flags (lines 26–32); `main()` calls it before constructing the trainer (lines 281–285). These details help, but do not by themselves guarantee cross-environment bitwise reproducibility.

## Q4. Resolving `786,630` vs. `786,624`

The six-parameter difference is explained by the two-element `alpha` parameter in every composite intervention module.

For one intervention module with `d=2048`, global rank `r_g=32`, and local rank `r_l=32`:

| Component | Parameter count | Why |
|---|---:|---|
| Global linear | `d*r_g + r_g = 65,568` | `nn.Linear(d, r_g)` has a weight matrix and bias |
| Global rotation | `d*r_g = 65,536` | `LowRankRotateLayer(d, r_g)` |
| **Global subtotal** | **131,104** | `2*d*r_g + r_g` |
| Local linear | `d*r_l + r_l = 65,568` | `nn.Linear(d, r_l)` |
| Local rotation | `d*r_l = 65,536` | `LowRankRotateLayer(d, r_l)` |
| **Local subtotal** | **131,104** | `2*d*r_l + r_l` |
| `alpha` | **2** | `torch.nn.Parameter(torch.ones(2))` |
| **One composite module** | **262,210** | Global + local + alpha |

There are three composite modules for layers `7;9;11` when `share_weights=True`. Therefore:

```text
3 * (131,104 global + 131,104 local + 2 alpha)
= 3 * 262,210
= 786,630 trainable parameters
```

The earlier `786,624` calculation counted six low-rank branches (`3 layers × 2 branches`) but omitted the two `alpha` entries in each of the three composite modules:

```text
786,630 - 786,624 = 3 modules * 2 alpha values = 6
```

The `alpha` parameter is declared with `requires_grad=True` (`reft_module.py`, line 113), so it is included in a trainable-parameter count. However, the user's run used `use_alpha=0` (Stage-1 parser default is also `0`); in that case `forward()` uses a tensor of ones instead of `self.alpha` (line 127). The stored `alpha` entries are therefore counted as trainable parameters but are not used in the forward computation and should not receive gradients in that configuration. This distinction explains the reported count without implying that six additional parameters materially affect the learned intervention.

## Verification items before treating this as the final upstream walkthrough

1. Re-extract the pristine files from the pinned clone using `git show a3fbd8b:<path>` and compare them with the uploaded files. The uploaded files contain patch markers, so line references above refer to those uploaded snapshots.
2. Inspect the `pyreft` implementation or print base-model `requires_grad` flags during Stage 2 to verify the base LLM is frozen by the framework.
3. Confirm the actual run arguments included `share_weights=True`, `update_local=1`, and `use_alpha=0`; the parameter arithmetic assumes three composite modules with ranks 32/32.
4. Keep the Stage-2 resumable JSONL behavior documented as a local patch feature, not as original upstream PerFit functionality.
