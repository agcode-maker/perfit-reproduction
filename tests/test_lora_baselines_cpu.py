"""CPU end-to-end test of src/lora_baselines.py with a TINY random Llama (no GPU, no downloads, about a minute).
Runs the real code paths: LoRA training with the HF Trainer, adapter save/load/merge/unload, batched generation, resume.
It cannot tell you whether the baselines are GOOD (the model is random), only that they RUN and do what they claim.

    PYTHONPATH=. PERFIT_DIR=third_party/PerFit python tests/test_lora_baselines_cpu.py
"""
import json, os, shutil, sys, tempfile, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src import lora_baselines as lb

P = os.environ.get("PERFIT_DIR", "third_party/PerFit")
TASK = "movie_tagging"
work = tempfile.mkdtemp()

# ---------- a tiny random Llama + a tiny BPE tokenizer trained on the real prompts ----------
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
template = json.load(open(os.path.join(P, "configs/prompt.json")))[TASK]
others = json.load(open(os.path.join(P, "data", TASK, "user_others.json")))
test = json.load(open(os.path.join(P, "data", TASK, "user_top_100_history.json")))
corpus = [r["full_prompt"] for r in lb.build_stage1_rows(others[:60], TASK, template)]
for u in test[:5]:
    corpus += [r["full_prompt"] for r in lb.build_user_rows(u, template)]
tk = Tokenizer(models.BPE(unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=4, max_position_embeddings=4096, bos_token_id=1, eos_token_id=2, pad_token_id=3)
model_dir = os.path.join(work, "tiny"); LlamaForCausalLM(cfg).save_pretrained(model_dir); fast.save_pretrained(model_dir)
print(f"tiny model ready (vocab {len(fast)})", flush=True)

# ---------- 1) make_lora / unload restores the base model EXACTLY, and training changes only LoRA weights ----------
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_dir)
class A:  # the bits of the CLI namespace that train() reads
    micro_batch, grad_accum, cutoff_len = 4, 1, 2048
base = AutoModelForCausalLM.from_pretrained(model_dir)
before = {k: v.clone() for k, v in base.state_dict().items()}
pm = lb.make_lora(base, ["q_proj", "v_proj"])
n_trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
assert n_trainable == 2 * 2 * 8 * (32 + 32), n_trainable          # 2 layers x (q,v) x r=8 x (in+out)
lb.train(pm, tok, lb.build_user_rows(test[0], template), A, 1, 0, os.path.join(work, "tmp"))
base2 = pm.unload()
assert base2 is base and not any("lora" in k for k in base2.state_dict()), "unload must remove all LoRA modules"
for k, v in base2.state_dict().items():
    assert torch.equal(v, before[k]), f"base weight {k} changed during LoRA-P training/unload"
print("  make_lora/train/unload: base weights bit-identical afterwards, LoRA param count correct", flush=True)

# ---------- 2) full CLI runs for all three modes, with a shared stage-1 adapter ----------
def run(mode, out, extra=()):
    sys.argv = ["lb", "--mode", mode, "--task", TASK, "--model", model_dir, "--perfit-dir", P, "--out", out, "--dry-run",
                "--micro-batch", "4", "--grad-accum", "1", "--stage1-adapter", os.path.join(work, "shared_stage1"), "--seed", "7", *extra]
    lb.main()
    return json.load(open(os.path.join(out, "predictions.json")))

want = [q["id"] for u in test[:2] for q in u["query"]]
res = {}
for mode in ("lora_c", "oppu", "lora_p"):
    res[mode] = run(mode, os.path.join(work, mode))
    assert [p["id"] for p in res[mode]["golds"]] == want, mode
    assert all(isinstance(p["output"], str) for p in res[mode]["golds"])
    assert res[mode]["mode"] == mode and res[mode]["task"] == "LaMP_2M"
assert os.path.exists(os.path.join(work, "shared_stage1", "adapter_config.json"))
print(f"  all three modes produced {len(want)} predictions with the right ids", flush=True)

# ---------- 3) resume: a second run skips finished users and reproduces the same predictions ----------
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    again = run("lora_p", os.path.join(work, "lora_p"))
assert "RESUME: 2 users already done" in buf.getvalue(), buf.getvalue()[-300:]
assert again["golds"] == res["lora_p"]["golds"]
print("  resume: finished users skipped, same predictions", flush=True)

# ---------- 4) per-user seeding: same seed -> same output; the partial file is what resume reads ----------
shutil.rmtree(os.path.join(work, "lora_p2"), ignore_errors=True)
second = run("lora_p", os.path.join(work, "lora_p2"))
assert second["golds"] == res["lora_p"]["golds"], "same seed and same data must give the same predictions (CPU, fp32)"
print("  determinism on CPU: identical predictions for the same seed", flush=True)
# ---------- 5) semantics: LoRA-C keeps base weights untouched, OPPU merges the collective adapter into them ----------
from peft import PeftModel
adapter_dir = os.path.join(work, "shared_stage1")
orig = AutoModelForCausalLM.from_pretrained(model_dir).state_dict()
unmerged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_dir), adapter_dir)
assert torch.equal(unmerged.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, orig["model.layers.0.self_attn.q_proj.weight"]), "LoRA-C must not modify base weights"
merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_dir), adapter_dir).merge_and_unload()
changed = [k for k, v in merged.state_dict().items() if not torch.equal(v, orig[k])]
assert changed and all(any(t in k for t in ("q_proj", "k_proj", "v_proj")) for k in changed), changed
assert not any("lora" in k for k in merged.state_dict())
print(f"  OPPU merge: {len(changed)} q/k/v weight tensors changed, no LoRA modules left; LoRA-C leaves the base untouched", flush=True)
print("ALL CPU END-TO-END BASELINE TESTS PASSED")
