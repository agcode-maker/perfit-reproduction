"""Real pyreft + tiny random Llama on CPU: checks the patched stage-2 `_fresh_reft` builds what the ablation needs.
Run: PYTHONPATH=<patched PerFit dir> PERFIT_PARAM_DTYPE=float32 PERFIT_DTYPE=float32 python3 -I tests/test_fresh_reft_real.py"""
import os, sys, importlib.util, types
from types import SimpleNamespace
import torch, pyreft
from transformers import LlamaConfig, LlamaForCausalLM

D = os.environ["PERFIT_DIR"]; sys.path.insert(0, D)
spec = importlib.util.spec_from_file_location("stage2_patched", os.path.join(D, "train", "stage2_train.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

torch.manual_seed(0)
cfg = LlamaConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4, vocab_size=300)
base = LlamaForCausalLM(cfg).eval()
for p in base.parameters(): p.requires_grad = False
before = {k: v.clone() for k, v in base.state_dict().items()}

t = mod.Trainer.__new__(mod.Trainer)
t.args = SimpleNamespace(seed=42); t.base_model = base; t.intervene_layer = [1, 2]

ids = torch.randint(0, 300, (1, 12))
ref = base(input_ids=ids).logits
for rank in (32, 64):
    rm = t._fresh_reft(rank, index=0)
    ivs = list(rm.interventions.values())
    assert len(ivs) == 2, len(ivs)
    assert all(i.__class__.__name__ == "GlobalLocalUnOrthIterativeLoreftIntervention" for i in ivs)
    assert all(i.update_local is False and i.low_rank_dimension == rank for i in ivs)
    gw = ivs[0].global_param["linear"].weight
    assert gw.shape == (rank, 128) and gw.requires_grad, gw.shape
    # forward through the intervention at the last token: logits must differ from the base model, and gradients must flow
    out = rm({"input_ids": ids}, unit_locations={"sources->base": (None, [[[11]], [[11]]])},
             labels=None)
    logits = out[0][1].logits if isinstance(out[0], tuple) else out[1].logits
    assert logits.shape == ref.shape
    assert not torch.allclose(logits[:, 11], ref[:, 11], atol=1e-6), "intervention had no effect"
    assert torch.allclose(logits[:, :11], ref[:, :11], atol=1e-5), "earlier positions must be untouched"
    logits[:, 11].sum().backward()
    assert gw.grad is not None and gw.grad.abs().sum() > 0
    n_train = sum(p.numel() for p in rm.parameters() if p.requires_grad)
    print(f"rank {rank}: ok, trainable params {n_train}, {len(ivs)} interventions")
    del rm
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items()), "base weights changed"

# same (seed, index) -> same init; different index -> different init
a = t._fresh_reft(32, 0); wa = list(a.interventions.values())[0].global_param["linear"].weight.clone(); del a
b = t._fresh_reft(32, 0); wb = list(b.interventions.values())[0].global_param["linear"].weight.clone(); del b
c = t._fresh_reft(32, 1); wc = list(c.interventions.values())[0].global_param["linear"].weight.clone(); del c
assert torch.equal(wa, wb) and not torch.equal(wa, wc)
print("REAL PYREFT TEST PASSED")
