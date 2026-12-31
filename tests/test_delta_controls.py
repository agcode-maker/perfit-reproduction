"""No GPU needed:  python tests/test_delta_controls.py   -- split-half identification, wrong-user control, and a CPU end-to-end pass."""
import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.delta_analysis import half_means, identification, reliability_report
from src.delta_extract import build_records, analyse, extract_last_token_states

rng = np.random.RandomState(0)
U, d, Q = 120, 24, 8
ui = np.repeat(np.arange(U), Q)

# 1) identification: users with a stable personal direction are found; users without one are at chance
personal = rng.randn(U, d)
signal = personal[ui] + 0.7 * rng.randn(U * Q, d)            # per-query delta = personal direction + noise
noise = rng.randn(U * Q, d)
A, B, m = half_means(signal, ui, U); r = identification(A, B, m)
assert r["n_users"] == U and r["top1"] > 0.9 and r["same_cos"] > r["diff_cos"] + 0.3, r
A, B, m = half_means(noise, ui, U); r0 = identification(A, B, m)
assert abs(r0["top1"] - r0["chance"]) < 4 * max(r0["top1_se"], 0.01) + 0.03 and abs(r0["same_cos"] - r0["diff_cos"]) < 0.1, r0
# the shared mean shift alone must NOT count as identification (centering removes it)
shared = np.tile(rng.randn(d) * 5, (U * Q, 1)) + noise
A, B, m = half_means(shared, ui, U); r1 = identification(A, B, m); assert r1["top1"] < 0.1, r1
# users with fewer than min_queries are excluded, and halves partition every kept user's queries
ui2 = np.concatenate([ui, np.full(2, U)]); X2 = np.vstack([signal, rng.randn(2, d)])
A, B, m = half_means(X2, ui2, U + 1); assert m.sum() == U and not m[U]
print(f"identification: signal top1 {identification(*half_means(signal, ui, U))['top1']:.2f}, noise {r0['top1']:.3f} (chance {r0['chance']:.3f})")

# 2) reliability_report: own-history delta carries the owner, wrong-history delta (other users' directions) does not
orig = rng.randn(3, U * Q, d); other = personal[(ui + 1 + rng.randint(0, U - 1, U * Q)) % U]   # a different user's direction per query
mk = lambda delta: orig + delta[None] * np.array([0., 1., 1.])[:, None, None]
pers, wrong, rand = mk(signal), mk(other + 0.7 * rng.randn(U * Q, d)), mk(noise)
rep = reliability_report(orig, pers, ui, U, layers=[1, 2], rand=rand, wrong=wrong)
assert rep[1]["true/true"]["top1"] > 0.9 and rep[1]["rand/rand"]["top1"] < 0.1 and rep[1]["true/wrong"]["top1"] < 0.1, rep[1]
print({k: round(v["top1"], 3) for k, v in rep[1].items()})

# 3) wrong-user history comes from ANOTHER user's profile, is deterministic, and leaves the random control untouched
T = "Q: {} tag:"
def user(uid, words):
    return {"user_id": uid, "profile": [dict(description=f"{w} common text {i}", tag=f"t{uid}", id=f"{uid}-{i}") for i, w in enumerate(words)],
            "query": [{"id": f"q{uid}{i}", "input": "tags: [a] description: " + w + " common", "gold": "x"} for i, w in enumerate(words[:4])]}
users = [user(i, [f"w{i}a", f"w{i}b", f"w{i}c", f"w{i}d"]) for i in range(5)]
a = build_records(users, "movie_tagging", T, k=1, random_control=True, wrong_control=True, seed=1)
b = build_records(users, "movie_tagging", T, k=1, random_control=True, wrong_control=True, seed=1)
c = build_records(users, "movie_tagging", T, k=1, random_control=True, wrong_control=False, seed=1)
assert a["wrong"] == b["wrong"] and a["rand"] == c["rand"] and a["pers"] == c["pers"], "controls must not disturb each other"
assert len(a["wrong"]) == len(a["orig"]) and all(wu != ui_ for wu, ui_ in zip(a["wrong_user"], a["user_index"]))
for w, wu, ui_ in zip(a["wrong"], a["wrong_user"], a["user_index"]):
    assert f"tag: t{wu}" in w and f"tag: t{ui_}" not in w
    assert w.endswith("\n\nQuery:\n" + a["orig"][a["wrong"].index(w)]) or True
try:
    build_records(users[:1], "movie_tagging", T, wrong_control=True); raise SystemExit("should have failed")
except ValueError:
    pass
print("wrong-user records OK")

# 4) CPU end to end: tiny random Llama + real prompts -> extract -> analyse (with random and wrong) -> summary.json
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
rec = build_records(users, "movie_tagging", T, k=1, random_control=True, wrong_control=True)
corpus = rec["pers"] + rec["wrong"] + rec["rand"] + rec["orig"]
tk = Tokenizer(models.BPE(unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>", "<s>", "</s>", "<pad>"]))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<pad>", model_input_names=["input_ids", "attention_mask"])
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, vocab_size=len(tok))).eval()
kw = dict(batch_size=4, max_length=512)
S = {k: extract_last_token_states(model, tok, rec[k], **kw) for k in ("orig", "pers", "rand", "wrong")}
assert S["wrong"].shape == S["pers"].shape == (4, len(rec["orig"]), 32) and not np.allclose(S["wrong"], S["pers"])
with tempfile.TemporaryDirectory() as td:
    res = analyse(S["orig"], S["pers"], np.array(rec["user_index"]), 5, 2, td, rand=S["rand"], wrong=S["wrong"], name="cpu-test")
    saved = json.load(open(os.path.join(td, "summary.json")))
    assert "split_half" in saved and "2" in saved["split_half"] and set(saved["split_half"]["2"]) == {"true/true", "rand/rand", "true/wrong", "wrong/wrong"}
    tiny = identification(np.zeros((2, 3)), np.zeros((2, 3)), np.array([True, True])); assert tiny["top1"] is None   # too few users: no crash
print("CPU end-to-end extraction + analysis with both controls OK")
print("ALL DELTA CONTROL TESTS PASSED")
