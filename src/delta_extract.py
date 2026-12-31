"""Model-facing half of the delta-vector analysis (paper Sec. 3.1 and Appendix B.1, B.3, B.5).

Pipeline for one task (classification tasks: movie_tagging, news_categorize):
  1. for every stage-1 user and every query: build the ORIGINAL prompt (exactly the upstream template) and the
     PERSONALIZED prompt = BM25-retrieved history item(s) + the original prompt (decision #7: k=1, #9: template, no leakage)
  2. run the model once per prompt and keep the residual state of the LAST real token at every layer
  3. average per user -> m_i (original), n_i (personalized); delta-vector v_i = n_i - m_i       (src/delta_analysis.py)
  4. SVD per layer: effective rank (centered and uncentered), energy of the mean, plots; optional random-prefix control

Run (Colab, after scripts/setup_perfit.sh):
  python -m src.delta_extract --task movie_tagging --model meta-llama/Llama-3.2-1B --out results/delta/movie_1b_k1 \
         --main-layer 8 --limit-users 20 --self-test           # smoke test first, then drop --limit-users
"""
import argparse, json, random, re, time
from pathlib import Path
import numpy as np

TASKS = {
    "movie_tagging":   dict(marker="] description: ", text="description", label="tag",      names=("description", "tag")),
    "news_categorize": dict(marker="] article: ",     text="text",        label="category", names=("article", "category")),
}

# ------------------------------------------------------------------ prompts (pure python, unit-tested)
def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())

def _truncate_words(text, n):
    """Return the text UNCHANGED unless it has more than n words (so short prompts stay byte-identical to upstream)."""
    text = str(text); w = text.split()
    return text if len(w) <= n else " ".join(w[:n])

def load_users(perfit_dir, task, split="user_others"):
    return json.load(open(Path(perfit_dir) / "data" / task / f"{split}.json", encoding="utf-8"))

def load_template(perfit_dir, task):
    return json.load(open(Path(perfit_dir) / "configs" / "prompt.json", encoding="utf-8"))[task]["prompt"]   # string with one {}

def build_records(users, task, template, k=1, seed=0, hist_words=120, query_words=400, random_control=False, wrong_control=False):
    """One record per query. Returns dict of parallel lists: user_index, qid, orig, pers (and rand if requested).
    Anti-leakage (decision #9): a history item whose text equals the query text is never a retrieval candidate."""
    from rank_bm25 import BM25Okapi
    cfg = TASKS[task]; rng = random.Random(seed); wrng = random.Random(seed + 1)   # separate stream: wrong_control never changes the random control
    vocab = sorted({w for u in users for p in u["profile"] for w in str(p[cfg["text"]]).split()})
    out = dict(user_index=[], qid=[], orig=[], pers=[], hist_ids=[], n_hist_words=[], top_score=[])
    if random_control:
        out["rand"] = []
    if wrong_control:
        out["wrong"] = []; out["wrong_user"] = []
        if len(users) < 2:
            raise ValueError("wrong_control needs at least 2 users")
    for ui, u in enumerate(users):
        for q in u["query"]:
            m = q["input"].find(cfg["marker"])
            if m < 0:
                raise ValueError(f"marker {cfg['marker']!r} not found in query {q['id']}")
            qtext = _truncate_words(q["input"][m + len(cfg["marker"]):], query_words)
            orig = template.format(qtext)
            cands = [p for p in u["profile"] if str(p[cfg["text"]]).strip() != qtext.strip()]
            if not cands:
                raise ValueError(f"user {u.get('user_id', ui)}: no history candidates left for query {q['id']}")
            bm25 = BM25Okapi([_words(str(p[cfg["text"]])) or ["_"] for p in cands])
            scores = bm25.get_scores(_words(qtext) or ["_"])
            top = sorted(range(len(cands)), key=lambda i: (-scores[i], i))[:k]          # deterministic tie-break
            blocks = [f"{cfg['names'][0]}: {_truncate_words(cands[i][cfg['text']], hist_words)}. "
                      f"{cfg['names'][1]}: {cands[i][cfg['label']]}" for i in top]
            nw = sum(len(b.split()) for b in blocks)
            out["user_index"].append(ui); out["qid"].append(q["id"]); out["orig"].append(orig)
            out["pers"].append("Personalized Information:\n" + "\n".join(blocks) + "\n\nQuery:\n" + orig)
            out["hist_ids"].append([cands[i].get("id") for i in top]); out["n_hist_words"].append(nw)
            out["top_score"].append(float(scores[top[0]]))   # <= 0 means BM25 had no informative signal (tiny per-user corpus)
            if wrong_control:    # SAME retrieval recipe (BM25 top-k for this query) but from ANOTHER user's profile
                wu = wrng.choice([j for j in range(len(users)) if j != ui])
                wc = list(users[wu]["profile"])
                wb = BM25Okapi([_words(str(p[cfg["text"]])) or ["_"] for p in wc]); ws = wb.get_scores(_words(qtext) or ["_"])
                wtop = sorted(range(len(wc)), key=lambda i: (-ws[i], i))[:k]
                wblocks = [f"{cfg['names'][0]}: {_truncate_words(wc[i][cfg['text']], hist_words)}. "
                           f"{cfg['names'][1]}: {wc[i][cfg['label']]}" for i in wtop]
                out["wrong"].append("Personalized Information:\n" + "\n".join(wblocks) + "\n\nQuery:\n" + orig); out["wrong_user"].append(wu)
            if random_control:   # same number of words, random content (App. B.3)
                rnd = " ".join(rng.choice(vocab) for _ in range(nw))
                out["rand"].append("Personalized Information:\n" + rnd + "\n\nQuery:\n" + orig)
    return out

# ------------------------------------------------------------------ model part (needs torch + transformers)
def extract_last_token_states(model, tokenizer, prompts, batch_size=8, max_length=2048, layers=None, allow_truncation=False):
    """Residual-stream state of the last REAL token of every prompt, for hidden_states indices `layers`
    (default all: 0 = embedding output, l = output of transformer block l). Returns float32 (n_layers, N, d).
    Uses RIGHT padding and indexes the last non-pad token, so positions are identical to an unbatched forward pass."""
    import torch
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))     # length-sorted batches waste less padding
    out, truncated = None, 0
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                            max_length=max_length).to(model.device)
            lens = enc["attention_mask"].sum(1)
            truncated += int((lens == max_length).sum())
            # use the bare transformer (no LM head): same hidden states, avoids a (B, T, vocab) logits tensor.
            # NOTE: in HF Llama/Qwen the LAST entry (index L) is AFTER the final norm, so it is not a raw residual state.
            hs = getattr(model, "model", model)(**enc, output_hidden_states=True).hidden_states
            hs = hs if layers is None else [hs[l] for l in layers]
            rows = torch.arange(len(idx), device=lens.device)
            sel = torch.stack([h[rows, lens - 1] for h in hs]).float().cpu().numpy()      # (nl, B, d)
            if out is None:
                out = np.zeros((sel.shape[0], len(prompts), sel.shape[2]), dtype=np.float32)
            out[:, idx, :] = sel
    if truncated and not allow_truncation:
        raise RuntimeError(f"{truncated} prompts hit max_length={max_length} and were cut (the last token would be wrong). "
                           "Raise --max-length or shorten --query-words/--hist-words.")
    return out

def self_test(model, tokenizer, prompts, n=6, rel_tol=2e-2):
    """Batched extraction must equal one-prompt-at-a-time extraction (guards padding/indexing mistakes)."""
    sub = prompts[:n]
    batched = extract_last_token_states(model, tokenizer, sub, batch_size=n)
    single = np.concatenate([extract_last_token_states(model, tokenizer, [p], batch_size=1) for p in sub], axis=1)
    rel = float(max(np.linalg.norm(batched[l] - single[l], axis=1).max() / (np.linalg.norm(single[l], axis=1).mean() + 1e-9) for l in range(len(single))))
    print(f"self-test: max per-layer rel L2(batched - single) = {rel:.4g} (tolerance {rel_tol})")
    assert rel < rel_tol, "batched and single-prompt states disagree: padding or indexing bug"

# ------------------------------------------------------------------ analysis + plots
def analyse(orig, pers, user_index, n_users, main_layer, out_dir, rand=None, name="", wrong=None, seed=0):
    from src.delta_analysis import delta_vectors, summarize, effective_rank, pc_stats, random_control
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    L = orig.shape[0] - 1
    deltas = np.stack([delta_vectors(orig[l], pers[l], user_index, n_users) for l in range(L + 1)]).astype(np.float32)
    layerwise = {l: summarize(deltas[l]) for l in range(1, L + 1)}
    result = {"name": name, "n_users": n_users, "n_queries": int(orig.shape[1]), "d": int(orig.shape[2]), "main_layer": main_layer,
              "main": layerwise[main_layer], "layerwise": layerwise}
    if rand is not None:
        d_rand = np.stack([delta_vectors(orig[l], rand[l], user_index, n_users) for l in range(L + 1)]).astype(np.float32)
        ctrl = random_control(deltas[main_layer], d_rand[main_layer])
        result["random_control"] = {k: np.asarray(v).tolist() for k, v in ctrl.items()}
        rs = summarize(d_rand[main_layer])          # full rank summary of the RANDOM-prefix deltas: the noise/generic baseline
        result["random_control_mean_energy_fraction"] = rs["mean_energy_fraction"]
        result["random_control_summary"] = rs       # compare its CENTERED ranks with result["main"]["centered"]
        result["random_control_layerwise"] = {l: summarize(d_rand[l]) for l in range(1, L + 1)}
    from src.delta_analysis import reliability_report
    rel_layers = sorted({main_layer} | {l for l in range(1, L + 1, max(1, L // 8))})
    result["split_half"] = reliability_report(orig, pers, user_index, n_users, rel_layers, seed=seed, rand=rand, wrong=wrong)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out_dir / "deltas.npz", deltas=deltas)          # big: keep on Drive, do NOT commit
    try:
        _plots(deltas, layerwise, main_layer, out_dir, result.get("random_control"))
    except ImportError:
        print("matplotlib not installed: skipped plots")
    return result

def _plots(deltas, layerwise, main_layer, out_dir, ctrl):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from src.delta_analysis import effective_rank, pc_stats
    D = deltas[main_layer]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for center, lab in ((False, "uncentered"), (True, "centered")):
        e = effective_rank(D, center=center)["cum_energy"][:40]; ax[0].plot(range(1, len(e) + 1), e, label=lab)
    ax[0].axhline(0.8, ls=":", c="gray"); ax[0].set(xlabel="components", ylabel="cumulative energy", title=f"layer {main_layer}: energy vs rank"); ax[0].legend()
    s = pc_stats(D, 2, center=False); c = s["coords"]
    ax[1].scatter(c[:, 0], c[:, 1], s=6, alpha=.5); ax[1].scatter(*c.mean(0), marker="*", s=200, c="gold", edgecolor="k")
    ax[1].set(xlabel="PC1 coordinate", ylabel="PC2 coordinate", title="users in the first two PCs (star = mean)")
    ls = sorted(layerwise)
    for thr, st in ((0.8, "-"), (0.9, "--")):
        ax[2].plot(ls, [layerwise[l]["uncentered"]["ranks"][thr] for l in ls], st, c="C0", label=f"uncentered {thr}")
        ax[2].plot(ls, [layerwise[l]["centered"]["ranks"][thr] for l in ls], st, c="C1", label=f"centered {thr}")
    ax[2].set(xlabel="layer", ylabel="effective rank", title="layer-wise rank (paper Fig. 15)"); ax[2].set_yscale("log"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(Path(out_dir) / "delta_analysis.png", dpi=130); plt.close()

# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="movie_tagging", choices=list(TASKS)); ap.add_argument("--model", required=True)
    ap.add_argument("--perfit-dir", default="third_party/PerFit"); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--main-layer", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--limit-users", type=int); ap.add_argument("--random-control", action="store_true")
    ap.add_argument("--wrong-control", action="store_true", help="extra pass: history taken from another user (see delta_analysis.reliability_report)")
    ap.add_argument("--self-test", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    users = load_users(a.perfit_dir, a.task)[: a.limit_users]
    rec = build_records(users, a.task, load_template(a.perfit_dir, a.task), k=a.k, seed=a.seed, random_control=a.random_control, wrong_control=a.wrong_control)
    print(f"{len(users)} users, {len(rec['orig'])} queries, mean history words {np.mean(rec['n_hist_words']):.1f}, "
          f"queries with no BM25 signal (top score <= 0): {np.mean(np.array(rec['top_score']) <= 0):.1%}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="cuda").eval()
    if a.self_test:
        self_test(model, tok, rec["pers"])
    t0 = time.time(); kw = dict(batch_size=a.batch_size, max_length=a.max_length)
    orig = extract_last_token_states(model, tok, rec["orig"], **kw); print(f"orig done {time.time()-t0:.0f}s", flush=True)
    pers = extract_last_token_states(model, tok, rec["pers"], **kw); print(f"pers done {time.time()-t0:.0f}s", flush=True)
    rand = extract_last_token_states(model, tok, rec["rand"], **kw) if a.random_control else None
    wrong = extract_last_token_states(model, tok, rec["wrong"], **kw) if a.wrong_control else None
    if wrong is not None: print(f"wrong done {time.time()-t0:.0f}s", flush=True)
    res = analyse(orig, pers, np.array(rec["user_index"]), len(users), a.main_layer, a.out, rand=rand, wrong=wrong, seed=a.seed,
                  name=f"{a.task}|{a.model}|k={a.k}")
    m = res["main"]
    print(f"\nlayer {a.main_layer}: mean-energy fraction {m['mean_energy_fraction']:.3f}")
    for kind in ("uncentered", "centered"):
        print(f"  {kind:10s} ranks {m[kind]['ranks']}  per-mille {{{', '.join(f'{k}: {v:.2f}' for k, v in m[kind]['permille'].items())}}}")
    sh = res["split_half"][a.main_layer]
    print(f"\nsplit-half identification at layer {a.main_layer} (top-1 accuracy, chance = 1/n):")
    for k, v in sh.items():
        if v["top1"] is None:
            print(f"  {k:12s} {v['note']}"); continue
        print(f"  {k:12s} n={v['n_users']}  top1 {v['top1']:.3f} (chance {v['chance']:.3f}, se {v['top1_se']:.3f})  same-cos {v['same_cos']:+.3f}  diff-cos {v['diff_cos']:+.3f}")
    print("saved to", a.out)

if __name__ == "__main__":
    main()
