"""Evaluation harness for PerFit reproductions (classification tasks: movie_tagging, news_categorize).

What it adds over the authors' evaluator:
  * accuracy and macro-F1 that match the upstream definitions exactly (tested against it)
  * invalid-output rate and the majority-class baseline on the FULL test set
  * 95% bootstrap confidence intervals that resample USERS (queries from one user are correlated)
  * paired bootstrap for "run A minus run B" (e.g. PerFit vs LoRA-C, seed 42 vs seed 43)

CLI:  python -m src.eval_harness --task movie_tagging --preds predictions.json [--preds2 other.json]
"""
import argparse, json
from pathlib import Path
import numpy as np

LABELS = {
    "movie_tagging": ['sci-fi', 'based on a book', 'comedy', 'action', 'twist ending', 'dystopia',
                      'dark comedy', 'classic', 'psychology', 'fantasy', 'romance',
                      'thought-provoking', 'social commentary', 'violence', 'true story'],
    "news_categorize": ['food & drink', 'sports', 'education', 'parents', 'religion', 'travel',
                        'business', 'crime', 'science & technology', 'culture & arts',
                        'entertainment', 'politics', 'women', 'style & beauty', 'healthy living'],
}

def _metrics(correct, n, tp, fp, fn):
    """From summed counts. Macro-F1 averages over ALL labels; a label with no support and no
    predictions scores 0, exactly like sklearn's f1_score(labels=..., average='macro')."""
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return correct / np.maximum(n, 1), f1.mean(axis=-1)

class ClassificationEvaluator:
    def __init__(self, perfit_dir, task, data_name="user_top_100_history"):
        self.labels, self.k = LABELS[task], len(LABELS[task])
        d = Path(perfit_dir) / "data" / task
        users = json.load(open(d / f"{data_name}.json"))
        gold = {g["id"]: g["output"] for g in json.load(open(d / f"{data_name}_label.json"))["golds"]}
        self.query_ids = [[q["id"] for q in u["query"]] for u in users]
        self.gold = [np.array([self._idx(gold[i]) for i in ids]) for ids in self.query_ids]
        self.n_users = len(users)

    def _idx(self, text):
        t = str(text).strip()
        return self.labels.index(t) if t in self.labels else -1   # same rule as upstream

    def counts(self, preds, allow_partial=False):
        """preds: {query_id: output string}. Returns per-user count arrays."""
        U, K = self.n_users, self.k
        c = dict(n=np.zeros(U), correct=np.zeros(U), invalid=np.zeros(U),
                 tp=np.zeros((U, K)), fp=np.zeros((U, K)), fn=np.zeros((U, K)))
        for u, ids in enumerate(self.query_ids):
            keep = [j for j, i in enumerate(ids) if i in preds]
            if len(keep) != len(ids) and not allow_partial:
                missing = [i for i in ids if i not in preds][:3]
                raise ValueError(f"missing predictions (e.g. {missing}); pass allow_partial=True for partial runs")
            if not keep:
                continue
            g = self.gold[u][keep]
            p = np.array([self._idx(preds[ids[j]]) for j in keep])
            c["n"][u], c["correct"][u], c["invalid"][u] = len(g), (g == p).sum(), (p == -1).sum()
            for lab in range(K):
                c["tp"][u, lab] = ((g == lab) & (p == lab)).sum()
                c["fp"][u, lab] = ((p == lab) & (g != lab)).sum()
                c["fn"][u, lab] = ((g == lab) & (p != lab)).sum()
        return c

    def evaluate(self, preds, allow_partial=False):
        c = self.counts(preds, allow_partial)
        acc, f1 = _metrics(c["correct"].sum(), c["n"].sum(), c["tp"].sum(0), c["fp"].sum(0), c["fn"].sum(0))
        return dict(accuracy=float(acc), macro_f1=float(f1), invalid_rate=float(c["invalid"].sum() / c["n"].sum()),
                    n_queries=int(c["n"].sum()), n_users=int((c["n"] > 0).sum()))

    def _boot(self, c, idx):
        s = lambda a: a[idx].sum(axis=1)
        return _metrics(s(c["correct"]), s(c["n"]), s(c["tp"]), s(c["fp"]), s(c["fn"]))

    def bootstrap(self, preds, B=2000, seed=0, allow_partial=False):
        c = self.counts(preds, allow_partial)
        idx = np.random.default_rng(seed).integers(0, self.n_users, size=(B, self.n_users))
        acc, f1 = self._boot(c, idx)
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        return dict(self.evaluate(preds, allow_partial), accuracy_ci95=ci(acc), macro_f1_ci95=ci(f1))

    def paired_diff(self, preds_a, preds_b, B=2000, seed=0):
        """A minus B, resampling the SAME users for both. If the CI excludes 0 the gap is not user-sampling noise."""
        ca, cb = self.counts(preds_a), self.counts(preds_b)
        idx = np.random.default_rng(seed).integers(0, self.n_users, size=(B, self.n_users))
        (aa, fa), (ab, fb) = self._boot(ca, idx), self._boot(cb, idx)
        ea, eb = self.evaluate(preds_a), self.evaluate(preds_b)       # observed values on the full test set
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        # point estimate = observed difference (NOT the mean of the bootstrap replicates, which is slightly biased)
        return dict(accuracy_diff=ea["accuracy"] - eb["accuracy"], accuracy_diff_ci95=ci(aa - ab),
                    macro_f1_diff=ea["macro_f1"] - eb["macro_f1"], macro_f1_diff_ci95=ci(fa - fb))

    def majority_baseline(self):
        g = np.concatenate(self.gold); lab = np.bincount(g[g >= 0], minlength=self.k).argmax()
        return dict(label=self.labels[lab], accuracy=float((g == lab).mean()))

def _load_preds(path):
    return {p["id"]: p["output"] for p in json.load(open(path))["golds"]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="movie_tagging"); ap.add_argument("--perfit-dir", default="third_party/PerFit")
    ap.add_argument("--preds", required=True); ap.add_argument("--preds2"); ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    ev = ClassificationEvaluator(a.perfit_dir, a.task)
    r = ev.bootstrap(_load_preds(a.preds), allow_partial=a.partial)
    print(f"majority baseline (full test set): {ev.majority_baseline()}")
    print(f"accuracy {r['accuracy']:.4f}  95% CI {r['accuracy_ci95'][0]:.4f}-{r['accuracy_ci95'][1]:.4f}")
    print(f"macro-F1 {r['macro_f1']:.4f}  95% CI {r['macro_f1_ci95'][0]:.4f}-{r['macro_f1_ci95'][1]:.4f}")
    print(f"invalid-output rate {r['invalid_rate']:.4f}   ({r['n_queries']} queries, {r['n_users']} users)")
    if a.preds2:
        print("paired difference (preds minus preds2):", ev.paired_diff(_load_preds(a.preds), _load_preds(a.preds2)))

if __name__ == "__main__":
    main()
