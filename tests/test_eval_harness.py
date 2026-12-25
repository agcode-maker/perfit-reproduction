"""Run from the repo root after scripts/setup_perfit.sh:  python tests/test_eval_harness.py
Checks the harness against the authors' own evaluator on random predictions (including invalid ones)."""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval_harness import ClassificationEvaluator, LABELS

PERFIT = os.environ.get("PERFIT_DIR", "third_party/PerFit")
TASK = "movie_tagging"
ev = ClassificationEvaluator(PERFIT, TASK)
gold = {g["id"]: g["output"] for g in json.load(open(f"{PERFIT}/data/{TASK}/user_top_100_history_label.json"))["golds"]}
rng = np.random.default_rng(0)
labels = LABELS[TASK]

def random_preds(p_correct=0.5, p_invalid=0.05):
    out = {}
    for i, g in gold.items():
        r = rng.random()
        out[i] = "garbage output" if r < p_invalid else (g if r < p_invalid + p_correct else labels[rng.integers(15)])
    return out

# 1) perfect and always-majority predictions
perfect = {i: g for i, g in gold.items()}
assert ev.evaluate(perfect)["accuracy"] == 1.0 and ev.evaluate(perfect)["invalid_rate"] == 0.0
maj = ev.majority_baseline()
r = ev.evaluate({i: maj["label"] for i in gold})
assert abs(r["accuracy"] - maj["accuracy"]) < 1e-12, (r, maj)

# 2) matches the authors' evaluator exactly (accuracy and macro-F1), invalid outputs included
p = random_preds()
mine = ev.evaluate(p)
from sklearn.metrics import accuracy_score, f1_score          # the authors' metrics wrap sklearn
ids = list(gold)
yt = [ev._idx(gold[i]) for i in ids]; yp = [ev._idx(p[i]) for i in ids]
assert abs(mine["accuracy"] - accuracy_score(yt, yp)) < 1e-12
assert abs(mine["macro_f1"] - f1_score(yt, yp, labels=list(range(15)), average="macro", zero_division=0)) < 1e-12
try:
    import evaluate  # noqa: F401
    have_upstream = True
except ImportError:
    have_upstream = False
if have_upstream:
    cwd = os.getcwd(); perfit_abs = os.path.abspath(PERFIT)
    gold_file = os.path.join(perfit_abs, "data", TASK, "user_top_100_history_label.json")
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"task": "LaMP_2M", "golds": [{"id": i, "output": o} for i, o in p.items()]}, tmp); tmp.close()
    os.chdir(perfit_abs); sys.path.insert(0, os.path.join(perfit_abs, "eval"))
    try:
        from evaluation import LaMPEvaluation
        theirs = LaMPEvaluation(single_gold_json_file_addr=gold_file).evaluate_task(tmp.name, "LaMP_2M")
    finally:
        os.chdir(cwd)
    assert abs(mine["accuracy"] - theirs["accuracy"]) < 1e-9 and abs(mine["macro_f1"] - theirs["f1"]) < 1e-9, (mine, theirs)
    print("matches the authors' evaluator:", {k: round(v, 4) for k, v in theirs.items()})
else:
    print("note: `evaluate` not installed, compared against sklearn only")

# 3) bootstrap behaves: CI contains the point estimate, paired diff of identical runs is exactly 0
b = ev.bootstrap(p, B=500)
assert b["accuracy_ci95"][0] <= b["accuracy"] <= b["accuracy_ci95"][1]
assert b["macro_f1_ci95"][0] <= b["macro_f1"] <= b["macro_f1_ci95"][1]
d = ev.paired_diff(p, p, B=300)
assert d["accuracy_diff"] == 0 and d["accuracy_diff_ci95"] == [0.0, 0.0]
better = random_preds(p_correct=0.7, p_invalid=0.0)
d2 = ev.paired_diff(better, p, B=300)
obs = ev.evaluate(better)["accuracy"] - ev.evaluate(p)["accuracy"]
assert abs(d2["accuracy_diff"] - obs) < 1e-12, "paired_diff must report the observed difference"
assert d2["accuracy_diff_ci95"][0] > 0, d2     # a much better run is clearly better

# 4) partial predictions are refused unless asked for
few = dict(list(p.items())[:200])
try:
    ev.evaluate(few); raise AssertionError("should have refused partial predictions")
except ValueError:
    pass
assert ev.evaluate(few, allow_partial=True)["n_queries"] == 200
print("ALL EVAL HARNESS TESTS PASSED", {k: round(v, 4) if isinstance(v, float) else v for k, v in mine.items()})
