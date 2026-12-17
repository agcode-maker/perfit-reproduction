"""Evaluate partial predictions: filters golds to the ids actually predicted (the repo's
evaluator asserts that every gold id is present, which fails for a few-user pilot)."""
import json, sys, os, tempfile
repo, gold_path, pred_path, task_id = sys.argv[1:5]
sys.path.insert(0, os.path.join(repo, "eval"))
from evaluation import LaMPEvaluation
golds = json.load(open(gold_path)); preds = json.load(open(pred_path))
ids = {x["id"] for x in preds["golds"]}
golds["golds"] = [g for g in golds["golds"] if g["id"] in ids]
tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(golds, tmp); tmp.close()
print(f"evaluating {len(ids)} predictions ->", LaMPEvaluation(single_gold_json_file_addr=tmp.name).evaluate_task(pred_path, task_id))
