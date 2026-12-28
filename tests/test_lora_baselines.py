"""No GPU needed:  PERFIT_DIR=third_party/PerFit python tests/test_lora_baselines.py
Checks that the baselines see EXACTLY the rows and prompts the authors' own code builds, that the loss masks the
prompt, and that the per-user loop resumes after a crash."""
import importlib.util, json, os, sys, tempfile
from unittest.mock import MagicMock
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import lora_baselines as lb

P = os.environ.get("PERFIT_DIR", "third_party/PerFit")
sys.path.insert(0, P)
for m in ("torch", "pyreft", "transformers", "datasets", "lib.reft_module"):   # heavy modules -> permissive stubs
    sys.modules[m] = MagicMock()
sys.modules["pyreft"].ReftDataset = object

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(P, path))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

s1, s2 = load("train/stage1_train.py", "up_stage1"), load("train/stage2_train.py", "up_stage2")
from lib.utils import extractors

for task in ("movie_tagging", "news_categorize"):
    template_all = json.load(open(os.path.join(P, "configs/prompt.json")))
    template = template_all[task]
    others = json.load(open(os.path.join(P, "data", task, "user_others.json")))[:40]
    test = json.load(open(os.path.join(P, "data", task, "user_top_100_history.json")))[:15]

    # 1) collective rows == upstream DataProcessor.process_train_data
    dp = s1.DataProcessor.__new__(s1.DataProcessor)
    dp.prompt_template, dp.task_name, dp.train_data, dp.extract_article = template_all, task, others, extractors[task]
    up_rows = dp.process_train_data()
    assert lb.build_stage1_rows(others, task, template) == up_rows and len(up_rows) > 0

    # 2) personal rows and test prompts == upstream Trainer.prepare_training_data / prepare_test_data
    tr = s2.Trainer.__new__(s2.Trainer)
    tr.prompt_template, tr.args, tr.extract_article = template_all, type("A", (), {"task_name": task})(), extractors[task]
    for u in test:
        assert lb.build_user_rows(u, template) == tr.prepare_training_data(u)
        assert lb.build_test(u, task, template) == tr.prepare_test_data(u)
    print(f"  {task}: rows and prompts identical to upstream ({len(up_rows)} collective rows, {len(test)} users checked)")

# 3) loss masking: prompt masked, answer + EOS trained on, cutoff respected
class FakeTok:
    eos_token = "#"
    def __call__(self, text, max_length=None, truncation=False):
        ids = [1] + [ord(c) for c in text]                  # 1 = BOS
        return {"input_ids": ids[:max_length] if truncation else ids}
row = {"prompt": "Q:", "full_prompt": "Q: comedy"}
t = lb.tokenize_row(row, FakeTok(), 2048)
n_prompt = len(FakeTok()("Q:")["input_ids"])
assert t["labels"][:n_prompt] == [-100] * n_prompt and t["labels"][n_prompt:] == t["input_ids"][n_prompt:]
assert t["input_ids"][-1] == ord("#") and len(t["labels"]) == len(t["input_ids"]) == len(t["attention_mask"])
assert len(lb.tokenize_row(row, FakeTok(), 4)["input_ids"]) == 4

# 4) per-user loop: crash, then resume with a corrupted last line; only the missing users are processed
users = [{"u": i} for i in range(5)]; called = []; out = tempfile.mkdtemp()
def make(crash_at=None):
    def process(idx, user):
        if idx == crash_at:
            raise RuntimeError("simulated disconnect")
        called.append(idx); return [{"id": f"u{idx}-a", "output": "x"}, {"id": f"u{idx}-b", "output": "y"}]
    return process
try:
    lb.run_per_user(users, make(crash_at=3), out); raise AssertionError("expected crash")
except RuntimeError:
    pass
assert called == [0, 1, 2]
with open(os.path.join(out, "predictions.partial.jsonl"), "a") as f:
    f.write('{"user_index": 3, "pre')                       # half-written line from a hard kill
called.clear(); preds = lb.run_per_user(users, make(), out)
assert called == [3, 4] and [p["id"] for p in preds] == [f"u{i}-{c}" for i in range(5) for c in "ab"]
print("ALL LORA BASELINE TESTS PASSED")
