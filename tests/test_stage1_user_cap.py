"""Tests PERFIT_MAX_S1_USERS on the real LaMP-2M stage-1 data (no GPU). Run from the patched PerFit dir:
PYTHONPATH=. USE_TF=0 PERFIT_PARAM_DTYPE=float32 python3 -I <this file>"""
import os, sys, importlib.util
sys.path.insert(0, os.getcwd())
spec = importlib.util.spec_from_file_location("s1", "train/stage1_train.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def rows(**env):
    for k in ("PERFIT_MAX_S1_USERS", "PERFIT_S1_USER_SEED", "PERFIT_MAX_S1"): os.environ.pop(k, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    dp = m.DataProcessor("movie_tagging"); dp.load(); return dp.process_train_data(), dp

full, dp = rows()
n_users = len(dp.train_data); n_q = sum(len(u["query"]) for u in dp.train_data)
assert n_users == 829 and len(full) == n_q == 3181, (n_users, len(full), n_q)

for n in (10, 100):
    r, _ = rows(PERFIT_MAX_S1_USERS=n)
    expect = sum(len(u["query"]) for u in __import__("random").Random(0).sample(list(dp.train_data), n))
    assert len(r) == expect, (n, len(r), expect)
    print(f"{n} users -> {len(r)} stage-1 rows")
a, _ = rows(PERFIT_MAX_S1_USERS=10); b, _ = rows(PERFIT_MAX_S1_USERS=10)
assert a == b, "same seed must give the same users"
c, _ = rows(PERFIT_MAX_S1_USERS=10, PERFIT_S1_USER_SEED=1)
assert a != c, "different seed must give a different draw"
d, _ = rows(PERFIT_MAX_S1_USERS=100000)
assert d == full, "a cap larger than the data must change nothing"
print("STAGE-1 USER CAP TESTS PASSED")
