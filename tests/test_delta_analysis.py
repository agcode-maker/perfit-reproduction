"""No GPU needed:  python tests/test_delta_analysis.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.delta_analysis import (per_user_mean, delta_vectors, effective_rank, mean_energy_fraction,
                                pc_stats, random_control, summarize)
rng = np.random.default_rng(0)

# 1) grouping: users with unequal numbers of queries
states = np.array([[1., 0], [3, 0], [0, 5], [0, 7], [0, 9]]); uid = np.array([0, 0, 1, 1, 1])
assert np.allclose(per_user_mean(states, uid, 2), [[2, 0], [0, 7]])
d = delta_vectors(states, states + 1.0, uid, 2); assert np.allclose(d, 1.0)
try:
    per_user_mean(states, uid, 3); raise AssertionError("empty user must be rejected")
except ValueError:
    pass

# 2) planted structure: shared shift + 2 personal directions -> uncentered rank 1, centered rank 2
d_, U = 32, 600
coll = rng.normal(size=d_) * 4
basis = np.linalg.qr(rng.normal(size=(d_, 2)))[0].T
V = coll + rng.normal(size=(U, 2)) @ basis + 0.02 * rng.normal(size=(d_ * 0 + U, d_))
assert effective_rank(V, center=False)["ranks"][0.8] == 1
assert effective_rank(V, center=True)["ranks"][0.8] == 2
assert mean_energy_fraction(V) > 0.9                      # collective shift dominates

# 3) energy identity: sum||v||^2 = n||mu||^2 + sum||v-mu||^2
mu = V.mean(0); lhs = (V**2).sum(); rhs = len(V) * (mu @ mu) + ((V - mu)**2).sum()
assert abs(lhs - rhs) / lhs < 1e-12

# 4) sanity of the rank function: monotone in threshold, cumulative energy ends at 1
r = effective_rank(V, thresholds=(0.5, 0.8, 0.9, 0.99)); vals = [r["ranks"][t] for t in (0.5, 0.8, 0.9, 0.99)]
assert vals == sorted(vals) and abs(r["cum_energy"][-1] - 1) < 1e-9

# 5) the paper's per-mille convention: 1 dimension among 274 users -> 3.65 per mille (Table 1, LaMP-2N)
A = rng.normal(size=(274, 4096)); r = effective_rank(A, thresholds=(0.8,))
assert abs(1000.0 * 1 / min(A.shape) - 3.65) < 0.01 and abs(r["permille"][0.8] - 1000.0 * r["ranks"][0.8] / 274) < 1e-9

# 6) PC statistics: the planted mean shows up as a big mean on component 0 and ~0 on the rest
s = pc_stats(V, 3); assert abs(s["mean"][0]) > 10 * s["std"][0] and abs(s["mean"][1]) < 3 * s["std"][1] + 0.1

# 7) random-prefix control: along the structured leading directions (collective + 2 personal) real >> small random noise
small = 0.05 * rng.normal(size=V.shape); ctrl = random_control(V, small); assert (ctrl["ratio"][:3] > 5).all(), ctrl["ratio"]
same = random_control(V, V.copy()); assert np.allclose(same["ratio"], 1.0)

# 8) summarize is JSON-friendly
import json; json.dumps(summarize(V))
print("ALL DELTA ANALYSIS TESTS PASSED")
