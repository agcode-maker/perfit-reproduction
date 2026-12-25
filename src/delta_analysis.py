"""Numerical core of the delta-vector analysis (paper Sec. 3.1, Observations 1-2, App. B.1, B.3, B.5).

This file has NO model code. It takes arrays you extract from the model:
  orig_states[j] : last-token residual state of ORIGINAL query j        (N, d)
  pers_states[j] : last-token residual state of PERSONALIZED query j     (N, d)   (BM25 history prepended)
  user_index[j]  : which user query j belongs to (0..U-1)                (N,)
and turns them into delta-vectors v_i = n_i - m_i, then measures rank and collective shift.
"""
import numpy as np

def per_user_mean(states, user_index, n_users):
    """Average the rows of `states` per user -> (U, d). (m_i and n_i in the paper's notation.)"""
    states, user_index = np.asarray(states, dtype=np.float64), np.asarray(user_index)
    sums = np.zeros((n_users, states.shape[1])); counts = np.zeros(n_users)
    np.add.at(sums, user_index, states); np.add.at(counts, user_index, 1)
    if (counts == 0).any():
        raise ValueError(f"{int((counts == 0).sum())} users have no queries")
    return sums / counts[:, None]

def delta_vectors(orig_states, pers_states, user_index, n_users):
    """v_i = n_i - m_i for every user i. Returns a (U, d) matrix, one delta-vector per row."""
    return per_user_mean(pers_states, user_index, n_users) - per_user_mean(orig_states, user_index, n_users)

def _svd(delta, center):
    X = np.asarray(delta, dtype=np.float64)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    return np.linalg.svd(X, full_matrices=False)          # U (U,k), S (k,), Vt (k,d)

def effective_rank(delta, thresholds=(0.8, 0.85, 0.9, 0.95), center=False):
    """Smallest r whose top-r squared singular values hold >= threshold of the total energy.
    `permille` uses the paper's convention (Table 1: 1/274 = 3.65 per mille for LaMP-2N): r / min(#users, d)."""
    _, S, _ = _svd(delta, center)
    energy = S**2 / (S**2).sum(); cum = np.cumsum(energy); bound = min(np.asarray(delta).shape)
    ranks = {float(t): int(np.searchsorted(cum, t - 1e-12) + 1) for t in thresholds}
    return dict(ranks=ranks, permille={t: 1000.0 * r / bound for t, r in ranks.items()},
                energy=energy, cum_energy=cum, centered=center)

def mean_energy_fraction(delta):
    """Share of total squared norm carried by the MEAN delta-vector: n*||mu||^2 / sum_i ||v_i||^2.
    Close to 1 means the 'collective shift' dominates, and uncentered rank-1 says little about personalization."""
    X = np.asarray(delta, dtype=np.float64); mu = X.mean(axis=0)
    return float(len(X) * (mu @ mu) / (X**2).sum())

def pc_stats(delta, n_components=5, center=False):
    """Paper Fig. 2: coordinates of the users along the leading SVD directions; mean and std per direction."""
    U, S, _ = _svd(delta, center); k = min(n_components, len(S)); coords = U[:, :k] * S[:k]
    return dict(mean=coords.mean(axis=0), std=coords.std(axis=0), coords=coords)

def random_control(delta_real, delta_random, n_components=6):
    """Paper App. B.3 / Fig. 9: mean |coordinate| along the REAL delta-vectors' leading directions,
    for real delta-vectors vs delta-vectors built from random prefix text of equal length."""
    _, _, Vt = _svd(delta_real, center=False); P = Vt[:n_components].T
    real = np.abs(np.asarray(delta_real) @ P).mean(axis=0); rnd = np.abs(np.asarray(delta_random) @ P).mean(axis=0)
    return dict(real=real, random=rnd, ratio=real / np.maximum(rnd, 1e-12))

def summarize(delta, thresholds=(0.8, 0.85, 0.9, 0.95)):
    """Everything you want in one JSON-friendly dict: uncentered AND centered ranks, mean-energy share."""
    out = {"n_users": int(np.asarray(delta).shape[0]), "d": int(np.asarray(delta).shape[1]),
           "mean_energy_fraction": mean_energy_fraction(delta)}
    for name, c in (("uncentered", False), ("centered", True)):
        r = effective_rank(delta, thresholds, center=c)
        out[name] = {"ranks": r["ranks"], "permille": r["permille"], "top5_cum_energy": r["cum_energy"][:5].tolist()}
    return out
