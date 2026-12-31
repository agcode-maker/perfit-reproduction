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


# ---------------------------------------------------------------------------------------------------------------
# Split-half reliability and "who is this user?" identification (controls for the CENTERED delta structure).
# Question: is the user-specific part of a delta-vector (what is left after subtracting the mean shift) a stable property of
# the user's history, or just noise? Split each user's queries into two random halves, build a delta-vector from each half
# and ask whether half A of user i is closer to half B of user i than to half B of any other user.
# ---------------------------------------------------------------------------------------------------------------
def half_means(per_query_delta, user_index, n_users, seed=0, min_queries=4):
    """Random split of every user's queries into two halves. Returns A, B (U, d) and a boolean mask of users with >= min_queries."""
    X = np.asarray(per_query_delta, dtype=np.float64); ui = np.asarray(user_index)
    rng = np.random.RandomState(seed); half = np.zeros(len(ui), dtype=int); mask = np.zeros(n_users, dtype=bool)
    for u in range(n_users):
        idx = np.where(ui == u)[0]
        if len(idx) >= min_queries:
            idx = rng.permutation(idx); half[idx[len(idx) // 2:]] = 1; mask[u] = True
    A = np.zeros((n_users, X.shape[1])); B = np.zeros_like(A)
    for u in np.where(mask)[0]:
        idx = np.where(ui == u)[0]
        A[u] = X[idx[half[idx] == 0]].mean(0); B[u] = X[idx[half[idx] == 1]].mean(0)
    return A, B, mask

def identification(A, B, mask, center=True):
    """Cosine between every A-row and every B-row of the masked users (each matrix centered by its own mean over users).
    Reports mean same-user cosine, mean different-user cosine, top-1 identification accuracy (chance = 1/n) and its standard error."""
    A, B = np.asarray(A)[mask], np.asarray(B)[mask]; n = len(A)
    if n < 3:
        return dict(n_users=int(n), same_cos=None, diff_cos=None, top1=None, chance=None, top1_se=None, mrr=None, mrr_chance=None,
                    note="fewer than 3 users with enough queries; nothing to identify")
    if center:
        A = A - A.mean(0); B = B - B.mean(0)
    nrm = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    S = nrm(A) @ nrm(B).T
    same = float(np.diag(S).mean()); diff = float((S.sum() - np.trace(S)) / (n * (n - 1)))
    top1 = float((S.argmax(1) == np.arange(n)).mean())
    rank_of_own = (S > np.diag(S)[:, None]).sum(1) + 1
    return dict(n_users=int(n), same_cos=same, diff_cos=diff, top1=top1, chance=1.0 / n, top1_se=float(np.sqrt(top1 * (1 - top1) / n)),
                mrr=float((1.0 / rank_of_own).mean()), mrr_chance=float(np.mean(1.0 / np.arange(1, n + 1))))

def reliability_report(orig, pers, user_index, n_users, layers, seed=0, rand=None, wrong=None, min_queries=4):
    """orig/pers/rand/wrong: (n_layers_total, N, d) per-query states. For each layer in `layers` returns identification stats for
       true/true      : A and B halves both built with the user's own history   -> is the centered delta stable per user?
       rand/rand      : both halves with a random-word prefix                   -> floor: no user information in the prefix
       true/wrong     : A with own history, B with ANOTHER user's history       -> does the owner stay identifiable without his history?
       wrong/wrong    : both halves with other users' histories"""
    out = {}
    for l in layers:
        dq = lambda P: np.asarray(P[l], dtype=np.float64) - np.asarray(orig[l], dtype=np.float64)
        At, Bt, mask = half_means(dq(pers), user_index, n_users, seed, min_queries)
        r = {"true/true": identification(At, Bt, mask)}
        if rand is not None:
            Ar, Br, _ = half_means(dq(rand), user_index, n_users, seed, min_queries); r["rand/rand"] = identification(Ar, Br, mask)
        if wrong is not None:
            Aw, Bw, _ = half_means(dq(wrong), user_index, n_users, seed, min_queries)
            r["true/wrong"] = identification(At, Bw, mask); r["wrong/wrong"] = identification(Aw, Bw, mask)
        out[int(l)] = r
    return out
