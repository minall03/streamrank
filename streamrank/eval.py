import numpy as np

def rank_of_target(score_fn, history, target, users, chunk=1500):
    """Rank (1 = best) of each user's held-out item among ALL items the user has
    not already seen (full ranking, no sampled negatives)."""
    ranks = np.empty(len(users), dtype=np.int64)
    for s in range(0, len(users), chunk):
        u = users[s:s + chunk]
        sc = np.asarray(score_fn(u), dtype=np.float32).copy()
        h = history[u].tocoo()
        sc[h.row, h.col] = -np.inf          # never recommend what was already seen
        t = target[u]
        tv = sc[np.arange(len(u)), t]
        ranks[s:s + chunk] = 1 + (sc > tv[:, None]).sum(1)
    return ranks

def metrics(ranks, k=10):
    hit = (ranks <= k).astype(float)
    ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0)
    return {'HR': hit, 'NDCG': ndcg}

def bootstrap_ci(x, n=1000, seed=0, y=None):
    """95% bootstrap CI of mean(x) (or mean(x - y) for a paired comparison)."""
    rng = np.random.default_rng(seed)
    d = x if y is None else x - y
    idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
