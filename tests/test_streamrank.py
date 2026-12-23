import numpy as np, pandas as pd, scipy.sparse as sp
from streamrank.data import build, leave_last_out, to_csr
from streamrank.eval import rank_of_target, metrics, bootstrap_ci
from streamrank.models import Popularity, ItemKNN

def toy(n_users=60, n_items=40, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for u in range(n_users):
        items = rng.choice(n_items, 12, replace=False)
        for k, i in enumerate(items): rows.append((u + 1, i + 100, 9, 1000 * k + u))
    r = pd.DataFrame(rows, columns=['u', 'i', 'r', 't'])
    m = pd.DataFrame({'i': np.arange(n_items) + 100, 'title': 'x', 'genres': ['Drama|Comedy' if i % 2 else 'Action'
                                                                                for i in range(n_items)]})
    return r, m

def test_split_is_temporal_and_disjoint():
    r, m = toy(); r, G, nu, ni = build(r, m)
    tr, va, te = leave_last_out(r)
    assert len(va) == len(te) == nu
    for u in range(nu):
        assert tr[tr.u == u].t.max() < va[va.u == u].t.iloc[0] < te[te.u == u].t.iloc[0]
        assert te[te.u == u].i.iloc[0] not in set(tr[tr.u == u].i)

def test_low_ratings_are_not_positives():
    r, m = toy(); r.loc[r.index[:30], 'r'] = 3
    out, *_ = build(r, m, pos_threshold=7)
    assert len(out) < len(r)

def test_seen_items_are_never_recommended():
    X = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.float32))
    score = lambda u: np.array([[9, 9, 1, 0], [0, 5, 5, 0.5]], dtype=np.float32)[u]
    ranks = rank_of_target(score, X, np.array([2, 0]), np.array([0, 1]))
    assert ranks[0] == 1          # items 0,1 are masked, item 2 is the best of what is left
    assert ranks[1] == 2          # items 1,2 masked; item 3 (0.5) beats target item 0 (0)

def test_metrics_values():
    m = metrics(np.array([1, 2, 11]))
    assert m['HR'].tolist() == [1, 1, 0]
    assert np.isclose(m['NDCG'][1], 1 / np.log2(3)) and m['NDCG'][2] == 0

def test_popularity_ranks_by_count():
    X = sp.csr_matrix(np.array([[1, 0, 0], [1, 1, 0], [1, 1, 0]], dtype=np.float32))
    assert Popularity(X).score(X, [0])[0].argmax() == 0

def test_knn_recommends_cooccurring_item():
    X = sp.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32))
    s = ItemKNN(X, shrink=0.0).score(X, np.array([2]))[0]
    assert s[1] > s[2]

def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).random(500)
    m, lo, hi = bootstrap_ci(x)
    assert lo <= m <= hi and hi - lo < 0.1
