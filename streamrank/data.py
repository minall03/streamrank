import numpy as np, pandas as pd, scipy.sparse as sp

def load(ratings_path, movies_path):
    r = pd.read_csv(ratings_path, sep='::', engine='python', names=['u', 'i', 'r', 't'])
    m = pd.read_csv(movies_path, sep='::', engine='python', names=['i', 'title', 'genres'])
    return r, m

def build(r, m, pos_threshold=7, min_user=5, min_item=5):
    """Keep positive ratings, drop sparse users/items, re-index ids."""
    r = r[r.r >= pos_threshold].drop_duplicates(['u', 'i']).copy()
    for _ in range(3):  # iterate: filtering one side changes the other
        r = r[r.groupby('i').u.transform('size') >= min_item]
        r = r[r.groupby('u').i.transform('size') >= min_user]
    uid = {u: k for k, u in enumerate(sorted(r.u.unique()))}
    iid = {i: k for k, i in enumerate(sorted(r.i.unique()))}
    r = r.assign(u=r.u.map(uid), i=r.i.map(iid)).sort_values(['u', 't', 'i']).reset_index(drop=True)
    m = m[m.i.isin(iid)].assign(i=lambda d: d.i.map(iid)).sort_values('i')
    genres = sorted({g for s in m.genres.fillna('') for g in s.split('|') if g})
    gidx = {g: k for k, g in enumerate(genres)}
    G = np.zeros((len(iid), len(genres)), dtype=np.float32)
    for i, s in zip(m.i, m.genres.fillna('')):
        for g in s.split('|'):
            if g: G[i, gidx[g]] = 1
    return r, G, len(uid), len(iid)

def leave_last_out(r):
    """Per user: last interaction -> test, second last -> val, rest -> train.
    Ordering is by timestamp, so nothing from the future leaks into training."""
    rank = r.groupby('u').cumcount(ascending=False)
    return r[rank >= 2], r[rank == 1], r[rank == 0]

def to_csr(df, n_users, n_items):
    return sp.csr_matrix((np.ones(len(df), dtype=np.float32), (df.u.values, df.i.values)),
                         shape=(n_users, n_items))
