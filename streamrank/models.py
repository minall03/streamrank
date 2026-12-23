import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F

class Popularity:
    def __init__(self, X):
        self.pop = np.asarray(X.sum(0)).ravel().astype(np.float32)
    def score(self, X_hist, users):
        return np.tile(self.pop, (len(users), 1))

class ItemKNN:
    """Cosine item-item similarity; a user's score = sum of similarities to their history."""
    def __init__(self, X, shrink=10.0, topk=100):
        Xc = X.tocsc().astype(np.float32)
        co = (Xc.T @ Xc).tocsr()
        norm = np.sqrt(np.asarray(Xc.sum(0)).ravel()) + 1e-9
        co.setdiag(0); co.eliminate_zeros()
        co = co.tocoo()
        sim = co.data / (norm[co.row] * norm[co.col] + shrink)
        S = sp.csr_matrix((sim, (co.row, co.col)), shape=co.shape)
        # keep the top-k neighbours per item to keep the matrix sparse
        rows = []
        for i in range(S.shape[0]):
            a, b = S.indptr[i], S.indptr[i + 1]
            d, c = S.data[a:b], S.indices[a:b]
            if len(d) > topk:
                keep = np.argpartition(-d, topk)[:topk]; d, c = d[keep], c[keep]
            rows.append((np.full(len(d), i), c, d))
        r_, c_, d_ = (np.concatenate(z) for z in zip(*rows))
        self.S = sp.csr_matrix((d_, (r_, c_)), shape=S.shape)
    def score(self, X_hist, users):
        return (X_hist[users] @ self.S).toarray()

class TwoTower(nn.Module):
    """User tower: an MLP over the mean of the embeddings of the items the user has seen
    (no per-user id, so it cannot memorise users and works for new users too).
    Item tower: id embedding + genre embedding. Trained with in-batch sampled softmax
    and a log-popularity correction so popular items are not over-penalised as negatives."""
    def __init__(self, n_users, n_items, genres, dim=64):
        super().__init__()
        self.G = torch.tensor(genres)
        self.ie = nn.Embedding(n_items, dim)
        self.ge = nn.Linear(genres.shape[1], dim, bias=False)
        self.hist_proj = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2 * dim, dim))
        nn.init.normal_(self.ie.weight, std=0.05)
    def item_vec(self, idx=None):
        i = torch.arange(self.ie.num_embeddings) if idx is None else idx
        return self.ie(i) + self.ge(self.G[i])
    def user_vec(self, u, hist_mean):
        return self.hist_proj(hist_mean)

def fit_two_tower(train_df, X, genres, n_users, n_items, dim=64, epochs=8, bs=1024, lr=3e-3,
                  wd=1e-6, temp=0.07, seed=0, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    model = TwoTower(n_users, n_items, genres, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    u_all = train_df.u.values; i_all = train_df.i.values
    # target-excluded history: for each positive (u, i) the history is the user's OTHER items,
    # so the model cannot read the answer from its own input.
    Xcsr = X.tocsr()
    pop = np.asarray(X.sum(0)).ravel() + 1
    logq = torch.tensor(np.log(pop / pop.sum()), dtype=torch.float32)
    n = len(u_all)
    for ep in range(epochs):
        perm = np.random.permutation(n); tot = 0
        model.train()
        for s in range(0, n, bs):
            b = perm[s:s + bs]; u = u_all[b]; i = i_all[b]
            H = Xcsr[u].toarray()
            H[np.arange(len(b)), i] = 0
            cnt = H.sum(1, keepdims=True); cnt[cnt == 0] = 1
            Ht = torch.tensor(H / cnt)
            hm = Ht @ model.ie.weight
            uv = F.normalize(model.user_vec(torch.tensor(u), hm), dim=-1)
            iv = F.normalize(model.item_vec(torch.tensor(i)), dim=-1)
            logits = uv @ iv.T / temp - logq[torch.tensor(i)][None, :]
            same = torch.tensor(i)[:, None] == torch.tensor(i)[None, :]
            logits = logits.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool), -1e9)
            loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        log(f'  epoch {ep + 1}/{epochs} loss {tot / n:.4f}')
    return model

def tower_scorer(model, X_hist):
    Xcsr = X_hist.tocsr()
    model.eval()
    with torch.no_grad():
        iv = F.normalize(model.item_vec(), dim=-1)
        @torch.no_grad()
        def score(users):
            H = Xcsr[users].toarray(); cnt = H.sum(1, keepdims=True); cnt[cnt == 0] = 1
            hm = torch.tensor(H / cnt) @ model.ie.weight
            uv = F.normalize(model.user_vec(torch.tensor(users), hm), dim=-1)
            return (uv @ iv.T).numpy()
    return score
