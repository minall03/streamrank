import pandas as pd
import json, sys, time, numpy as np
from .data import load, build, leave_last_out, to_csr
from .eval import rank_of_target, metrics, bootstrap_ci
from .models import Popularity, ItemKNN, fit_two_tower, tower_scorer

def evaluate(name, score_fn, hist, target, users, store):
    ranks = rank_of_target(score_fn, hist, target, users)
    m = metrics(ranks)
    store[name] = m
    print(f'{name:14s} HR@10 {m["HR"].mean():.4f}  NDCG@10 {m["NDCG"].mean():.4f}', flush=True)

def main(ratings='data/ratings.dat', movies='data/movies.dat', out='results/results.json', epochs=5, max_users=None):
    r, m = load(ratings, movies)
    r, G, nu, ni = build(r, m)
    tr, va, te = leave_last_out(r)
    print(f'{nu} users, {ni} items, {len(r)} positives; train {len(tr)} val {len(va)} test {len(te)}')
    # hard checks that the split is leakage-free
    assert (te.set_index('u').t.reindex(va.u.values).values >= va.t.values).all()
    assert (va.set_index('u').t.reindex(tr.groupby('u').t.max().index).values >= tr.groupby('u').t.max().values).all()
    users = np.arange(nu)
    if max_users: users = np.random.default_rng(0).choice(nu, max_users, replace=False); users.sort()
    Xtr = to_csr(tr, nu, ni); Xtv = to_csr(pd.concat([tr, va]), nu, ni)
    tgt_val = np.zeros(nu, dtype=np.int64); tgt_val[va.u.values] = va.i.values
    tgt_te = np.zeros(nu, dtype=np.int64); tgt_te[te.u.values] = te.i.values

    # ---- model selection on validation (history = train only) ----
    val = {}
    pop = Popularity(Xtr)
    evaluate('pop', lambda u: pop.score(Xtr, u), Xtr, tgt_val, users, val)
    best_knn, best = None, -1
    for shrink in (0.0, 10.0, 50.0):
        k = ItemKNN(Xtr, shrink=shrink)
        s = {}; evaluate(f'knn(shrink={shrink})', lambda u: k.score(Xtr, u), Xtr, tgt_val, users, s)
        sc = list(s.values())[0]['NDCG'].mean()
        if sc > best: best, best_knn = sc, shrink
    print('chosen kNN shrink', best_knn)
    best_cfg, bestn = None, -1
    for cfg in ({'dim': 64, 'temp': 0.07}, {'dim': 64, 'temp': 0.15}):
        t0 = time.time()
        mdl = fit_two_tower(tr, Xtr, G, nu, ni, epochs=epochs, **cfg)
        s = {}; evaluate(f'tower{cfg}', tower_scorer(mdl, Xtr), Xtr, tgt_val, users, s)
        sc = list(s.values())[0]['NDCG'].mean(); print(f'  ({time.time() - t0:.0f}s)')
        if sc > bestn: bestn, best_cfg = sc, cfg
    print('chosen tower cfg', best_cfg)

    # ---- final: refit on train+val, evaluate once on test ----
    trv = pd.concat([tr, va])
    test = {}
    pop = Popularity(Xtv); evaluate('popularity', lambda u: pop.score(Xtv, u), Xtv, tgt_te, users, test)
    knn = ItemKNN(Xtv, shrink=best_knn); evaluate('item-kNN', lambda u: knn.score(Xtv, u), Xtv, tgt_te, users, test)
    mdl = fit_two_tower(trv, Xtv, G, nu, ni, epochs=epochs, **best_cfg)
    evaluate('two-tower', tower_scorer(mdl, Xtv), Xtv, tgt_te, users, test)

    res = {'n_users': int(nu), 'n_items': int(ni), 'n_positives': int(len(r)),
           'eval_users': int(len(users)), 'knn_shrink': best_knn, 'tower_cfg': best_cfg, 'models': {}, 'paired': {}}
    for name, m_ in test.items():
        res['models'][name] = {k: dict(zip(('mean', 'lo', 'hi'), bootstrap_ci(v))) for k, v in m_.items()}
    for a, b in (('item-kNN', 'popularity'), ('two-tower', 'popularity'), ('two-tower', 'item-kNN')):
        res['paired'][f'{a} - {b} (NDCG@10)'] = dict(zip(('mean', 'lo', 'hi'), bootstrap_ci(test[a]['NDCG'], y=test[b]['NDCG'])))
    json.dump(res, open(out, 'w'), indent=2)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    main(*sys.argv[1:3]) if len(sys.argv) > 2 else main()
