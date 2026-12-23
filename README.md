# StreamRank: next-movie recommendation with a leakage-free evaluation

Recommend the next movie a user will like, and measure honestly whether a neural model beats simple baselines.

**Data:** [MovieTweetings](https://github.com/sidooms/MovieTweetings) (public, 2013-2021). Ratings of 7/10 or more count as positives.
After filtering (users and items with at least 5 positives): 20,643 users, 8,810 items, 563,309 positives.

## Evaluation (why the numbers can be trusted)
- **Temporal leave-last-out:** per user, the *latest* positive is the test item, the one before it is validation, everything earlier is training. Nothing from the future is used for training (asserted in the code and in tests).
- **Full ranking:** the held-out item is ranked against *all* ~8,800 items the user has not seen, not against a few sampled negatives (sampled metrics overstate quality).
- Hyper-parameters chosen on validation only; final models refit on train+val and scored **once** on test.
- 95% bootstrap confidence intervals over users, plus a paired bootstrap for model differences.

## Models
1. **Popularity**: most-watched items.
2. **Item-kNN**: cosine item-item similarity, top-100 neighbours.
3. **Two-tower neural model (PyTorch):** user tower = MLP over the mean embedding of the user's history (no user id, so it works for new users); item tower = item id + genre embedding. Trained with in-batch sampled softmax and a log-popularity correction.

## Results (test set, 20,643 users, full ranking, 95% CI)
| Model | HR@10 | NDCG@10 |
|---|---|---|
| Popularity | 3.81% (3.55-4.07) | 1.82% (1.69-1.96) |
| Item-kNN | 9.33% (8.94-9.74) | 4.75% (4.53-4.98) |
| Two-tower | **10.32%** (9.89-10.71) | **5.22%** (4.98-5.44) |

Two-tower vs item-kNN, paired difference in NDCG@10: +0.47 points, 95% CI (+0.26, +0.65), so the gain is real but small.
Two-tower vs popularity: +3.40 points (3.14, 3.64).

## Negative result (kept on purpose)
My first two-tower version had a per-user embedding. Training loss fell to 1.98 but validation NDCG@10 was 2.3%, below item-kNN (5.7%): it memorised users. Removing the user id and adding dropout fixed it (validation 5.6%).

## Limitations
Genres are the only item features; no cold-start-item test; one dataset; the neural gain over kNN is modest.

## Run
```
mkdir data && curl -o data/ratings.dat https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/ratings.dat
curl -o data/movies.dat https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/movies.dat
pip install -r requirements.txt && python -m streamrank.run   # ~10 min on a laptop CPU
python -m pytest -q                                            # 7 tests, no data needed
```
