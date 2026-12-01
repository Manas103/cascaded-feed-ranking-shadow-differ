#!/usr/bin/env python
# Re-measures NDCG retention and ranking-compute cut with the cached-user-embedding
# cascade (confirming claims 3-4 hold under the new architecture, fresh cache, epoch 0),
# then the new staleness experiment: build the cache once at epoch 0 and measure NDCG@10
# at later epochs without recomputing it, against a fresh-recompute-every-epoch control.
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.cached_serving import build_user_cache, run_cascade_cached
from feed_ranking.catalog import build_catalog, build_users
from feed_ranking.drift import drifted_latent
from feed_ranking.reranker import Reranker
from feed_ranking.relevance import graded_relevance, ndcg_at_k
from feed_ranking.retrieval import retrieve_candidates
from feed_ranking.towers import ItemTower
from feed_ranking.user_sequence_tower import UserSequenceTower

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
N_QUERY_USERS = 2000
N_CANDIDATES = 2000
SEED = 20261128


def load_models():
    user_tower, item_tower, reranker = UserSequenceTower(), ItemTower(), Reranker()
    user_tower.load_state_dict(torch.load(ARTIFACTS / "cached_user_tower.pt", weights_only=True))
    item_tower.load_state_dict(torch.load(ARTIFACTS / "cached_item_tower.pt", weights_only=True))
    reranker.load_state_dict(torch.load(ARTIFACTS / "cached_reranker.pt", weights_only=True))
    user_tower.eval(); item_tower.eval(); reranker.eval()
    return user_tower, item_tower, reranker


def ndcg_at_epoch(query_users, cache, users, catalog, item_tower, reranker, rng, epoch: int) -> float:
    ndcgs = []
    for u in query_users:
        u = int(u)
        result = run_cascade_cached(u, cache, users, catalog, item_tower, reranker, rng, n_candidates=N_CANDIDATES)
        true_latent = drifted_latent(users.user_latent[u], u, epoch)
        all_grades = graded_relevance(true_latent, catalog.item_latent[result.candidates], catalog.item_quality[result.candidates])
        grade_lookup = dict(zip(result.candidates.tolist(), all_grades.tolist()))
        ideal_sorted = np.sort(all_grades)[::-1]
        cascade_grades = np.array([grade_lookup[i] for i in result.cascade_top_k.tolist()])
        ndcgs.append(ndcg_at_k(cascade_grades, ideal_sorted, k=10))
    return float(np.mean(ndcgs))


def measure_fresh_vs_stale(users, catalog, user_tower, item_tower, reranker, rng, epochs: list[int]) -> dict:
    query_users = rng.choice(len(users.top_categories), size=500, replace=False)
    stale_cache = build_user_cache(user_tower, catalog, users, query_users, rng, epoch=0)

    rows = []
    for e in epochs:
        stale_ndcg = ndcg_at_epoch(query_users, stale_cache, users, catalog, item_tower, reranker, rng, epoch=e)
        fresh_cache = build_user_cache(user_tower, catalog, users, query_users, rng, epoch=e)
        fresh_ndcg = ndcg_at_epoch(query_users, fresh_cache, users, catalog, item_tower, reranker, rng, epoch=e)
        rows.append({
            "epoch": e, "stale_cache_ndcg_at_10": stale_ndcg, "fresh_recompute_ndcg_at_10": fresh_ndcg,
            "pct_of_fresh_held_by_stale": round(100 * stale_ndcg / fresh_ndcg, 2) if fresh_ndcg > 0 else None,
        })
    return {"n_query_users": len(query_users), "epochs": rows}


def measure_headline_at_epoch0(catalog, users, user_tower, item_tower, reranker, rng) -> dict:
    query_users = rng.choice(len(users.top_categories), size=N_QUERY_USERS, replace=False)
    cache = build_user_cache(user_tower, catalog, users, query_users, rng, epoch=0)

    cascade_ndcgs, baseline_ndcgs = [], []
    survivor_sizes, candidate_sizes = [], []
    for u in query_users:
        u = int(u)
        result = run_cascade_cached(u, cache, users, catalog, item_tower, reranker, rng, n_candidates=N_CANDIDATES)
        candidate_sizes.append(len(result.candidates))
        survivor_sizes.append(len(result.pre_ranker_survivors))
        true_latent = users.user_latent[u]
        all_grades = graded_relevance(true_latent, catalog.item_latent[result.candidates], catalog.item_quality[result.candidates])
        grade_lookup = dict(zip(result.candidates.tolist(), all_grades.tolist()))
        ideal_sorted = np.sort(all_grades)[::-1]
        cascade_grades = np.array([grade_lookup[i] for i in result.cascade_top_k.tolist()])
        baseline_grades = np.array([grade_lookup[i] for i in result.baseline_top_k.tolist()])
        cascade_ndcgs.append(ndcg_at_k(cascade_grades, ideal_sorted, k=10))
        baseline_ndcgs.append(ndcg_at_k(baseline_grades, ideal_sorted, k=10))

    mean_cascade = float(np.mean(cascade_ndcgs))
    mean_baseline = float(np.mean(baseline_ndcgs))

    # Compute reduction: timed exactly like the original measure_ndcg_and_compute.py,
    # user embedding looked up from cache (not timed, it is a dict lookup) for both paths.
    warm_u = int(query_users[0])
    candidates = retrieve_candidates(warm_u, users, catalog, rng, n_candidates=N_CANDIDATES)
    u_emb = cache[warm_u]
    cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
    with torch.no_grad():
        cand_embs = item_tower(cats)
    cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
    with torch.no_grad():
        _ = reranker(u_emb, cand_embs, cand_quality)

    from feed_ranking.towers import dot_scores
    baseline_times, cascade_times = [], []
    repeat_users = rng.choice(query_users, size=500, replace=True)
    for u in repeat_users:
        u = int(u)
        candidates = retrieve_candidates(u, users, catalog, rng, n_candidates=N_CANDIDATES)
        u_emb = cache[u]
        cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
        with torch.no_grad():
            cand_embs = item_tower(cats)
        cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)

        t0 = time.perf_counter()
        with torch.no_grad():
            _ = reranker(u_emb, cand_embs, cand_quality)
        baseline_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        pre_scores = dot_scores(u_emb, cand_embs)
        order = torch.argsort(pre_scores, descending=True)[:200]
        with torch.no_grad():
            _ = reranker(u_emb, cand_embs[order], cand_quality[order])
        cascade_times.append(time.perf_counter() - t0)

    mean_baseline_t = float(np.mean(baseline_times))
    mean_cascade_t = float(np.mean(cascade_times))

    return {
        "n_query_users": N_QUERY_USERS,
        "mean_candidates_per_request": float(np.mean(candidate_sizes)),
        "mean_pre_ranker_survivors_per_request": float(np.mean(survivor_sizes)),
        "mean_cascade_ndcg_at_10": mean_cascade,
        "mean_baseline_full_reranker_ndcg_at_10": mean_baseline,
        "pct_of_baseline_ndcg_held": round(100 * mean_cascade / mean_baseline, 2),
        "mean_baseline_seconds_per_request": mean_baseline_t,
        "mean_cascade_seconds_per_request": mean_cascade_t,
        "pct_ranking_compute_cut": round(100 * (1 - mean_cascade_t / mean_baseline_t), 2),
    }


def main() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    catalog = build_catalog()
    users = build_users()
    user_tower, item_tower, reranker = load_models()

    headline = measure_headline_at_epoch0(catalog, users, user_tower, item_tower, reranker, rng)
    staleness = measure_fresh_vs_stale(users, catalog, user_tower, item_tower, reranker, rng, epochs=[1, 2, 4, 8, 16, 24])

    print(json.dumps({"headline_epoch0": headline, "staleness": staleness}, indent=2))


if __name__ == "__main__":
    main()
