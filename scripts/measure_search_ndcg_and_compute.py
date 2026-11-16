#!/usr/bin/env python
# The query-conditioned twin of measure_ndcg_and_compute.py: same two measurements
# (NDCG@10 retention, ranking compute cut), same baseline construction, now against
# queries and a hidden query_latent instead of users and a hidden user_latent.
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries
from feed_ranking.reranker import Reranker
from feed_ranking.relevance import graded_relevance, ndcg_at_k
from feed_ranking.search_cascade import PRE_RANKER_CUT, item_embeddings, query_embedding, run_search_cascade
from feed_ranking.search_retrieval import hybrid_retrieve_candidates
from feed_ranking.towers import ItemTower, UserTower, dot_scores

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
N_QUERY_SAMPLES = 2000
N_CANDIDATES = 2000
SEED = 20261101


def load_models() -> tuple[UserTower, ItemTower, Reranker]:
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    query_tower.load_state_dict(torch.load(ARTIFACTS / "search_query_tower.pt", weights_only=True))
    item_tower.load_state_dict(torch.load(ARTIFACTS / "search_item_tower.pt", weights_only=True))
    reranker.load_state_dict(torch.load(ARTIFACTS / "search_reranker.pt", weights_only=True))
    query_tower.eval(); item_tower.eval(); reranker.eval()
    return query_tower, item_tower, reranker


def all_item_embeddings(item_tower: ItemTower, catalog) -> torch.Tensor:
    cats = torch.as_tensor(catalog.item_category, dtype=torch.long)
    with torch.no_grad():
        return item_tower(cats)


def measure_ndcg(catalog, queries, item_tokens, query_tower, item_tower, reranker, all_embs, rng) -> dict:
    query_indices = rng.choice(len(queries.target_item), size=N_QUERY_SAMPLES, replace=False)
    cascade_ndcgs, baseline_ndcgs = [], []
    survivor_sizes, candidate_sizes = [], []

    for q in query_indices:
        q = int(q)
        result = run_search_cascade(
            q, queries, catalog, item_tokens, query_tower, item_tower, reranker, all_embs, rng,
            n_candidates=N_CANDIDATES, pre_ranker_cut=PRE_RANKER_CUT, top_k=10,
        )
        candidate_sizes.append(len(result.candidates))
        survivor_sizes.append(len(result.pre_ranker_survivors))

        query_latent = queries.query_latent[q]
        all_grades = graded_relevance(
            query_latent, catalog.item_latent[result.candidates], catalog.item_quality[result.candidates]
        )
        grade_lookup = dict(zip(result.candidates.tolist(), all_grades.tolist()))
        ideal_sorted = np.sort(all_grades)[::-1]

        cascade_grades = np.array([grade_lookup[i] for i in result.cascade_top_k.tolist()])
        baseline_grades = np.array([grade_lookup[i] for i in result.baseline_top_k.tolist()])
        cascade_ndcgs.append(ndcg_at_k(cascade_grades, ideal_sorted, k=10))
        baseline_ndcgs.append(ndcg_at_k(baseline_grades, ideal_sorted, k=10))

    mean_cascade = float(np.mean(cascade_ndcgs))
    mean_baseline = float(np.mean(baseline_ndcgs))
    return {
        "n_query_samples": N_QUERY_SAMPLES,
        "mean_candidates_per_request": float(np.mean(candidate_sizes)),
        "mean_pre_ranker_survivors_per_request": float(np.mean(survivor_sizes)),
        "mean_cascade_ndcg_at_10": mean_cascade,
        "mean_baseline_full_reranker_ndcg_at_10": mean_baseline,
        "pct_of_baseline_ndcg_held": round(100 * mean_cascade / mean_baseline, 2),
    }


def measure_compute_reduction(catalog, queries, item_tokens, query_tower, item_tower, reranker, all_embs, rng, *, repeats: int = 20) -> dict:
    query_indices = rng.choice(len(queries.target_item), size=repeats, replace=False)

    warm_q = int(query_indices[0])
    q_emb = query_embedding(query_tower, queries, catalog, warm_q)
    candidates = hybrid_retrieve_candidates(warm_q, queries, item_tokens, q_emb, all_embs, rng, n_candidates=N_CANDIDATES)
    cand_embs = item_embeddings(item_tower, catalog, candidates)
    cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
    with torch.no_grad():
        _ = reranker(q_emb, cand_embs, cand_quality)

    baseline_times, cascade_times = [], []
    for q in query_indices:
        q = int(q)
        q_emb = query_embedding(query_tower, queries, catalog, q)
        candidates = hybrid_retrieve_candidates(q, queries, item_tokens, q_emb, all_embs, rng, n_candidates=N_CANDIDATES)
        cand_embs = item_embeddings(item_tower, catalog, candidates)
        cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)

        t0 = time.perf_counter()
        with torch.no_grad():
            _ = reranker(q_emb, cand_embs, cand_quality)
        baseline_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        pre_scores = dot_scores(q_emb, cand_embs)
        order = torch.argsort(pre_scores, descending=True)[:PRE_RANKER_CUT]
        survivor_embs = cand_embs[order]
        survivor_quality = cand_quality[order]
        with torch.no_grad():
            _ = reranker(q_emb, survivor_embs, survivor_quality)
        cascade_times.append(time.perf_counter() - t0)

    mean_baseline = float(np.mean(baseline_times))
    mean_cascade = float(np.mean(cascade_times))
    return {
        "repeats": repeats,
        "mean_baseline_seconds_per_request": mean_baseline,
        "mean_cascade_seconds_per_request": mean_cascade,
        "pct_ranking_compute_cut": round(100 * (1 - mean_cascade / mean_baseline), 2),
    }


def main() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    catalog = build_catalog()
    item_tokens = build_item_tokens(catalog)
    queries = build_queries(catalog, item_tokens)
    query_tower, item_tower, reranker = load_models()
    all_embs = all_item_embeddings(item_tower, catalog)

    ndcg_report = measure_ndcg(catalog, queries, item_tokens, query_tower, item_tower, reranker, all_embs, rng)
    compute_report = measure_compute_reduction(catalog, queries, item_tokens, query_tower, item_tower, reranker, all_embs, rng, repeats=500)

    print(json.dumps({"ndcg": ndcg_report, "compute": compute_report}, indent=2))
    with open(Path(__file__).resolve().parents[1] / "docs" / "search_benchmark_output.txt", "w") as f:
        json.dump({"ndcg": ndcg_report, "compute": compute_report}, f, indent=2)


if __name__ == "__main__":
    main()
