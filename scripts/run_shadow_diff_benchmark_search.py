#!/usr/bin/env python
# The query-conditioned twin of run_shadow_diff_benchmark.py: 250,000 replayed queries,
# production vs shadow reranker over the hybrid-retrieved candidates and pre-ranker
# survivors, flagged by the same two independently coded diff implementations.
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries
from feed_ranking.reranker import Reranker
from feed_ranking.search_cascade import PRE_RANKER_CUT, item_embeddings, query_embedding
from feed_ranking.search_retrieval import hybrid_retrieve_candidates
from feed_ranking.shadow_differ import run_shadow_diff
from feed_ranking.towers import ItemTower, UserTower, dot_scores

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
N_REQUESTS = 250_000
N_CANDIDATES = 2000
TOP_K = 10
SEED = 20261101


def load(name: str, cls):
    model = cls()
    model.load_state_dict(torch.load(ARTIFACTS / name, weights_only=True))
    model.eval()
    return model


def rank_top_k(item_ids: np.ndarray, scores: torch.Tensor, k: int) -> np.ndarray:
    order = torch.argsort(scores, descending=True)[:k].numpy()
    return item_ids[order]


def main() -> None:
    torch.set_num_threads(1)
    catalog = build_catalog()
    item_tokens = build_item_tokens(catalog)
    queries = build_queries(catalog, item_tokens)
    query_tower = load("search_query_tower.pt", UserTower)
    item_tower = load("search_item_tower.pt", ItemTower)
    production = load("search_reranker.pt", Reranker)
    shadow = load("search_shadow_reranker.pt", Reranker)

    cats = torch.as_tensor(catalog.item_category, dtype=torch.long)
    with torch.no_grad():
        all_embs = item_tower(cats)

    rng = np.random.default_rng(SEED)
    n_queries = len(queries.target_item)
    query_indices = rng.integers(0, n_queries, size=N_REQUESTS)

    production_rankings: list[np.ndarray] = []
    shadow_rankings: list[np.ndarray] = []

    for i, q in enumerate(query_indices):
        q = int(q)
        q_emb = query_embedding(query_tower, queries, catalog, q)
        candidates = hybrid_retrieve_candidates(q, queries, item_tokens, q_emb, all_embs, rng, n_candidates=N_CANDIDATES)
        cand_embs = item_embeddings(item_tower, catalog, candidates)
        cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)

        pre_scores = dot_scores(q_emb, cand_embs)
        order = torch.argsort(pre_scores, descending=True)[:PRE_RANKER_CUT]
        survivors = candidates[order.numpy()]
        survivor_embs = cand_embs[order]
        survivor_quality = cand_quality[order]

        with torch.no_grad():
            prod_scores = production(q_emb, survivor_embs, survivor_quality)
            shadow_scores = shadow(q_emb, survivor_embs, survivor_quality)
        production_rankings.append(rank_top_k(survivors, prod_scores, TOP_K))
        shadow_rankings.append(rank_top_k(survivors, shadow_scores, TOP_K))

        if (i + 1) % 50000 == 0:
            print(f"{i+1}/{N_REQUESTS}", flush=True)

    report = run_shadow_diff(production_rankings, shadow_rankings)
    result = {
        "n_requests": report.n_requests,
        "n_flagged_divergent": report.n_flagged_divergent,
        "pct_requests_with_divergent_ordering": round(100 * report.n_flagged_divergent / report.n_requests, 2),
        "fast_and_reference_agree_on_every_request": report.fast_and_reference_agree_on_every_request,
        "n_mismatched_requests": len(report.mismatched_request_indices),
    }
    print(json.dumps(result, indent=2))
    with open(Path(__file__).resolve().parents[1] / "docs" / "search_shadow_diff_output.txt", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
