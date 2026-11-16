# The query-conditioned cascade: hybrid lexical+embedding recall -> pre-ranker cut ->
# reranker, plus the same baseline cascade.py measures against (the full reranker over
# every retrieval candidate, pre-ranker cut skipped). Structurally identical to
# cascade.run_cascade with retrieve_candidates (category index) replaced by
# hybrid_retrieve_candidates (query-conditioned); every other stage, and the meaning of
# every number measure_search_ndcg_and_compute.py reports, is the same construction as
# the feed version's, which is what makes the two honestly comparable.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .catalog import Catalog
from .queries import ItemTokens, Queries
from .reranker import Reranker
from .search_retrieval import hybrid_retrieve_candidates
from .towers import ItemTower, UserTower, dot_scores

PRE_RANKER_CUT = 200
TOP_K = 10


@dataclass(frozen=True)
class SearchCascadeResult:
    candidates: np.ndarray
    pre_ranker_survivors: np.ndarray
    cascade_top_k: np.ndarray
    baseline_top_k: np.ndarray


def query_embedding(query_tower: UserTower, queries: Queries, catalog: Catalog, query_index: int) -> torch.Tensor:
    category = int(catalog.item_category[queries.target_item[query_index]])
    cats = torch.as_tensor([category], dtype=torch.long).unsqueeze(0)
    weights = torch.as_tensor([1.0], dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return query_tower(cats, weights).squeeze(0)


def item_embeddings(item_tower: ItemTower, catalog: Catalog, item_ids: np.ndarray) -> torch.Tensor:
    cats = torch.as_tensor(catalog.item_category[item_ids], dtype=torch.long)
    with torch.no_grad():
        return item_tower(cats)


def _top_k_by_score(item_ids: np.ndarray, scores: torch.Tensor, k: int) -> np.ndarray:
    k = min(k, len(item_ids))
    order = torch.argsort(scores, descending=True)[:k].numpy()
    return item_ids[order]


def run_search_cascade(
    query_index: int,
    queries: Queries,
    catalog: Catalog,
    item_tokens: ItemTokens,
    query_tower: UserTower,
    item_tower: ItemTower,
    reranker: Reranker,
    all_item_embeddings: torch.Tensor,
    rng: np.random.Generator,
    *,
    n_candidates: int = 2000,
    pre_ranker_cut: int = PRE_RANKER_CUT,
    top_k: int = TOP_K,
) -> SearchCascadeResult:
    q_emb = query_embedding(query_tower, queries, catalog, query_index)
    candidates = hybrid_retrieve_candidates(
        query_index, queries, item_tokens, q_emb, all_item_embeddings, rng, n_candidates=n_candidates
    )
    cand_embs = item_embeddings(item_tower, catalog, candidates)

    pre_scores = dot_scores(q_emb, cand_embs)
    survivors = _top_k_by_score(candidates, pre_scores, pre_ranker_cut)

    with torch.no_grad():
        survivor_embs = item_embeddings(item_tower, catalog, survivors)
        survivor_quality = torch.as_tensor(catalog.item_quality[survivors], dtype=torch.float32)
        cascade_scores = reranker(q_emb, survivor_embs, survivor_quality)
    cascade_top_k = _top_k_by_score(survivors, cascade_scores, top_k)

    with torch.no_grad():
        cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
        baseline_scores = reranker(q_emb, cand_embs, cand_quality)
    baseline_top_k = _top_k_by_score(candidates, baseline_scores, top_k)

    return SearchCascadeResult(
        candidates=candidates,
        pre_ranker_survivors=survivors,
        cascade_top_k=cascade_top_k,
        baseline_top_k=baseline_top_k,
    )
