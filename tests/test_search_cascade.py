import numpy as np
import torch

from feed_ranking.reranker import Reranker
from feed_ranking.search_cascade import run_search_cascade
from feed_ranking.towers import ItemTower, UserTower


def _all_embs(item_tower, catalog):
    cats = torch.as_tensor(catalog.item_category, dtype=torch.long)
    with torch.no_grad():
        return item_tower(cats)


def test_search_cascade_survivors_are_a_subset_of_candidates(small_catalog, small_item_tokens, small_queries, rng):
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    all_embs = _all_embs(item_tower, small_catalog)
    result = run_search_cascade(
        0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng,
        n_candidates=100, pre_ranker_cut=20, top_k=5,
    )
    assert set(result.pre_ranker_survivors.tolist()).issubset(set(result.candidates.tolist()))
    assert set(result.cascade_top_k.tolist()).issubset(set(result.pre_ranker_survivors.tolist()))
    assert set(result.baseline_top_k.tolist()).issubset(set(result.candidates.tolist()))


def test_search_cascade_top_k_has_no_duplicates(small_catalog, small_item_tokens, small_queries, rng):
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    all_embs = _all_embs(item_tower, small_catalog)
    result = run_search_cascade(
        0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng,
        n_candidates=100, pre_ranker_cut=20, top_k=5,
    )
    assert len(result.cascade_top_k) == len(set(result.cascade_top_k.tolist()))
    assert len(result.baseline_top_k) == len(set(result.baseline_top_k.tolist()))


def test_search_cascade_respects_requested_sizes(small_catalog, small_item_tokens, small_queries, rng):
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    all_embs = _all_embs(item_tower, small_catalog)
    result = run_search_cascade(
        0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng,
        n_candidates=100, pre_ranker_cut=20, top_k=5,
    )
    assert len(result.pre_ranker_survivors) == 20
    assert len(result.cascade_top_k) == 5
    assert len(result.baseline_top_k) == 5


def test_search_cascade_is_deterministic_given_same_rng_state(small_catalog, small_item_tokens, small_queries):
    torch.manual_seed(0)
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    query_tower.eval(); item_tower.eval(); reranker.eval()
    all_embs = _all_embs(item_tower, small_catalog)
    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    result_a = run_search_cascade(0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng_a, n_candidates=50, pre_ranker_cut=10, top_k=5)
    result_b = run_search_cascade(0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng_b, n_candidates=50, pre_ranker_cut=10, top_k=5)
    assert np.array_equal(result_a.cascade_top_k, result_b.cascade_top_k)


def test_search_cascade_retrieves_the_target_item_via_lexical_recall(small_catalog, small_item_tokens, small_queries, rng):
    # the target item always shares a token with its own query, so it must survive
    # retrieval even with a tiny candidate cap, the same guarantee test_search_retrieval
    # checks at the retrieval layer alone
    query_tower, item_tower, reranker = UserTower(), ItemTower(), Reranker()
    all_embs = _all_embs(item_tower, small_catalog)
    result = run_search_cascade(
        0, small_queries, small_catalog, small_item_tokens, query_tower, item_tower, reranker, all_embs, rng,
        n_candidates=100000, pre_ranker_cut=20, top_k=5,
    )
    assert small_queries.target_item[0] in result.candidates
