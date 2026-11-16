import numpy as np
import torch

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries
from feed_ranking.search_retrieval import (
    embedding_recall_candidates,
    hybrid_retrieve_candidates,
    lexical_candidates,
)


def small_setup(num_items=3000, num_categories=20, num_queries=300, vocab_size=400):
    catalog = build_catalog(seed=1, num_items=num_items, num_categories=num_categories)
    item_tokens = build_item_tokens(catalog, seed=2, vocab_size=vocab_size)
    queries = build_queries(catalog, item_tokens, seed=3, num_queries=num_queries)
    return catalog, item_tokens, queries


def test_lexical_candidates_always_include_the_target_item():
    catalog, item_tokens, queries = small_setup()
    for q in range(20):
        candidates = lexical_candidates(q, queries, item_tokens)
        assert queries.target_item[q] in candidates


def test_embedding_recall_returns_requested_size():
    catalog, item_tokens, queries = small_setup()
    emb_dim = 32
    all_embs = torch.randn(len(catalog.item_category), emb_dim)
    q_emb = torch.randn(emb_dim)
    out = embedding_recall_candidates(q_emb, all_embs, n=50)
    assert len(out) == 50
    assert len(set(out.tolist())) == 50  # topk indices are unique


def test_embedding_recall_matches_brute_force_argsort():
    all_embs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [-1.0, 0.0]])
    q_emb = torch.tensor([1.0, 0.0])
    out = embedding_recall_candidates(q_emb, all_embs, n=2)
    assert set(out.tolist()) == {0, 2}


def test_hybrid_candidates_is_union_capped_at_n():
    catalog, item_tokens, queries = small_setup(num_items=3000)
    emb_dim = 32
    all_embs = torch.randn(len(catalog.item_category), emb_dim)
    q_emb = torch.randn(emb_dim)
    rng = np.random.default_rng(5)
    out = hybrid_retrieve_candidates(0, queries, item_tokens, q_emb, all_embs, rng, n_candidates=100)
    assert len(out) <= 100
    assert len(set(out.tolist())) == len(out)


def test_hybrid_candidates_includes_lexical_hits_when_under_cap():
    catalog, item_tokens, queries = small_setup(num_items=3000)
    emb_dim = 32
    all_embs = torch.randn(len(catalog.item_category), emb_dim)
    q_emb = torch.randn(emb_dim)
    rng = np.random.default_rng(5)
    out = hybrid_retrieve_candidates(0, queries, item_tokens, q_emb, all_embs, rng, n_candidates=100000)
    lexical = lexical_candidates(0, queries, item_tokens)
    assert set(lexical.tolist()).issubset(set(out.tolist()))
