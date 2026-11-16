import numpy as np

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries


def small_catalog():
    return build_catalog(seed=1, num_items=2000, num_categories=20)


def test_item_tokens_inverted_index_consistency():
    catalog = small_catalog()
    item_tokens = build_item_tokens(catalog, seed=2, vocab_size=500)
    for tok, item_ids in item_tokens.inverted_index.items():
        for item_id in item_ids[:5]:
            assert tok in item_tokens.item_tokens[item_id]


def test_query_tokens_overlap_with_target_item():
    catalog = small_catalog()
    item_tokens = build_item_tokens(catalog, seed=2, vocab_size=500)
    queries = build_queries(catalog, item_tokens, seed=3, num_queries=200)
    for q in range(len(queries.target_item)):
        target_tokens = set(item_tokens.item_tokens[queries.target_item[q]].tolist())
        query_tokens = set(queries.tokens[q].tolist())
        assert len(target_tokens & query_tokens) >= 1


def test_query_latent_correlates_with_target_item_latent():
    catalog = small_catalog()
    item_tokens = build_item_tokens(catalog, seed=2, vocab_size=500)
    queries = build_queries(catalog, item_tokens, seed=3, num_queries=500)
    target_latents = catalog.item_latent[queries.target_item]
    # cosine similarity between each query's latent and its target's latent should be
    # well above what two independent random Gaussian vectors would give (~0)
    dots = np.sum(queries.query_latent * target_latents, axis=1)
    norms = np.linalg.norm(queries.query_latent, axis=1) * np.linalg.norm(target_latents, axis=1)
    cos_sim = dots / norms
    assert np.mean(cos_sim) > 0.5


def test_deterministic_given_seed():
    catalog = small_catalog()
    item_tokens_a = build_item_tokens(catalog, seed=7, vocab_size=500)
    item_tokens_b = build_item_tokens(catalog, seed=7, vocab_size=500)
    assert np.array_equal(item_tokens_a.item_tokens, item_tokens_b.item_tokens)
