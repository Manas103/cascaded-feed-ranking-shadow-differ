import numpy as np
import pytest

from feed_ranking.catalog import build_catalog, build_users
from feed_ranking.queries import build_item_tokens, build_queries

SMALL_ITEMS = 2000
SMALL_CATEGORIES = 20
SMALL_USERS = 200
SMALL_QUERIES = 300
SMALL_VOCAB = 400


@pytest.fixture
def small_catalog():
    return build_catalog(seed=1, num_items=SMALL_ITEMS, num_categories=SMALL_CATEGORIES)


@pytest.fixture
def small_users():
    return build_users(seed=2, num_users=SMALL_USERS, num_categories=SMALL_CATEGORIES, top_k=5)


@pytest.fixture
def small_item_tokens(small_catalog):
    return build_item_tokens(small_catalog, seed=2, vocab_size=SMALL_VOCAB)


@pytest.fixture
def small_queries(small_catalog, small_item_tokens):
    return build_queries(small_catalog, small_item_tokens, seed=3, num_queries=SMALL_QUERIES)


@pytest.fixture
def rng():
    return np.random.default_rng(42)
