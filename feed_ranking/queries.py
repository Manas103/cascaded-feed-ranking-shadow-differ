# The query-conditioned extension's universe: every item additionally gets a handful of
# lexical attribute tokens (catalog.py's category alone is not enough to build a real
# inverted index on), and every query is generated against a specific target item so a
# query always has at least one real token in common with something worth finding, plus a
# hidden query_latent correlated with the target item's latent so relevance.py's graded
# ground truth is a real signal, not noise, when the query is evaluated against the whole
# catalog. Nothing downstream reads the target item id or query_latent directly; they exist
# only to generate tokens and clicks, the same separation catalog.py keeps for users.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog

NUM_QUERIES = 200_000
VOCAB_SIZE = 20_000
TOKENS_PER_ITEM = 4
TOKENS_PER_QUERY = 3
LATENT_DIM = 16
QUERY_NOISE_STD = 0.6  # how far a query's hidden latent drifts from its target item's


@dataclass
class ItemTokens:
    item_tokens: np.ndarray  # (NUM_ITEMS, TOKENS_PER_ITEM) int32, this item's lexical vocabulary
    inverted_index: dict  # token_id -> np.ndarray of item ids carrying that token


@dataclass
class Queries:
    target_item: np.ndarray  # (NUM_QUERIES,) int64, the item the query was generated against
    tokens: np.ndarray  # (NUM_QUERIES, TOKENS_PER_QUERY) int32, drawn from the target's tokens
    query_latent: np.ndarray  # (NUM_QUERIES, LATENT_DIM) float32, hidden ground-truth signal


def build_item_tokens(catalog: Catalog, seed: int = 20261101, vocab_size: int = VOCAB_SIZE) -> ItemTokens:
    rng = np.random.default_rng(seed)
    num_items = len(catalog.item_category)
    item_tokens = rng.integers(0, vocab_size, size=(num_items, TOKENS_PER_ITEM), dtype=np.int32)

    inverted_index: dict[int, list[int]] = {}
    for item_id in range(num_items):
        for tok in item_tokens[item_id]:
            inverted_index.setdefault(int(tok), []).append(item_id)
    inverted_index = {tok: np.asarray(ids, dtype=np.int64) for tok, ids in inverted_index.items()}
    return ItemTokens(item_tokens=item_tokens, inverted_index=inverted_index)


def build_queries(
    catalog: Catalog,
    item_tokens: ItemTokens,
    seed: int = 20261102,
    num_queries: int = NUM_QUERIES,
) -> Queries:
    rng = np.random.default_rng(seed)
    num_items = len(catalog.item_category)
    target_item = rng.integers(0, num_items, size=num_queries, dtype=np.int64)

    tokens = np.empty((num_queries, TOKENS_PER_QUERY), dtype=np.int32)
    for q in range(num_queries):
        target_tokens = item_tokens.item_tokens[target_item[q]]
        n_real = min(TOKENS_PER_QUERY, len(target_tokens))
        chosen = rng.choice(target_tokens, size=n_real, replace=False)
        tokens[q, :n_real] = chosen
        if n_real < TOKENS_PER_QUERY:
            tokens[q, n_real:] = rng.integers(0, VOCAB_SIZE, size=TOKENS_PER_QUERY - n_real)

    noise = rng.normal(0.0, QUERY_NOISE_STD, size=(num_queries, LATENT_DIM)).astype(np.float32)
    query_latent = catalog.item_latent[target_item] + noise
    return Queries(target_item=target_item, tokens=tokens, query_latent=query_latent)
