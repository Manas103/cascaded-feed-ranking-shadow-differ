# Trains a query tower (towers.UserTower, reused unmodified: it is just an embedding-bag
# pooling over a caller's categories, which a query's single intent category satisfies the
# same shape contract as a user's five affinity categories), the item tower, and the
# reranker on noisy clicks sampled from relevance.sample_clicks against each query's hidden
# query_latent. Mirrors training.py's train_towers/train_reranker split (pre-ranker
# lighter, reranker heavier) for the same reason: see training.py's module docstring.
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .catalog import Catalog
from .queries import ItemTokens, Queries
from .relevance import sample_clicks
from .reranker import Reranker
from .search_retrieval import hybrid_retrieve_candidates
from .towers import ItemTower, UserTower


def _query_tower_inputs(queries: Queries, catalog: Catalog, query_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    category = int(catalog.item_category[queries.target_item[query_index]])
    cats = torch.as_tensor([category], dtype=torch.long).unsqueeze(0)
    weights = torch.as_tensor([1.0], dtype=torch.float32).unsqueeze(0)
    return cats, weights


def _make_batch(
    catalog: Catalog,
    queries: Queries,
    item_tokens: ItemTokens,
    item_tower: ItemTower,
    query_tower: UserTower,
    all_item_embeddings: torch.Tensor,
    rng: np.random.Generator,
    batch_queries: int,
    items_per_query: int,
) -> list[tuple[int, np.ndarray]]:
    query_indices = rng.choice(len(queries.target_item), size=batch_queries, replace=False)
    batch = []
    for q in query_indices:
        q = int(q)
        cats, weights = _query_tower_inputs(queries, catalog, q)
        with torch.no_grad():
            q_emb = query_tower(cats, weights).squeeze(0)
        candidates = hybrid_retrieve_candidates(
            q, queries, item_tokens, q_emb, all_item_embeddings, rng, n_candidates=items_per_query
        )
        batch.append((q, candidates))
    return batch


def _all_item_embeddings(item_tower: ItemTower, catalog: Catalog) -> torch.Tensor:
    cats = torch.as_tensor(catalog.item_category, dtype=torch.long)
    with torch.no_grad():
        return item_tower(cats)


def train_towers(
    catalog: Catalog,
    queries: Queries,
    item_tokens: ItemTokens,
    *,
    steps: int = 300,
    batch_queries: int = 16,
    items_per_query: int = 64,
    lr: float = 1e-2,
    seed: int = 11,
) -> tuple[UserTower, ItemTower]:
    rng = np.random.default_rng(seed)
    query_tower, item_tower = UserTower(), ItemTower()
    opt = torch.optim.Adam(list(query_tower.parameters()) + list(item_tower.parameters()), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for step in range(steps):
        all_embs = _all_item_embeddings(item_tower, catalog)
        batch = _make_batch(catalog, queries, item_tokens, item_tower, query_tower, all_embs, rng, batch_queries, items_per_query)
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for q, candidates in batch:
            cats, weights = _query_tower_inputs(queries, catalog, q)
            q_emb = query_tower(cats, weights).squeeze(0)
            item_cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
            item_embs = item_tower(item_cats)
            logits = item_embs @ q_emb
            query_latent = torch.as_tensor(queries.query_latent[q])
            item_latents = torch.as_tensor(catalog.item_latent[candidates])
            item_quality = catalog.item_quality[candidates]
            labels = torch.as_tensor(sample_clicks(rng, query_latent.numpy(), item_latents.numpy(), item_quality))
            total_loss = total_loss + loss_fn(logits, labels)
        (total_loss / len(batch)).backward()
        opt.step()
    return query_tower, item_tower


def train_reranker(
    catalog: Catalog,
    queries: Queries,
    item_tokens: ItemTokens,
    query_tower: UserTower,
    item_tower: ItemTower,
    *,
    steps: int = 1200,
    batch_queries: int = 16,
    items_per_query: int = 64,
    lr: float = 1e-2,
    seed: int = 12,
) -> Reranker:
    rng = np.random.default_rng(seed)
    reranker = Reranker()
    opt = torch.optim.Adam(reranker.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    query_tower.eval()
    item_tower.eval()
    # Both towers are frozen for reranker training, so the cached catalog-wide embedding
    # matrix used for embedding-recall candidate generation does not change across steps
    # and is computed once rather than once per step (train_towers below recomputes it
    # every step because item_tower's weights are what that loop is updating).
    all_embs = _all_item_embeddings(item_tower, catalog)

    for step in range(steps):
        batch = _make_batch(catalog, queries, item_tokens, item_tower, query_tower, all_embs, rng, batch_queries, items_per_query)
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for q, candidates in batch:
            with torch.no_grad():
                cats, weights = _query_tower_inputs(queries, catalog, q)
                q_emb = query_tower(cats, weights).squeeze(0)
                item_cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
                item_embs = item_tower(item_cats)
            item_quality_t = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
            logits = reranker(q_emb, item_embs, item_quality_t)
            query_latent = torch.as_tensor(queries.query_latent[q])
            item_latents = torch.as_tensor(catalog.item_latent[candidates])
            labels = torch.as_tensor(
                sample_clicks(rng, query_latent.numpy(), item_latents.numpy(), catalog.item_quality[candidates])
            )
            total_loss = total_loss + loss_fn(logits, labels)
        (total_loss / len(batch)).backward()
        opt.step()
    return reranker
