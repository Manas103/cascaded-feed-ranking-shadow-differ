# Trains the cached-user-embedding variant: a fresh UserSequenceTower plus a fresh
# ItemTower and Reranker, all trained the same way training.py trains the originals
# (noisy clicks from relevance.sample_clicks, never true_relevance itself), the only
# difference being that every user embedding now comes from a sampled click history
# (user_history.sample_history) at epoch 0 instead of top_categories/category_weights.
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .catalog import Catalog, Users
from .relevance import sample_clicks
from .reranker import Reranker
from .retrieval import retrieve_candidates
from .towers import ItemTower
from .user_history import sample_history
from .user_sequence_tower import UserSequenceTower, history_to_categories


def _batch_users_with_history(catalog: Catalog, users: Users, rng: np.random.Generator, batch_users: int, epoch: int = 0):
    user_indices = rng.choice(len(users.top_categories), size=batch_users, replace=False)
    histories = [sample_history(int(u), users, catalog, rng, epoch=epoch) for u in user_indices]
    return user_indices, histories


def train_cached_towers(
    catalog: Catalog, users: Users, *, steps: int = 300, batch_users: int = 24, items_per_user: int = 64,
    lr: float = 1e-2, seed: int = 11,
) -> tuple[UserSequenceTower, ItemTower]:
    rng = np.random.default_rng(seed)
    user_tower, item_tower = UserSequenceTower(), ItemTower()
    opt = torch.optim.Adam(list(user_tower.parameters()) + list(item_tower.parameters()), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(steps):
        user_indices, histories = _batch_users_with_history(catalog, users, rng, batch_users)
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for u, history in zip(user_indices, histories):
            u = int(u)
            cats = torch.as_tensor(history_to_categories(catalog, history), dtype=torch.long)
            offsets = torch.tensor([0], dtype=torch.long)
            user_emb = user_tower(cats, offsets).squeeze(0)

            candidates = retrieve_candidates(u, users, catalog, rng, n_candidates=items_per_user)
            item_cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
            item_embs = item_tower(item_cats)
            logits = item_embs @ user_emb

            user_latent = users.user_latent[u]
            item_latents = catalog.item_latent[candidates]
            item_quality = catalog.item_quality[candidates]
            labels = torch.as_tensor(sample_clicks(rng, user_latent, item_latents, item_quality))
            total_loss = total_loss + loss_fn(logits, labels)
        (total_loss / len(user_indices)).backward()
        opt.step()
    return user_tower, item_tower


def train_cached_reranker(
    catalog: Catalog, users: Users, user_tower: UserSequenceTower, item_tower: ItemTower, *,
    steps: int = 1200, batch_users: int = 24, items_per_user: int = 64, lr: float = 1e-2, seed: int = 12,
) -> Reranker:
    rng = np.random.default_rng(seed)
    reranker = Reranker()
    opt = torch.optim.Adam(reranker.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    user_tower.eval()
    item_tower.eval()

    for _ in range(steps):
        user_indices, histories = _batch_users_with_history(catalog, users, rng, batch_users)
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for u, history in zip(user_indices, histories):
            u = int(u)
            with torch.no_grad():
                cats = torch.as_tensor(history_to_categories(catalog, history), dtype=torch.long)
                offsets = torch.tensor([0], dtype=torch.long)
                user_emb = user_tower(cats, offsets).squeeze(0)

            candidates = retrieve_candidates(u, users, catalog, rng, n_candidates=items_per_user)
            with torch.no_grad():
                item_cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
                item_embs = item_tower(item_cats)
            item_quality_t = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
            logits = reranker(user_emb, item_embs, item_quality_t)

            user_latent = users.user_latent[u]
            item_latents = catalog.item_latent[candidates]
            labels = torch.as_tensor(sample_clicks(rng, user_latent, item_latents, catalog.item_quality[candidates]))
            total_loss = total_loss + loss_fn(logits, labels)
        (total_loss / len(user_indices)).backward()
        opt.step()
    return reranker
