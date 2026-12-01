# The user-sequence tower this extension adds: a mean pool over the categories of a
# user's real clicked history (user_history.sample_history), through the same MLP shape
# as the original UserTower, so it is a drop-in replacement wherever dot_scores or the
# reranker expect a (EMB_DIM,) user embedding. The point of this tower is not its
# architecture (mean pooling is deliberately simple) but what feeds it and what is done
# with its output: a real history instead of generative parameters, and a cache instead
# of a per-request forward pass (see cached_serving.py).
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .catalog import Catalog

NUM_CATEGORIES = 200
EMB_DIM = 32


class UserSequenceTower(nn.Module):
    def __init__(self, num_categories: int = NUM_CATEGORIES, emb_dim: int = EMB_DIM) -> None:
        super().__init__()
        self.category_emb = nn.EmbeddingBag(num_categories, emb_dim, mode="mean")
        self.mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, history_categories: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """history_categories: 1D concatenation of every row's category ids; offsets:
        EmbeddingBag's standard per-row start offsets (ragged-batch convention, since
        different users have slightly different history lengths when a click round
        comes up short)."""
        pooled = self.category_emb(history_categories, offsets)
        return self.mlp(pooled)


def history_to_categories(catalog: Catalog, history_item_ids: np.ndarray) -> np.ndarray:
    return catalog.item_category[history_item_ids]


def single_user_embedding(tower: UserSequenceTower, catalog: Catalog, history_item_ids: np.ndarray) -> torch.Tensor:
    cats = torch.as_tensor(history_to_categories(catalog, history_item_ids), dtype=torch.long)
    offsets = torch.tensor([0], dtype=torch.long)
    with torch.no_grad():
        return tower(cats, offsets).squeeze(0)


def batch_user_embeddings(tower: UserSequenceTower, catalog: Catalog, histories: list[np.ndarray]) -> torch.Tensor:
    """histories: one np.ndarray of item ids per user, possibly different lengths."""
    cats_concat = np.concatenate([history_to_categories(catalog, h) for h in histories])
    lengths = [len(h) for h in histories]
    offsets = torch.tensor([0] + list(np.cumsum(lengths)[:-1]), dtype=torch.long)
    cats_t = torch.as_tensor(cats_concat, dtype=torch.long)
    with torch.no_grad():
        return tower(cats_t, offsets)
