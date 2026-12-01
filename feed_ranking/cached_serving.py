# The actual cache: user embeddings computed once, offline, and looked up by user id at
# request time, mirroring exactly how item embeddings already work in towers.py/cascade.py
# (never recomputed in the serving path). This is the literal thing claim 2 ("precomputed
# per-user embeddings feeding a two-tower pre-ranker") asks for; the original repo cached
# item embeddings only and recomputed the user embedding every request.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .catalog import Catalog, Users
from .reranker import Reranker
from .retrieval import retrieve_candidates
from .towers import ItemTower, dot_scores
from .user_history import sample_history
from .user_sequence_tower import UserSequenceTower, single_user_embedding

PRE_RANKER_CUT = 200
TOP_K = 10


def build_user_cache(
    tower: UserSequenceTower, catalog: Catalog, users: Users, user_indices: np.ndarray,
    rng: np.random.Generator, epoch: int = 0,
) -> dict[int, torch.Tensor]:
    """Computed once per user at `epoch`'s history; every later call to run_cascade_cached
    reuses this dict without calling the tower again, which is exactly what makes a later
    epoch's lookup "stale" once the true latent has moved on (see drift.py)."""
    cache: dict[int, torch.Tensor] = {}
    for u in user_indices:
        u = int(u)
        history = sample_history(u, users, catalog, rng, epoch=epoch)
        cache[u] = single_user_embedding(tower, catalog, history)
    return cache


@dataclass(frozen=True)
class CachedCascadeResult:
    candidates: np.ndarray
    pre_ranker_survivors: np.ndarray
    cascade_top_k: np.ndarray
    baseline_top_k: np.ndarray


def run_cascade_cached(
    user_index: int, cache: dict[int, torch.Tensor], users: Users, catalog: Catalog, item_tower: ItemTower,
    reranker: Reranker, rng: np.random.Generator, *, n_candidates: int = 2000,
    pre_ranker_cut: int = PRE_RANKER_CUT, top_k: int = TOP_K,
) -> CachedCascadeResult:
    u_emb = cache[user_index]  # the one line that differs from cascade.run_cascade: a
    # dict lookup, not a tower forward pass.
    candidates = retrieve_candidates(user_index, users, catalog, rng, n_candidates=n_candidates)
    cats = torch.as_tensor(catalog.item_category[candidates], dtype=torch.long)
    with torch.no_grad():
        cand_embs = item_tower(cats)

    pre_scores = dot_scores(u_emb, cand_embs)
    order = torch.argsort(pre_scores, descending=True)
    survivor_order = order[: min(pre_ranker_cut, len(candidates))]
    survivors = candidates[survivor_order.numpy()]

    with torch.no_grad():
        survivor_embs = cand_embs[survivor_order]
        survivor_quality = torch.as_tensor(catalog.item_quality[survivors], dtype=torch.float32)
        cascade_scores = reranker(u_emb, survivor_embs, survivor_quality)
    cascade_order = torch.argsort(cascade_scores, descending=True)[: min(top_k, len(survivors))]
    cascade_top_k = survivors[cascade_order.numpy()]

    with torch.no_grad():
        cand_quality = torch.as_tensor(catalog.item_quality[candidates], dtype=torch.float32)
        baseline_scores = reranker(u_emb, cand_embs, cand_quality)
    baseline_order = torch.argsort(baseline_scores, descending=True)[: min(top_k, len(candidates))]
    baseline_top_k = candidates[baseline_order.numpy()]

    return CachedCascadeResult(candidates, survivors, cascade_top_k, baseline_top_k)
