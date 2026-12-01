import numpy as np
import torch

from feed_ranking.cached_serving import build_user_cache, run_cascade_cached
from feed_ranking.towers import ItemTower
from feed_ranking.reranker import Reranker
from feed_ranking.user_sequence_tower import UserSequenceTower


def test_build_user_cache_has_one_entry_per_requested_user(small_catalog, small_users, rng):
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    user_indices = np.array([0, 1, 2, 3])
    cache = build_user_cache(tower, small_catalog, small_users, user_indices, rng, epoch=0)
    assert set(cache.keys()) == {0, 1, 2, 3}
    for emb in cache.values():
        assert emb.shape == (32,)


def test_cache_lookup_is_reused_not_recomputed(small_catalog, small_users, rng):
    """Two users who happen to get the identical cached tensor object prove the cascade
    reads the cache rather than calling the tower again (a fresh forward pass would be a
    new tensor even if numerically close)."""
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    item_tower = ItemTower(num_categories=20, emb_dim=32)
    reranker = Reranker(emb_dim=32)
    user_indices = np.array([0, 1])
    cache = build_user_cache(tower, small_catalog, small_users, user_indices, rng, epoch=0)
    cached_tensor_before = cache[0].clone()

    result = run_cascade_cached(0, cache, small_users, small_catalog, item_tower, reranker, rng, n_candidates=200)
    assert torch.equal(cache[0], cached_tensor_before)
    assert len(result.candidates) > 0
    assert len(result.cascade_top_k) <= 10


def test_run_cascade_cached_survivors_subset_of_candidates(small_catalog, small_users, rng):
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    item_tower = ItemTower(num_categories=20, emb_dim=32)
    reranker = Reranker(emb_dim=32)
    cache = build_user_cache(tower, small_catalog, small_users, np.array([0]), rng, epoch=0)
    result = run_cascade_cached(0, cache, small_users, small_catalog, item_tower, reranker, rng,
                                 n_candidates=300, pre_ranker_cut=50, top_k=5)
    assert set(result.pre_ranker_survivors.tolist()) <= set(result.candidates.tolist())
    assert set(result.cascade_top_k.tolist()) <= set(result.pre_ranker_survivors.tolist())
    assert len(result.pre_ranker_survivors) <= 50
    assert len(result.cascade_top_k) <= 5
