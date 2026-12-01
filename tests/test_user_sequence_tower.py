import numpy as np
import torch

from feed_ranking.user_sequence_tower import (UserSequenceTower, batch_user_embeddings,
                                                history_to_categories, single_user_embedding)


def test_single_user_embedding_shape(small_catalog):
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    history = np.array([0, 1, 2], dtype=np.int64)
    emb = single_user_embedding(tower, small_catalog, history)
    assert emb.shape == (32,)


def test_batch_matches_single_user_calls(small_catalog):
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    tower.eval()
    histories = [
        np.array([0, 1, 2], dtype=np.int64),
        np.array([3, 4], dtype=np.int64),
        np.array([5, 6, 7, 8], dtype=np.int64),
    ]
    batched = batch_user_embeddings(tower, small_catalog, histories)
    for i, h in enumerate(histories):
        single = single_user_embedding(tower, small_catalog, h)
        assert torch.allclose(batched[i], single, atol=1e-6)


def test_mean_pool_invariant_to_history_order(small_catalog):
    tower = UserSequenceTower(num_categories=20, emb_dim=32)
    tower.eval()
    history = np.array([0, 1, 2, 3], dtype=np.int64)
    reversed_history = history[::-1].copy()
    emb1 = single_user_embedding(tower, small_catalog, history)
    emb2 = single_user_embedding(tower, small_catalog, reversed_history)
    assert torch.allclose(emb1, emb2, atol=1e-6)


def test_history_to_categories_matches_catalog(small_catalog):
    items = np.array([0, 5, 10])
    cats = history_to_categories(small_catalog, items)
    assert np.array_equal(cats, small_catalog.item_category[items])
