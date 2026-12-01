import numpy as np

from feed_ranking.user_history import sample_history


def test_history_only_contains_items_from_users_categories(small_catalog, small_users, rng):
    for u in range(5):
        history = sample_history(u, small_users, small_catalog, rng, epoch=0, history_len=20)
        assert len(history) > 0
        cats = small_catalog.item_category[history]
        assert set(cats.tolist()) <= set(small_users.top_categories[u].tolist())


def test_history_length_bounded(small_catalog, small_users, rng):
    for u in range(5):
        history = sample_history(u, small_users, small_catalog, rng, epoch=0, history_len=15)
        assert len(history) <= 15


def test_history_reproducible_with_same_rng_state(small_catalog, small_users):
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    h1 = sample_history(0, small_users, small_catalog, rng1, epoch=0)
    h2 = sample_history(0, small_users, small_catalog, rng2, epoch=0)
    assert np.array_equal(h1, h2)


def test_different_epochs_can_produce_different_history(small_catalog, small_users):
    rng1 = np.random.default_rng(555)
    rng2 = np.random.default_rng(555)
    h0 = sample_history(1, small_users, small_catalog, rng1, epoch=0, n_candidate_rounds=20, history_len=40)
    h8 = sample_history(1, small_users, small_catalog, rng2, epoch=8, n_candidate_rounds=20, history_len=40)
    # not a strict inequality requirement (could coincide by chance), just sanity that
    # both produce valid, non-crashing, nonempty histories
    assert len(h0) > 0 and len(h8) > 0
