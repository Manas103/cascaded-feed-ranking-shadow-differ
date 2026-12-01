import numpy as np

from feed_ranking.drift import drift_direction, drifted_latent


def test_epoch_zero_is_unchanged():
    latent = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.array_equal(drifted_latent(latent, user_index=5, epoch=0), latent)


def test_drift_direction_is_unit_norm_and_reproducible():
    d1 = drift_direction(user_index=3, latent_dim=16)
    d2 = drift_direction(user_index=3, latent_dim=16)
    assert np.allclose(d1, d2)
    assert abs(np.linalg.norm(d1) - 1.0) < 1e-6


def test_different_users_drift_differently():
    d1 = drift_direction(user_index=1, latent_dim=16)
    d2 = drift_direction(user_index=2, latent_dim=16)
    assert not np.allclose(d1, d2)


def test_drift_grows_with_epoch():
    latent = np.zeros(16, dtype=np.float32)
    d1 = drifted_latent(latent, user_index=7, epoch=1)
    d4 = drifted_latent(latent, user_index=7, epoch=4)
    assert np.linalg.norm(d4) > np.linalg.norm(d1)
    # linear drift: epoch 4 should be exactly 4x epoch 1's displacement from the base
    assert np.allclose(d4, 4 * d1, atol=1e-5)
