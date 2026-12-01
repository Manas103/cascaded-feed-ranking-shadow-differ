# A per-user latent drift path: true preference does not stay fixed forever, which is
# the whole reason a cached embedding can go stale. Each user gets one fixed random
# direction (seeded by user index, so it is reproducible without storing anything), and
# "epoch" e's true latent is the base latent plus e steps along that direction. This is
# deliberately linear and small per step; the point is a controlled, reproducible amount
# of real drift to measure staleness against, not a realistic churn model.
from __future__ import annotations

import numpy as np

DRIFT_STEP_STD = 0.45


def drift_direction(user_index: int, latent_dim: int, seed: int = 909090) -> np.ndarray:
    rng = np.random.default_rng(seed + user_index)
    d = rng.normal(0.0, 1.0, size=latent_dim)
    return (d / np.linalg.norm(d)).astype(np.float32)


def drifted_latent(user_latent: np.ndarray, user_index: int, epoch: int, step_std: float = DRIFT_STEP_STD) -> np.ndarray:
    if epoch == 0:
        return user_latent
    direction = drift_direction(user_index, len(user_latent))
    return (user_latent + epoch * step_std * direction).astype(np.float32)
