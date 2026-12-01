# The real interaction history a serving-side embedding cache would actually have
# available: items this user was shown by retrieval and genuinely clicked (a noisy
# Bernoulli sample of true_relevance, exactly what training.py trains on), not the
# generative top_categories/category_weights parameters the original UserTower reads
# directly. That is a real honesty upgrade this extension buys: the original pre-ranker
# effectively saw its own user's ground-truth affinity parameters; this one has to infer
# affinity from logged behavior, the way a cache actually would.
from __future__ import annotations

import numpy as np

from .catalog import Catalog, Users
from .drift import drifted_latent
from .relevance import sample_clicks
from .retrieval import retrieve_candidates

HISTORY_LEN = 40


def sample_history(
    user_index: int, users: Users, catalog: Catalog, rng: np.random.Generator, epoch: int = 0,
    history_len: int = HISTORY_LEN, n_candidate_rounds: int = 6,
) -> np.ndarray:
    """Clicked item ids from `n_candidate_rounds` independent retrieval draws at the
    given epoch's (possibly drifted) true latent, kept up to `history_len` most recent
    (last-drawn-first is not tracked; order does not matter to a mean-pooled tower)."""
    user_latent = drifted_latent(users.user_latent[user_index], user_index, epoch)
    clicked = []
    for _ in range(n_candidate_rounds):
        candidates = retrieve_candidates(user_index, users, catalog, rng, n_candidates=256)
        item_latents = catalog.item_latent[candidates]
        item_quality = catalog.item_quality[candidates]
        clicks = sample_clicks(rng, user_latent, item_latents, item_quality)
        clicked.extend(candidates[clicks.astype(bool)].tolist())
        if len(clicked) >= history_len:
            break
    if not clicked:
        # Extremely unlucky draw with no clicks at all; fall back to one candidate so the
        # tower always has something to pool, disclosed rather than crashing.
        candidates = retrieve_candidates(user_index, users, catalog, rng, n_candidates=1)
        clicked = candidates.tolist()
    return np.array(clicked[:history_len], dtype=np.int64)
