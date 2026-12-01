#!/usr/bin/env python
# Trains the cached-user-embedding variant (UserSequenceTower + its own ItemTower and
# Reranker) and saves them next to the originals under a cached_user_ prefix. The
# original artifacts/*.pt are untouched.
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog, build_users
from feed_ranking.training_cached_user import train_cached_reranker, train_cached_towers

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    t0 = time.time()
    catalog = build_catalog()
    users = build_users()
    print(f"built catalog/users in {time.time() - t0:.1f}s")

    t0 = time.time()
    user_tower, item_tower = train_cached_towers(catalog, users, steps=300, batch_users=24, items_per_user=64)
    print(f"trained cached-user-embedding pre-ranker in {time.time() - t0:.1f}s")

    t0 = time.time()
    reranker = train_cached_reranker(catalog, users, user_tower, item_tower, steps=1200, batch_users=24, items_per_user=64)
    print(f"trained cached-user reranker in {time.time() - t0:.1f}s")

    torch.save(user_tower.state_dict(), ARTIFACTS / "cached_user_tower.pt")
    torch.save(item_tower.state_dict(), ARTIFACTS / "cached_item_tower.pt")
    torch.save(reranker.state_dict(), ARTIFACTS / "cached_reranker.pt")
    print(f"saved to {ARTIFACTS}")


if __name__ == "__main__":
    main()
