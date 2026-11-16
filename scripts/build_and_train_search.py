#!/usr/bin/env python
# Builds the full-scale catalog, item tokens, and query set, trains the query tower, item
# tower, production reranker, and a deliberately undertrained shadow-candidate reranker,
# and saves everything to artifacts/search_*.pt. Mirrors build_and_train.py's structure.
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries
from feed_ranking.search_training import train_reranker, train_towers

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    t0 = time.time()
    catalog = build_catalog()
    item_tokens = build_item_tokens(catalog)
    queries = build_queries(catalog, item_tokens)
    print(f"built catalog ({len(catalog.item_category)} items) and {len(queries.target_item)} queries in {time.time()-t0:.1f}s")

    t0 = time.time()
    query_tower, item_tower = train_towers(catalog, queries, item_tokens, steps=300)
    print(f"trained towers in {time.time()-t0:.1f}s")

    t0 = time.time()
    reranker = train_reranker(catalog, queries, item_tokens, query_tower, item_tower, steps=1200)
    print(f"trained production reranker in {time.time()-t0:.1f}s")

    t0 = time.time()
    shadow_reranker = train_reranker(
        catalog, queries, item_tokens, query_tower, item_tower, steps=150, seed=99
    )
    print(f"trained shadow (undertrained) reranker in {time.time()-t0:.1f}s")

    torch.save(query_tower.state_dict(), ARTIFACTS / "search_query_tower.pt")
    torch.save(item_tower.state_dict(), ARTIFACTS / "search_item_tower.pt")
    torch.save(reranker.state_dict(), ARTIFACTS / "search_reranker.pt")
    torch.save(shadow_reranker.state_dict(), ARTIFACTS / "search_shadow_reranker.pt")
    print("saved artifacts/search_*.pt")


if __name__ == "__main__":
    main()
