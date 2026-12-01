#!/usr/bin/env python
# Exports the cached-user-embedding variant for the Java serving tier: item tower and
# reranker weights in the same plain-text format export_for_java.py already uses, plus
# the precomputed user embeddings themselves (not tower weights) for the benchmark
# users, computed once from each user's sampled history at epoch 0. The Java side reads
# these as a flat lookup table and never runs a user-tower forward pass at request time,
# which is the literal thing this extension adds.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog, build_users
from feed_ranking.reranker import Reranker
from feed_ranking.retrieval import retrieve_candidates
from feed_ranking.towers import ItemTower
from feed_ranking.user_history import sample_history
from feed_ranking.user_sequence_tower import UserSequenceTower, single_user_embedding
from scripts.export_for_java import write_linear_stack, write_matrix

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
EXPORT_DIR = Path(__file__).resolve().parents[1] / "export_cached_user"
N_BENCHMARK_USERS = 50
N_CANDIDATES = 2000
SEED = 20261128


def main() -> None:
    EXPORT_DIR.mkdir(exist_ok=True)
    catalog = build_catalog()
    users = build_users()

    user_tower = UserSequenceTower()
    item_tower = ItemTower()
    reranker = Reranker()
    user_tower.load_state_dict(torch.load(ARTIFACTS / "cached_user_tower.pt", weights_only=True))
    item_tower.load_state_dict(torch.load(ARTIFACTS / "cached_item_tower.pt", weights_only=True))
    reranker.load_state_dict(torch.load(ARTIFACTS / "cached_reranker.pt", weights_only=True))
    user_tower.eval(); item_tower.eval(); reranker.eval()

    sd = reranker.state_dict()
    write_linear_stack(EXPORT_DIR / "reranker_mlp.txt", sd, ["net.0", "net.2", "net.4"])

    rng = np.random.default_rng(SEED)
    n_users = len(users.top_categories)
    benchmark_users = rng.choice(n_users, size=N_BENCHMARK_USERS, replace=False)

    from feed_ranking.cascade import item_embeddings as compute_item_embeddings

    requests_lines = []
    user_emb_lines = []
    with (EXPORT_DIR / "candidate_embeddings.tsv").open("w") as emb_file:
        for req_index, u in enumerate(benchmark_users):
            u = int(u)
            history = sample_history(u, users, catalog, rng, epoch=0)
            user_emb = single_user_embedding(user_tower, catalog, history).numpy()
            user_emb_lines.append(f"{u}\t" + " ".join(f"{x:.8f}" for x in user_emb))

            candidates = retrieve_candidates(u, users, catalog, rng, n_candidates=N_CANDIDATES)
            with torch.no_grad():
                cand_embs = compute_item_embeddings(item_tower, catalog, candidates).numpy()
            cand_quality = catalog.item_quality[candidates]
            for item_id, emb, quality in zip(candidates.tolist(), cand_embs, cand_quality.tolist()):
                emb_file.write(f"{req_index}\t{item_id}\t{quality:.6f}\t" + " ".join(f"{x:.6f}" for x in emb) + "\n")

            ids = " ".join(str(i) for i in candidates.tolist())
            requests_lines.append(f"{req_index}\t{u}\t{ids}")

    (EXPORT_DIR / "benchmark_requests.tsv").write_text("\n".join(requests_lines) + "\n")
    (EXPORT_DIR / "user_embeddings.txt").write_text("\n".join(user_emb_lines) + "\n")
    print(f"exported cached-user embeddings, item tower, reranker, and {len(requests_lines)} "
          f"benchmark requests to {EXPORT_DIR}")


if __name__ == "__main__":
    main()
