#!/usr/bin/env python
# The query-conditioned twin of export_for_java.py. Writes to export_search/ rather than
# export/ so the feed benchmark's export is untouched; the Java serving tier needs no
# changes at all, because UserTower.java and DataLoader.java already accept a
# variable-length category/weight array per request (a query's single intent category is
# just a length-1 case of the same contract a user's five affinity categories used).
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feed_ranking.catalog import build_catalog
from feed_ranking.queries import build_item_tokens, build_queries
from feed_ranking.reranker import Reranker
from feed_ranking.search_cascade import item_embeddings, query_embedding
from feed_ranking.search_retrieval import hybrid_retrieve_candidates
from feed_ranking.towers import ItemTower, UserTower

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
EXPORT_DIR = Path(__file__).resolve().parents[1] / "export_search"
N_BENCHMARK_QUERIES = 50
N_CANDIDATES = 2000
SEED = 20261101


def write_linear_stack(path: Path, state_dict: dict, layer_names: list[str]) -> None:
    with path.open("w") as f:
        f.write(f"{len(layer_names)}\n")
        for name in layer_names:
            weight = state_dict[f"{name}.weight"].numpy()
            bias = state_dict[f"{name}.bias"].numpy()
            f.write(f"{weight.shape[0]} {weight.shape[1]}\n")
            for row in weight:
                f.write(" ".join(f"{x:.8f}" for x in row) + "\n")
            f.write(" ".join(f"{x:.8f}" for x in bias) + "\n")


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    with path.open("w") as f:
        f.write(f"{matrix.shape[0]} {matrix.shape[1]}\n")
        for row in matrix:
            f.write(" ".join(f"{x:.8f}" for x in row) + "\n")


def main() -> None:
    EXPORT_DIR.mkdir(exist_ok=True)
    catalog = build_catalog()
    item_tokens = build_item_tokens(catalog)
    queries = build_queries(catalog, item_tokens)

    query_tower = UserTower()
    item_tower = ItemTower()
    reranker = Reranker()
    query_tower.load_state_dict(torch.load(ARTIFACTS / "search_query_tower.pt", weights_only=True))
    item_tower.load_state_dict(torch.load(ARTIFACTS / "search_item_tower.pt", weights_only=True))
    reranker.load_state_dict(torch.load(ARTIFACTS / "search_reranker.pt", weights_only=True))
    query_tower.eval(); item_tower.eval(); reranker.eval()

    sd = query_tower.state_dict()
    write_matrix(EXPORT_DIR / "user_tower_category_embedding.txt", sd["category_emb.weight"].numpy())
    write_linear_stack(EXPORT_DIR / "user_tower_mlp.txt", sd, ["mlp.0", "mlp.2"])

    sd = reranker.state_dict()
    write_linear_stack(EXPORT_DIR / "reranker_mlp.txt", sd, ["net.0", "net.2", "net.4"])

    rng = np.random.default_rng(SEED)
    cats = torch.as_tensor(catalog.item_category, dtype=torch.long)
    with torch.no_grad():
        all_embs = item_tower(cats)

    n_queries = len(queries.target_item)
    benchmark_queries = rng.choice(n_queries, size=N_BENCHMARK_QUERIES, replace=False)

    requests_lines = []
    with (EXPORT_DIR / "candidate_embeddings.tsv").open("w") as emb_file:
        for req_index, q in enumerate(benchmark_queries):
            q = int(q)
            q_emb = query_embedding(query_tower, queries, catalog, q)
            candidates = hybrid_retrieve_candidates(q, queries, item_tokens, q_emb, all_embs, rng, n_candidates=N_CANDIDATES)
            with torch.no_grad():
                cand_embs = item_embeddings(item_tower, catalog, candidates).numpy()
            cand_quality = catalog.item_quality[candidates]
            for item_id, emb, quality in zip(candidates.tolist(), cand_embs, cand_quality.tolist()):
                emb_file.write(f"{req_index}\t{item_id}\t{quality:.6f}\t" + " ".join(f"{x:.6f}" for x in emb) + "\n")

            category = int(catalog.item_category[queries.target_item[q]])
            ids = " ".join(str(i) for i in candidates.tolist())
            requests_lines.append(f"{req_index}\t{q}\t{category}\t1.00000000\t{ids}")

    (EXPORT_DIR / "benchmark_requests.tsv").write_text("\n".join(requests_lines) + "\n")
    print(f"exported query tower, reranker, and {len(requests_lines)} benchmark requests to {EXPORT_DIR}")


if __name__ == "__main__":
    main()
