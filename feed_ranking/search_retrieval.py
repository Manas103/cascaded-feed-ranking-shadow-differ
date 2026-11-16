# Query-conditioned retrieval: this is the piece retrieval.py's category index never had
# to do, because a feed has no query. Two independent recall paths are unioned, which is
# "hybrid lexical and embedding recall" as a design, not a slogan:
#   - lexical: an inverted token index, exact term overlap, zero learned parameters, can
#     find an item an embedding has never learned to associate with this query;
#   - embedding: a brute-force dot product of the query's tower embedding against every
#     cached item embedding in the catalog (1,000,000 x 32 floats, a few milliseconds on
#     this machine; see README for why brute force is the honest word here rather than
#     "ANN" for a catalog this size), which can find an item that shares no token at all
#     but is latently similar.
# Either path alone misses real candidates the other finds; the union is what retrieval.py
# never needed and this cascade does.
from __future__ import annotations

import numpy as np
import torch

from .catalog import Catalog
from .queries import ItemTokens, Queries

EMBEDDING_RECALL_SIZE = 1200


def lexical_candidates(query_index: int, queries: Queries, item_tokens: ItemTokens) -> np.ndarray:
    parts = [
        item_tokens.inverted_index[int(tok)]
        for tok in queries.tokens[query_index]
        if int(tok) in item_tokens.inverted_index
    ]
    if not parts:
        return np.empty((0,), dtype=np.int64)
    return np.unique(np.concatenate(parts))


def embedding_recall_candidates(
    query_emb: torch.Tensor, all_item_embeddings: torch.Tensor, n: int = EMBEDDING_RECALL_SIZE
) -> np.ndarray:
    with torch.no_grad():
        scores = all_item_embeddings @ query_emb
        n = min(n, scores.shape[0])
        top = torch.topk(scores, n).indices.numpy()
    return top.astype(np.int64)


def hybrid_retrieve_candidates(
    query_index: int,
    queries: Queries,
    item_tokens: ItemTokens,
    query_emb: torch.Tensor,
    all_item_embeddings: torch.Tensor,
    rng: np.random.Generator,
    n_candidates: int = 2000,
) -> np.ndarray:
    lexical = lexical_candidates(query_index, queries, item_tokens)
    embedding = embedding_recall_candidates(query_emb, all_item_embeddings, n=EMBEDDING_RECALL_SIZE)
    union = np.unique(np.concatenate([lexical, embedding]))
    if len(union) <= n_candidates:
        return union
    return rng.choice(union, size=n_candidates, replace=False)
