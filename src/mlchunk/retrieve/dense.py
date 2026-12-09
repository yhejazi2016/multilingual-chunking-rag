"""Exact inner-product search (FAISS IndexFlatIP if installed, NumPy otherwise)."""
from __future__ import annotations

import numpy as np


def search(doc_emb: np.ndarray, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, doc_emb.shape[0])
    try:
        import faiss
        index = faiss.IndexFlatIP(doc_emb.shape[1])
        index.add(np.ascontiguousarray(doc_emb, dtype=np.float32))
        scores, ids = index.search(np.ascontiguousarray(query_emb, dtype=np.float32), k)
        return scores, ids
    except ImportError:
        sims = query_emb @ doc_emb.T
        ids = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, ids, axis=1)
        order = np.argsort(-part, axis=1)
        return np.take_along_axis(part, order, axis=1), np.take_along_axis(ids, order, axis=1)
