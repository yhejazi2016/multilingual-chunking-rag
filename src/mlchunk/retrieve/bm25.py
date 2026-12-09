"""BM25 baseline (rank_bm25 Okapi) over the same chunks, independent of any embedding model."""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from ..preprocess.arabic_normalize import simple_words


def search(chunk_texts: list[str], queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    bm25 = BM25Okapi([simple_words(t) or ["<empty>"] for t in chunk_texts])
    k = min(k, len(chunk_texts))
    all_s, all_i = [], []
    for q in queries:
        s = bm25.get_scores(simple_words(q))
        ids = np.argsort(-s, kind="stable")[:k]
        all_s.append(s[ids])
        all_i.append(ids)
    return np.array(all_s), np.array(all_i)
