#!/usr/bin/env python
"""Mean pairwise cosine similarity between chunk vectors of the same article, per strategy.

    python scripts/chunk_similarity.py cache

High values mean the chunks of an article are hard to tell apart in embedding space.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir", type=Path)
    a = ap.parse_args()
    for emb in sorted(a.cache_dir.glob("*/*/*/*/*/emb.npy")):
        d = emb.parent
        E = np.load(emb)
        groups = collections.defaultdict(list)
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                groups[json.loads(line)["article_id"]].append(i)
        sims = []
        for ix in groups.values():
            if len(ix) > 1:
                S = E[ix] @ E[ix].T
                n = len(ix)
                sims.append((S.sum() - n) / (n * n - n))
        dataset = d.parts[-5]
        print(f"{dataset:<12} {d.name:<32} articles={len(sims):>4}  mean within-article cosine={np.mean(sims):.3f}")
