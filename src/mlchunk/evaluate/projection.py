"""Project gold spans (MIRACL passages, MLQA answers) onto chunks by character overlap.

A chunk c is relevant to a gold span g if they are in the same article and

    overlap(c, g) >= threshold * min(len(c), len(g))

so a chunk counts if it covers most of the passage *or* lies mostly inside it.
With threshold = 1.0 and a short answer span this means "the chunk contains
the whole answer". The chunk's grade is the max grade of the spans it matches.
"""
from __future__ import annotations

from collections import defaultdict

from ..schema import Chunk, RelevantSpan


def overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def project_qrels(chunks: list[Chunk], gold: dict[str, list[RelevantSpan]], threshold: float
                  ) -> tuple[dict[str, dict[str, int]], dict]:
    by_article: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_article[c.article_id].append(c)
    qrels: dict[str, dict[str, int]] = {}
    n_spans = n_spans_hit = 0
    for qid, spans in gold.items():
        rel: dict[str, int] = {}
        for g in spans:
            if g.grade <= 0:
                continue
            n_spans += 1
            hit = False
            for c in by_article.get(g.article_id, []):
                ov = overlap(c.start, c.end, g.start, g.end)
                if ov > 0 and ov >= threshold * min(c.end - c.start, g.end - g.start):
                    rel[c.chunk_id] = max(rel.get(c.chunk_id, 0), g.grade)
                    hit = True
            n_spans_hit += hit
        if rel:
            qrels[qid] = rel
    stats = {"gold_spans": n_spans, "gold_spans_projected": n_spans_hit,
             "projection_rate": (n_spans_hit / n_spans) if n_spans else float("nan"),
             "queries_with_relevant_chunk": len(qrels), "queries": len(gold)}
    return qrels, stats


def article_qrels(gold: dict[str, list[RelevantSpan]]) -> dict[str, dict[str, int]]:
    """Article-level labels: identical for every chunking strategy, so scores are directly comparable."""
    out: dict[str, dict[str, int]] = {}
    for qid, spans in gold.items():
        rel: dict[str, int] = {}
        for g in spans:
            if g.grade > 0:
                rel[g.article_id] = max(rel.get(g.article_id, 0), g.grade)
        if rel:
            out[qid] = rel
    return out
