"""nDCG@k and Recall@k (linear gain, as in trec_eval / ranx). Unit-tested against ranx."""
from __future__ import annotations

import math

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def _ranked(scores: dict[str, float]) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def ndcg_at_k(run: dict[str, float], rel: dict[str, int], k: int) -> float:
    ranked = _ranked(run)[:k]
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked))
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(run: dict[str, float], rel: dict[str, int], k: int) -> float:
    positives = {d for d, g in rel.items() if g > 0}
    if not positives:
        return 0.0
    return len(positives & set(_ranked(run)[:k])) / len(positives)


METRICS = {"ndcg": ndcg_at_k, "recall": recall_at_k}


def parse_metric(name: str) -> tuple[str, int]:
    base, k = name.split("@")
    return base, int(k)


def evaluate(run: Run, qrels: Qrels, metrics: list[str]) -> dict[str, dict[str, float]]:
    """Per-query scores for queries in ``qrels`` (missing run entries score 0)."""
    per_query: dict[str, dict[str, float]] = {m: {} for m in metrics}
    for m in metrics:
        base, k = parse_metric(m)
        fn = METRICS[base]
        for qid, rel in qrels.items():
            per_query[m][qid] = fn(run.get(qid, {}), rel, k)
    return per_query


def mean(d: dict[str, float]) -> float:
    return sum(d.values()) / len(d) if d else float("nan")


def to_article_run(run: Run, chunk_to_article: dict[str, str]) -> Run:
    """MaxP aggregation: an article's score is the best score of any of its retrieved chunks."""
    out: Run = {}
    for qid, scores in run.items():
        agg: dict[str, float] = {}
        for cid, s in scores.items():
            a = chunk_to_article[cid]
            if s > agg.get(a, -math.inf):
                agg[a] = s
        out[qid] = agg
    return out
