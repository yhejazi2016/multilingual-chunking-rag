from __future__ import annotations

import json
from pathlib import Path

from ..schema import Article, RelevantSpan


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save_prepared(out_dir: Path, articles: list[Article], queries: dict[str, str],
                  gold: dict[str, list[RelevantSpan]], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "articles.jsonl", (a.to_json() for a in articles))
    write_jsonl(out_dir / "queries.jsonl", ({"qid": q, "text": t} for q, t in queries.items()))
    write_jsonl(out_dir / "gold.jsonl", ({"qid": q, "spans": [g.__dict__ for g in gs]} for q, gs in gold.items()))
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_prepared(d: Path) -> tuple[list[Article], dict[str, str], dict[str, list[RelevantSpan]], dict]:
    articles = [Article.from_json(r) for r in read_jsonl(d / "articles.jsonl")]
    queries = {r["qid"]: r["text"] for r in read_jsonl(d / "queries.jsonl")}
    gold = {r["qid"]: [RelevantSpan(**g) for g in r["spans"]] for r in read_jsonl(d / "gold.jsonl")}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return articles, queries, gold, meta
