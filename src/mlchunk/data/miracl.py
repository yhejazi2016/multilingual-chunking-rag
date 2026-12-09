"""MIRACL: rebuild full Wikipedia articles from passages and build a fixed-size sub-corpus.

MIRACL docids look like ``<article_id>#<passage_no>`` and the corpus shards
are sorted by numeric article id. We

1. sample ``n_queries`` dev queries that have at least one relevant passage,
2. stream the corpus shards and keep (a) every article that contains a judged
   passage for those queries and (b) a deterministic hash-sample of other
   articles as distractors,
3. concatenate each article's passages (in passage order, joined by a blank
   line) and record every passage's character span,
4. top the corpus up with distractor articles until ``target_passages``.

Relevance is stored as gold *spans* (the original relevant passages), not as
chunk ids, so any chunking strategy can be evaluated by projection.

Restricting ``shards`` (e.g. for a quick English run) keeps only queries whose
judged articles all live in those shards. That is a biased sample (shards are
ordered by article id, i.e. roughly by article age); say so when reporting.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from ..schema import Article, RelevantSpan, Span

CORPUS_REPO = "miracl/miracl-corpus"
TOPICS_REPO = "miracl/miracl"
SEP = "\n\n"


def _article_of(docid: str) -> str:
    return docid.split("#")[0]


def _passage_no(docid: str) -> int:
    return int(docid.split("#")[1])


def list_shards(lang: str) -> list[str]:
    files = HfApi().list_repo_files(CORPUS_REPO, repo_type="dataset")
    shards = [f for f in files if f.startswith(f"miracl-corpus-v1.0-{lang}/") and f.endswith(".jsonl.gz")]
    return sorted(shards, key=lambda f: int(f.rsplit("-", 1)[1].split(".")[0]))


def load_topics_qrels(lang: str, split: str, cache_dir: str | None = None):
    base = f"miracl-v1.0-{lang}"
    tpath = hf_hub_download(TOPICS_REPO, f"{base}/topics/topics.{base}-{split}.tsv", repo_type="dataset", cache_dir=cache_dir)
    qpath = hf_hub_download(TOPICS_REPO, f"{base}/qrels/qrels.{base}-{split}.tsv", repo_type="dataset", cache_dir=cache_dir)
    topics = {}
    with open(tpath, encoding="utf-8") as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t", 1)
            topics[qid] = text
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(qpath, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = int(rel)
    return topics, dict(qrels)


def shard_first_articles(lang: str, shards: list[str], cache_file: Path | None = None) -> list[int]:
    """Numeric article id of the first record in each shard (via a small HTTP range read)."""
    if cache_file and cache_file.exists():
        return json.loads(cache_file.read_text())
    import requests
    from huggingface_hub import hf_hub_url
    firsts = []
    for s in shards:
        r = requests.get(hf_hub_url(CORPUS_REPO, s, repo_type="dataset"), headers={"Range": "bytes=0-65535"}, timeout=60)
        r.raise_for_status()
        with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as g:
            try:
                first = g.readline()
            except EOFError:
                first = g.readline()
        firsts.append(int(_article_of(json.loads(first)["docid"])))
    if firsts != sorted(firsts):
        raise RuntimeError("MIRACL shards are not sorted by article id; shard restriction is unsafe")
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(firsts))
    return firsts


def _shard_index(article_id: str, firsts: list[int]) -> int:
    import bisect
    return bisect.bisect_right(firsts, int(article_id)) - 1


def _keep_distractor(article_id: str, seed: int, rate: float) -> bool:
    h = int(hashlib.sha1(f"{seed}:{article_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def build(lang: str, split: str = "dev", n_queries: int = 300, target_passages: int = 100_000,
          seed: int = 13, shards: list[int] | None = None, distractor_rate: float | None = None,
          approx_corpus_passages: int | None = None, cache_dir: str | None = None,
          work_dir: Path | None = None, log=print):
    topics, qrels = load_topics_qrels(lang, split, cache_dir)
    all_shards = list_shards(lang)
    use = all_shards if shards is None else [all_shards[i] for i in shards]
    candidates = sorted(q for q in qrels if q in topics and any(r > 0 for r in qrels[q].values()))
    if shards is not None:
        firsts = shard_first_articles(lang, all_shards, (work_dir / f"miracl_{lang}_shards.json") if work_dir else None)
        allowed = set(shards)
        candidates = [q for q in candidates
                      if all(_shard_index(_article_of(d), firsts) in allowed for d, r in qrels[q].items() if r > 0)]
        log(f"[{lang}] {len(candidates)} queries have all relevant articles inside shards {shards}")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(candidates, min(n_queries, len(candidates))))
    needed = {_article_of(d) for q in chosen for d in qrels[q]}

    if distractor_rate is None:
        total = approx_corpus_passages or 2_000_000
        if shards is not None:
            total = total * len(use) / len(all_shards)
        distractor_rate = min(1.0, 3.0 * target_passages / max(1, total))

    passages: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)  # article -> no -> (title, text)
    for s in use:
        path = hf_hub_download(CORPUS_REPO, s, repo_type="dataset", cache_dir=cache_dir)
        log(f"[{lang}] reading {s}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                a = _article_of(r["docid"])
                if a in needed or _keep_distractor(a, seed, distractor_rate):
                    passages[a][_passage_no(r["docid"])] = (r["title"], r["text"])

    def make_article(a: str) -> Article:
        parts, units, pos, title = [], [], 0, ""
        for no in sorted(passages[a]):
            title, text = passages[a][no]
            if parts:
                pos += len(SEP)
            units.append(Span(f"{a}#{no}", pos, pos + len(text)))
            parts.append(text)
            pos += len(text)
        return Article(a, title, SEP.join(parts), units)

    articles = [make_article(a) for a in sorted(needed) if a in passages]
    n_pass = sum(len(x.units) for x in articles)
    distractors = sorted(a for a in passages if a not in needed)
    rng.shuffle(distractors)
    for a in distractors:
        if n_pass >= target_passages:
            break
        art = make_article(a)
        articles.append(art)
        n_pass += len(art.units)

    span_of = {u.unit_id: (art.article_id, u.start, u.end) for art in articles for u in art.units}
    gold: dict[str, list[RelevantSpan]] = {}
    missing = 0
    for q in chosen:
        spans = []
        for d, rel in qrels[q].items():
            if rel > 0:
                if d in span_of:
                    a, s, e = span_of[d]
                    spans.append(RelevantSpan(a, s, e, rel))
                else:
                    missing += 1
        if spans:
            gold[q] = spans
    queries = {q: topics[q] for q in gold}
    meta = {"dataset": "miracl", "lang": lang, "split": split, "seed": seed, "shards": shards,
            "n_queries": len(queries), "n_articles": len(articles), "n_passages": n_pass,
            "n_needed_articles": len(needed), "distractor_rate": distractor_rate,
            "relevant_passages_missing_from_corpus": missing}
    log(f"[{lang}] {meta}")
    return articles, queries, gold, meta
