"""MLQA (parallel extractive QA) turned into a small multi-paragraph retrieval task.

Contexts from the same Wikipedia article (same title) are concatenated into
one document so that chunking actually matters. The gold span for a question
is its answer span; with projection threshold 1.0 a chunk is relevant iff it
contains the whole answer.

Titles are only in the original release (MLQA_V1.zip, SQuAD format). The
Hugging Face parquet copy has no titles; if the zip cannot be downloaded we
fall back to it and every context becomes its own short document (logged),
which weakens the chunking comparison.

Question ids are shared across languages and the *questions* are human
translations, so ``parallel_questions`` uses them to estimate phi_L. (MLQA
contexts are not translations of each other - only one sentence in each is
aligned - so they must not be used for phi.)
"""
from __future__ import annotations

import random
from collections import defaultdict

import pandas as pd
from huggingface_hub import hf_hub_download

from ..schema import Article, RelevantSpan, Span

REPO = "facebook/mlqa"
REVISION = "refs/convert/parquet"
SEP = "\n\n"


ZIP_URL = "https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip"


def _load_original(lang: str, split: str, cache_dir: str | None) -> pd.DataFrame:
    import io
    import json
    import zipfile
    from pathlib import Path

    import requests
    zpath = Path(cache_dir or Path.home() / ".cache" / "mlchunk") / "MLQA_V1.zip"
    if not zpath.exists():
        zpath.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(ZIP_URL, timeout=300)
        r.raise_for_status()
        zpath.write_bytes(r.content)
    name = f"MLQA_V1/{'dev' if split == 'validation' else split}/{'dev' if split == 'validation' else split}-context-{lang}-question-{lang}.json"
    with zipfile.ZipFile(zpath) as z:
        data = json.load(io.TextIOWrapper(z.open(name), encoding="utf-8"))["data"]
    rows = []
    for art in data:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                rows.append({"title": art["title"], "context": para["context"], "question": qa["question"], "id": qa["id"],
                             "answers": {"answer_start": [a["answer_start"] for a in qa["answers"]],
                                         "text": [a["text"] for a in qa["answers"]]}})
    return pd.DataFrame(rows)


def load_frame(lang: str, split: str = "test", cache_dir: str | None = None, log=print) -> pd.DataFrame:
    try:
        return _load_original(lang, split, cache_dir)
    except Exception as e:  # noqa: BLE001
        log(f"[mlqa-{lang}] original release unavailable ({type(e).__name__}); using HF parquet without titles")
    path = hf_hub_download(REPO, f"mlqa.{lang}.{lang}/{split}/0000.parquet", repo_type="dataset",
                           revision=REVISION, cache_dir=cache_dir)
    df = pd.read_parquet(path)
    df["title"] = df["context"]  # no titles: each context is its own document
    return df


def build(lang: str, split: str = "test", n_queries: int = 300, max_articles: int | None = None,
          seed: int = 13, cache_dir: str | None = None, log=print):
    df = load_frame(lang, split, cache_dir, log)
    contexts: dict[str, list[str]] = defaultdict(list)
    for title, ctx in zip(df["title"], df["context"]):
        if ctx not in contexts[title]:
            contexts[title].append(ctx)
    titles = sorted(contexts)
    rng = random.Random(seed)
    if max_articles:
        titles = sorted(rng.sample(titles, min(max_articles, len(titles))))
    articles, where = [], {}
    for i, t in enumerate(titles):
        aid, parts, units, pos = f"mlqa{i}", [], [], 0
        for j, ctx in enumerate(contexts[t]):
            if parts:
                pos += len(SEP)
            units.append(Span(f"{aid}#{j}", pos, pos + len(ctx)))
            where[(t, ctx)] = (aid, pos)
            parts.append(ctx)
            pos += len(ctx)
        articles.append(Article(aid, t, SEP.join(parts), units))
    rows = [r for r in df.itertuples() if (r.title, r.context) in where]
    rng.shuffle(rows)
    queries, gold = {}, {}
    for r in rows[:n_queries]:
        aid, off = where[(r.title, r.context)]
        ans = r.answers
        start, text = int(ans["answer_start"][0]), ans["text"][0]
        queries[r.id] = r.question
        gold[r.id] = [RelevantSpan(aid, off + start, off + start + len(text), 1)]
    meta = {"dataset": "mlqa", "lang": lang, "split": split, "seed": seed, "n_queries": len(queries),
            "n_articles": len(articles), "n_passages": sum(len(a.units) for a in articles)}
    log(f"[mlqa-{lang}] {meta}")
    return articles, queries, gold, meta


def parallel_questions(langs: list[str], split: str = "test", n: int = 1000, seed: int = 13,
                       cache_dir: str | None = None) -> dict[str, list[str]]:
    """Human-translated questions aligned by MLQA id: {lang: [question_1, ..., question_n]}."""
    frames = {l: load_frame(l, split, cache_dir).drop_duplicates("id").set_index("id") for l in langs}
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    rng = random.Random(seed)
    ids = rng.sample(common, min(n, len(common)))
    return {l: [frames[l].loc[i, "question"] for i in ids] for l in langs}
