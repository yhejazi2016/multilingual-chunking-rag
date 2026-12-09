"""End-to-end experiment: prepare -> chunk -> project labels -> embed -> retrieve -> evaluate.

Every stage writes to disk; re-running skips stages whose outputs exist.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .chunking.base import build_chunker, chunk_article, size_for_language
from .config import ROOT
from .data.io import load_prepared, save_prepared, write_jsonl
from .evaluate.metrics import evaluate, mean, to_article_run
from .evaluate.projection import article_qrels, project_qrels
from .preprocess.arabic_normalize import NormConfig, normalize
from .retrieve import bm25 as bm25_mod
from .retrieve import dense


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


def prepare(dcfg: dict, data_root: Path, seed: int, log=print) -> Path:
    keys = {k: v for k, v in dcfg.items() if k not in ("normalize", "projection_threshold", "name")}
    out = data_root / f"{dcfg['name']}__{_hash({**keys, 'seed': seed})}"
    if (out / "meta.json").exists():
        return out
    if dcfg["dataset"] == "miracl":
        from .data import miracl
        arts, qs, gold, meta = miracl.build(
            dcfg["lang"], dcfg.get("split", "dev"), dcfg.get("n_queries", 300), dcfg.get("target_passages", 100_000),
            seed, dcfg.get("shards"), dcfg.get("distractor_rate"), dcfg.get("approx_corpus_passages"),
            work_dir=data_root, log=log)
    elif dcfg["dataset"] == "mlqa":
        from .data import mlqa
        arts, qs, gold, meta = mlqa.build(dcfg["lang"], dcfg.get("split", "test"), dcfg.get("n_queries", 300),
                                          dcfg.get("max_articles"), seed, log=log)
    else:
        raise ValueError(dcfg["dataset"])
    save_prepared(out, arts, qs, gold, {**meta, "config": dcfg})
    return out


def _chunk_stats(chunks, tokenizer) -> dict:
    sample = chunks[:: max(1, len(chunks) // 2000)]
    toks = [len(tokenizer(c.text, add_special_tokens=False)["input_ids"]) for c in sample]
    words = [len(c.text.split()) for c in sample]
    q = lambda a, p: float(np.percentile(a, p)) if a else float("nan")
    return {"n_chunks": len(chunks), "tokens_mean": float(np.mean(toks)) if toks else float("nan"),
            "tokens_p10": q(toks, 10), "tokens_p90": q(toks, 90),
            "words_mean": float(np.mean(words)) if words else float("nan")}


def run(exp: dict, log=print) -> Path:
    seed = exp.get("seed", 13)
    np.random.seed(seed)
    out_dir = ROOT / exp.get("output_dir", f"results/{exp['name']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / exp.get("data_dir", "data")
    cache_root = ROOT / exp.get("cache_dir", "cache")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(exp, allow_unicode=True, sort_keys=False), encoding="utf-8")
    metrics_names = exp.get("metrics", ["ndcg@10", "recall@100"])
    top_k = exp.get("top_k", 100)
    phi = exp.get("phi")
    mcfg = exp["model_cfg"]

    from .embed.encoder import DenseEncoder
    enc = DenseEncoder(mcfg["path"], pooling=mcfg.get("pooling", "cls"), max_length=mcfg.get("max_length", 512),
                       late_max_length=mcfg.get("late_max_length", 8192),
                       late_window_overlap=mcfg.get("late_window_overlap", 512),
                       batch_size=mcfg.get("batch_size", 16))
    tok = enc.tokenizer
    rows, per_query, sanity = [], {}, {}

    for dcfg in exp["data_cfgs"]:
        lang, dname = dcfg["lang"], dcfg["name"]
        pdir = prepare(dcfg, data_root, seed, log)
        articles, queries, gold, meta = load_prepared(pdir)
        norm = NormConfig.from_dict(dcfg.get("normalize"))
        thr = dcfg.get("projection_threshold", 0.5)
        qids = sorted(queries)
        qtexts = [normalize(queries[q], norm) for q in qids]
        ckey = cache_root / dname / pdir.name / mcfg["name"] / _hash(norm.__dict__)
        ckey.mkdir(parents=True, exist_ok=True)
        qfile = ckey / "queries.npy"
        if qfile.exists():
            qemb = np.load(qfile)
        else:
            qemb = enc.encode(qtexts)
            np.save(qfile, qemb)
        # Late-chunk vectors are means of token states, while BGE-M3 is trained with CLS pooling. The main late
        # system uses the model's normal (CLS) query vectors; the "+meanq" ablation uses mean-pooled queries.
        qfile_mean = ckey / "queries_mean.npy"
        if qfile_mean.exists():
            qemb_mean = np.load(qfile_mean)
        else:
            qemb_mean = enc.encode(qtexts, pooling="mean")
            np.save(qfile_mean, qemb_mean)
        a_qrels = article_qrels(gold)
        sanity[dname] = {"data": meta, "chunkers": {}}
        log(f"== {dname}: {len(articles)} articles, {len(qids)} queries")

        for ccfg in exp["chunker_cfgs"]:
            size = size_for_language(exp.get("chunk_size", 256), lang, exp.get("size_mode", "raw"), phi)
            chunker = build_chunker(ccfg, size)
            t0 = time.time()
            chunks, per_article = [], []
            for a in articles:
                cs, ntext, nspans = chunk_article(a, chunker, tok, norm)
                chunks.extend(cs)
                per_article.append((a, ntext, nspans))
            qrels, pstats = project_qrels(chunks, gold, thr)
            cstats = _chunk_stats(chunks, tok)
            sanity[dname]["chunkers"][ccfg["name"]] = {"size": size, **pstats, **cstats}
            log(f"   {ccfg['name']:<14} size={size} chunks={len(chunks)} projection={pstats['projection_rate']:.3f}")
            sub = ckey / f"{ccfg['name']}_{size}_{_hash(ccfg)}"
            sub.mkdir(parents=True, exist_ok=True)
            write_jsonl(sub / "chunks.jsonl", (c.__dict__ for c in chunks))
            efile = sub / "emb.npy"
            if efile.exists():
                demb = np.load(efile)
                t_embed = json.loads((sub / "timing.json").read_text())["embed_seconds"]
            else:
                t1 = time.time()
                if chunker.late:
                    saved = enc.late_max_length
                    if chunker.late_max_length:
                        enc.late_max_length = chunker.late_max_length
                        enc.late_window_overlap = min(enc.late_window_overlap, chunker.late_max_length // 4)
                    try:
                        demb = np.concatenate([enc.encode_late(nt, ns) for _, nt, ns in per_article if ns])
                    finally:
                        enc.late_max_length = saved
                        enc.late_window_overlap = mcfg.get("late_window_overlap", 512)
                else:
                    titles = {a.article_id: normalize(a.title, norm) for a in articles}
                    texts = [f"{titles[c.article_id]}\n{c.text}" if chunker.prefix_title else c.text for c in chunks]
                    demb = enc.encode(texts, max_length=max(mcfg.get("max_length", 512), size + 64), show_progress=True)
                t_embed = time.time() - t1
                np.save(efile, demb)
                (sub / "timing.json").write_text(json.dumps({"embed_seconds": t_embed}))
            assert demb.shape[0] == len(chunks), (demb.shape, len(chunks))

            systems = [(f"dense:{ccfg['name']}", lambda: dense.search(demb, qemb, top_k))]
            if chunker.late and exp.get("late_mean_query_ablation", True):
                systems.append((f"dense:{ccfg['name']}+meanq", lambda: dense.search(demb, qemb_mean, top_k)))
            if ccfg["name"] in exp.get("bm25_on", []):
                systems.append((f"bm25:{ccfg['name']}", lambda: bm25_mod.search([c.text for c in chunks], qtexts, top_k)))
            c2a = {c.chunk_id: c.article_id for c in chunks}
            for sysname, fn in systems:
                scores, ids = fn()
                run_ = {q: {chunks[i].chunk_id: float(s) for s, i in zip(scores[k], ids[k])} for k, q in enumerate(qids)}
                for level, rl, ql in (("chunk", run_, qrels), ("article", to_article_run(run_, c2a), a_qrels)):
                    pq = evaluate(rl, ql, metrics_names)
                    per_query[f"{dname}|{sysname}|{level}"] = pq
                    row = {"data": dname, "lang": lang, "system": sysname, "chunker": ccfg["name"], "level": level,
                           "size": size, "n_queries": len(ql), "n_chunks": len(chunks),
                           "embed_seconds": round(t_embed, 1) if sysname.startswith("dense") else None,
                           **{m: round(mean(v), 4) for m, v in pq.items()}}
                    rows.append(row)
                    log(f"      {sysname:<20} {level:<7} " + "  ".join(f"{m}={row[m]:.3f}" for m in metrics_names))
            log(f"   ({ccfg['name']} done in {time.time() - t0:.0f}s)")

            (out_dir / "metrics.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
            (out_dir / "per_query.json").write_text(json.dumps(per_query), encoding="utf-8")
            (out_dir / "sanity.json").write_text(json.dumps(sanity, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_dir
