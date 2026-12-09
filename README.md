# Beyond English-Centric Chunking — pilot code

Pilot experiments for the PhD proposal *"Beyond English-Centric Chunking: Context-Aware Chunking for Multilingual and Morphologically Rich RAG"*.

## Research question

Almost everything we know about how to **chunk documents for retrieval-augmented generation (RAG)** comes from English benchmarks. Arabic and Finnish differ from English in ways that plausibly matter for chunking: rich morphology (clitics, compounding, agglutination) changes how many subword tokens a "unit of meaning" costs, pronouns and entities are often only resolvable from earlier context, and sentence segmentation is less reliable.

The pilot asks one narrow, testable question:

> **Does the ranking of chunking strategies that holds for English transfer to Arabic and Finnish, when everything else (embedding model, corpus size, chunk budget, labels) is held fixed?**

We measure this with Kendall's τ between the per-language strategy rankings (nDCG@10), paired significance tests between strategies within each language, and a manual error analysis on Arabic.

## What is compared

| strategy | boundaries | how a chunk is embedded |
|---|---|---|
| `token` | fixed windows of *B* tokens (overlap 25) | the chunk alone (BGE-M3, CLS) |
| `token_title` | same as `token` | article title + chunk |
| `sentence` | consecutive sentences packed up to *B* tokens | the chunk alone |
| `late` | same as `token` | the whole article is encoded once (up to 8,192 tokens per window); token states inside each chunk are mean-pooled ([late chunking](https://arxiv.org/abs/2409.04701)) |
| `late_w1024` | same as `token` | late chunking with a 1,024-token context window (ablation, see below) |
| `bm25` baseline | same as `token` | lexical BM25 (no embeddings) |

`token`, `token_title` and `late` share identical boundaries, so their differences isolate the effect of *context* on the embedding. *B* is counted in tokens of the embedding model's tokenizer (BGE-M3 / XLM-R). An optional *language-normalised* budget `B_L = φ_L · B_en`, with φ estimated on parallel MLQA text (`scripts/compute_phi.py`), controls for the fact that the same content costs different numbers of tokens in different languages.

## Data and the key methodological choice

* **MIRACL** (dev): Arabic, Finnish, English (German also has dev labels and a config). MIRACL's passages are paragraphs of Wikipedia articles. **We do not use them as chunks.** That would make every strategy inherit MIRACL's own segmentation. Instead we
  1. rebuild each full article from its passages (`docid = <article>#<passage>`), recording each passage's character span;
  2. build a fixed-size sub-corpus per language: every article containing a judged passage for the sampled queries, plus random distractor articles up to the same passage count in every language;
  3. re-chunk the articles with each strategy;
  4. **project the relevance labels onto the new chunks by character overlap**: a chunk is relevant if `overlap ≥ 0.5 · min(len(chunk), len(passage))`.
* **MLQA** (ar, de, en): contexts from the same article are concatenated into one document; a chunk is relevant if it contains the whole answer span. MLQA is parallel, which is also what we use to estimate φ.

Results are reported at two levels:

* **chunk level**: projected labels, as above. The ideal ranking differs between strategies (a strategy that splits a relevant passage in two has two relevant chunks).
* **article level**: retrieved chunks are mapped to their article (max score per article). The labels are *identical for every strategy*, which makes this the cleanest comparison across strategies. Article-level is the default in `make_tables.py`.

Arabic orthographic normalisation (alef variants, alef maqsura, diacritics, tatweel, digits) is available as independent flags. Chunk boundaries are computed on the normalised text and mapped back to original offsets, so label projection stays exact.

## Quick start

```bash
pip install -e ".[faiss,dev]"
pytest -q                                   # 25 fast tests, no downloads
MLCHUNK_TEST_MODEL=1 pytest -q tests/test_model.py   # 3 tests with the real BGE-M3 (~2.3 GB download)

python scripts/run_pipeline.py configs/experiment/smoke.yaml      # tiny CPU run (~45 min on 4 CPU cores)
python scripts/make_tables.py results/smoke                       # results table + tau + tests + sanity checks
```

On a GPU (e.g. Colab T4), `configs/experiment/colab_small.yaml` runs 100 queries and a 20K-passage corpus per language, and `configs/experiment/pilot_main.yaml` is the full pilot (300 queries, 100K passages per language). See [`notebooks/pilot_colab.ipynb`](notebooks/pilot_colab.ipynb).

Every stage caches its output (`data/`, `cache/`), so re-running a config skips finished work. Each run directory contains the exact `config.yaml`, `metrics.json`, `per_query.json` and `sanity.json` (label projection rate and chunk length distribution per language and strategy).

## Repository layout

```
configs/          data/ (miracl_ar, miracl_fi, miracl_en, miracl_de, mlqa_*), chunker/, model/, experiment/
src/mlchunk/
  data/           MIRACL article rebuilding + sub-corpus, MLQA documents, I/O
  preprocess/     Arabic normalisation with offset maps, sentence segmentation
  chunking/       one interface for all strategies, language-normalised sizing
  embed/          BGE-M3 encoder: standard and late-chunking modes (windowed for long articles)
  retrieve/       exact dense search (FAISS / NumPy), BM25
  evaluate/       label projection, nDCG / Recall (checked against ranx), paired tests, Kendall's tau
  pipeline.py     prepare -> chunk -> project -> embed -> retrieve -> evaluate
scripts/          run_pipeline.py, make_tables.py, compute_phi.py, chunk_similarity.py
tests/            span correctness, projection, normalisation, metrics, late chunking
notebooks/        Colab notebook (runs the scripts; it is not where results come from)
```

## Smoke test (pipeline check, not a result)

`results/smoke/` holds the output of `configs/experiment/smoke.yaml`, run on CPU (4 cores, ~75 min): 10 MIRACL dev queries per language, corpora of 1.5K-1.6K passages made almost entirely of judged articles, English from shard 0 only. Label projection succeeded for 100% of relevant passages for every strategy, and every stage ran end to end. See [`tables_article.md`](results/smoke/tables_article.md) and [`tables_chunk.md`](results/smoke/tables_chunk.md). With 10 queries no difference is statistically significant, and the numbers must not be read as evidence about the research question.

One observation worth following up on the GPU run: with BGE-M3, full-article late chunking produced chunk vectors that are almost identical within an article (mean pairwise cosine 0.99, versus 0.62 for independently embedded chunks, in all three languages; `scripts/chunk_similarity.py`). Late chunking therefore finds the right *article* but cannot rank chunks inside it (chunk-level nDCG@10 drops sharply). This is consistent with BGE-M3 being trained with CLS pooling rather than for mean-pooled token spans; using mean-pooled queries (`late+meanq`) did not help. The `late_w1024` ablation (shorter context window) is included in the Colab and main configs to test this. It also motivates the proposal's later phase of *training* encoders for contextual chunk embeddings.

## Status and honest caveats

* **No research results are reported in this README yet.** The smoke configuration exists to check that the pipeline works end to end; with 10 queries per language and a corpus made only of judged articles its numbers say nothing about the research question.
* Quick English runs read only some corpus shards (`shards: [0]`), keeping only queries whose relevant articles are in those shards. Shards are ordered by Wikipedia article id, so this sample is biased toward older articles. The full pilot reads all shards.
* With restricted shards, judged non-relevant articles that live in other shards are also dropped, so the English quick-run corpus has fewer hard negatives than Arabic or Finnish and is easier. Do not compare absolute scores across languages from such a run.
* MIRACL labels exist only for passages that were judged; unjudged passages count as non-relevant, as in standard MIRACL evaluation.
* Not implemented yet (planned in the proposal): semantic chunking, CAMeL Tools / SaT sentence segmenters, other embedding models (mE5, Qwen3-Embedding, Swan), the mixed-effects model `score ~ strategy * language + (1 | query)`, and generation-based evaluation on MLQA.

## License

MIT (code). MIRACL and MLQA keep their own licenses.
