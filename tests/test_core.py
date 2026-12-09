"""Fast tests that need no downloads (a whitespace 'tokenizer' stands in for the HF tokenizer)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlchunk.chunking.base import build_chunker, chunk_article, size_for_language  # noqa: E402
from mlchunk.evaluate.metrics import evaluate, ndcg_at_k, recall_at_k, to_article_run  # noqa: E402
from mlchunk.evaluate.projection import article_qrels, project_qrels  # noqa: E402
from mlchunk.evaluate.stats import holm, kendall_tau_b, paired_randomization  # noqa: E402
from mlchunk.preprocess.arabic_normalize import NormConfig, normalize_with_map, to_original_span  # noqa: E402
from mlchunk.preprocess.sentence_split import split_punct  # noqa: E402
from mlchunk.schema import Article, Chunk, RelevantSpan, Span  # noqa: E402


class WhitespaceTok:
    """Mimics a HF fast tokenizer call with return_offsets_mapping."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, verbose=False):
        offs = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        out = {"input_ids": list(range(len(offs)))}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


TOK = WhitespaceTok()
AR = "ذَهَبَ أحمدُ إلى المدرسةِ. ثمّ عادَ إلى البيتِ؟ نعم، عادَ مساءً."
EN = "Turku is a city in Finland. It lies on the Aura river! The university was founded in 1920. " * 3


@pytest.mark.parametrize("name", ["token", "token_title", "sentence", "late"])
@pytest.mark.parametrize("text", [AR, EN])
@pytest.mark.parametrize("norm_on", [False, True])
def test_chunk_spans_match_text(name, text, norm_on):
    art = Article("a1", "T", text)
    norm = NormConfig(enabled=norm_on)
    ch = build_chunker({"name": name, "overlap": 2}, size=5)
    chunks, ntext, nspans = chunk_article(art, ch, TOK, norm)
    assert chunks
    for c, (s, e) in zip(chunks, nspans):
        assert ntext[s:e] == c.text  # the embedded text is exactly the normalised slice
        assert 0 <= c.start < c.end <= len(text)
        if not norm_on:
            assert text[c.start:c.end] == c.text  # identity when normalisation is off
    covered = set()
    for c in chunks:
        covered |= set(range(c.start, c.end))
    assert all(i in covered for i, chx in enumerate(text) if not chx.isspace())  # no text is dropped


def test_token_window_sizes_and_overlap():
    ch = build_chunker({"name": "token", "overlap": 2}, size=5)
    spans = ch.spans(EN, TOK)
    lens = [len(EN[s:e].split()) for s, e in spans]
    assert max(lens) == 5 and all(l >= 1 for l in lens)
    assert EN[spans[0][0]:spans[0][1]].split()[-2:] == EN[spans[1][0]:spans[1][1]].split()[:2]


def test_sentence_chunks_respect_sentence_boundaries():
    ch = build_chunker({"name": "sentence"}, size=12)
    for s, e in ch.spans(EN, TOK):
        assert EN[s:e].rstrip()[-1] in ".!?"


def test_arabic_sentence_split():
    sents = [AR[s:e] for s, e in split_punct(AR)]
    assert len(sents) == 3 and sents[1].endswith("؟")


def test_normalisation_map():
    cfg = NormConfig(enabled=True)
    n, m = normalize_with_map(AR, cfg)
    assert "َ" not in n and "أ" not in n
    assert len(n) == len(m)
    s, e = to_original_span(0, 4, m)
    assert AR[s:e].startswith("ذ")


def test_projection_and_article_labels():
    chunks = [Chunk("c0", "a", 0, 100, ""), Chunk("c1", "a", 100, 200, ""), Chunk("c2", "b", 0, 100, "")]
    gold = {"q": [RelevantSpan("a", 80, 180, 1)], "q2": [RelevantSpan("a", 120, 130, 1)]}
    qrels, st = project_qrels(chunks, gold, 0.5)
    assert qrels["q"] == {"c1": 1}  # 80 chars overlap with c1, 20 with c0
    assert qrels["q2"] == {"c1": 1}  # chunk contains the short span completely
    assert st["projection_rate"] == 1.0
    assert article_qrels(gold) == {"q": {"a": 1}, "q2": {"a": 1}}
    qrels1, _ = project_qrels(chunks, {"q": [RelevantSpan("a", 95, 105, 1)]}, 1.0)
    assert qrels1 == {}  # an answer split across a chunk boundary is in no chunk


def test_metrics_basic():
    run = {"d1": 3.0, "d2": 2.0, "d3": 1.0}
    assert ndcg_at_k(run, {"d1": 1}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(run, {"d2": 1}, 10) == pytest.approx(1 / np.log2(3))
    assert recall_at_k(run, {"d3": 1, "d9": 1}, 2) == 0.0
    assert recall_at_k(run, {"d3": 1, "d9": 1}, 3) == 0.5
    art = to_article_run({"q": {"a::0": 0.2, "a::1": 0.9, "b::0": 0.5}}, {"a::0": "a", "a::1": "a", "b::0": "b"})
    assert art == {"q": {"a": 0.9, "b": 0.5}}


def test_metrics_match_ranx():
    ranx = pytest.importorskip("ranx")
    rng = np.random.default_rng(0)
    qrels = {f"q{i}": {f"d{j}": int(rng.integers(1, 3)) for j in rng.choice(50, 5, replace=False)} for i in range(20)}
    run = {q: {f"d{j}": float(rng.random()) for j in range(50)} for q in qrels}
    ours = evaluate(run, qrels, ["ndcg@10", "recall@100"])
    for m in ours:
        theirs = ranx.evaluate(ranx.Qrels(qrels), ranx.Run(run), m)
        assert np.mean(list(ours[m].values())) == pytest.approx(theirs, abs=1e-6)


def test_stats():
    rng = np.random.default_rng(1)
    a = rng.random(200)
    assert paired_randomization(a + 0.2, a) < 0.01
    assert paired_randomization(a, a) == 1.0
    assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03) and adj["z"] == pytest.approx(0.06) and adj["y"] == pytest.approx(0.06)


def test_normalised_sizing():
    assert size_for_language(256, "ar", "raw", None) == 256
    assert size_for_language(256, "ar", "normalised", {"ar": 1.25}) == 320
    with pytest.raises(ValueError):
        size_for_language(256, "fi", "normalised", {"ar": 1.2})
