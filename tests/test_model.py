"""Checks with the real BGE-M3 tokenizer/model. Skipped unless MLCHUNK_TEST_MODEL=1 (downloads ~2.3 GB)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytestmark = pytest.mark.skipif(os.environ.get("MLCHUNK_TEST_MODEL") != "1", reason="set MLCHUNK_TEST_MODEL=1")

TEXT_AR = ("تقع مدينة توركو في جنوب غرب فنلندا عند مصب نهر أورا. وهي أقدم مدينة في البلاد، "
           "وكانت عاصمتها حتى عام 1812. تضم المدينة جامعتين كبيرتين. ") * 6


@pytest.fixture(scope="module")
def enc():
    from mlchunk.embed.encoder import DenseEncoder
    return DenseEncoder("BAAI/bge-m3", batch_size=4)


def test_real_tokenizer_spans(enc):
    from mlchunk.chunking.base import build_chunker
    for name in ["token", "sentence"]:
        spans = build_chunker({"name": name, "overlap": 8}, 40).spans(TEXT_AR, enc.tokenizer)
        assert spans and all(e > s for s, e in spans)
        for s, e in spans:
            n = len(enc.tokenizer(TEXT_AR[s:e], add_special_tokens=False)["input_ids"])
            assert n <= 42  # re-tokenising a slice can differ by a token or two at the edges


def test_late_single_window_matches_manual(enc):
    import torch
    spans = [(0, 60), (60, 200)]
    got = enc.encode_late(TEXT_AR, spans)
    t = enc.tokenizer(TEXT_AR, return_offsets_mapping=True, return_tensors="pt")
    offs = t.pop("offset_mapping")[0]
    with torch.inference_mode():
        h = enc.model(**t).last_hidden_state[0].float()
    for k, (s, e) in enumerate(spans):
        m = (offs[:, 0] < e) & (offs[:, 1] > s) & (offs[:, 1] > offs[:, 0])
        v = h[m].mean(0)
        assert np.allclose(got[k], (v / v.norm()).numpy(), atol=1e-4)


def test_late_multi_window_close_to_single(enc):
    spans = [(0, 100), (300, 420)]
    full = enc.encode_late(TEXT_AR, spans)
    enc.late_max_length, enc.late_window_overlap = 64, 24
    try:
        win = enc.encode_late(TEXT_AR, spans)
    finally:
        enc.late_max_length, enc.late_window_overlap = 8192, 512
    cos = (full * win).sum(1)
    assert np.all(cos > 0.8), cos  # windows see less context, so close but not identical
