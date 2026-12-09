"""Chunking strategies with one shared interface.

Every strategy maps an article to a list of ``(start, end)`` character spans
(in the text it is given). How a chunk is *embedded* is a separate property:

* ``prefix_title``  - prepend the article title to the chunk before embedding
* ``late``          - embed the whole article once and mean-pool token states
                      inside each span (late chunking, Günther et al., 2024)

Keeping boundaries and embedding mode separate means ``token``, ``token_title``
and ``late`` share exactly the same boundaries, so differences between them
come only from context, not from where the text was cut.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

from ..preprocess.arabic_normalize import NormConfig, normalize_with_map, to_original_span
from ..preprocess.sentence_split import get_segmenter
from ..schema import Article, Chunk


class TokenOffsets:
    """Tokenise once without special tokens and keep character offsets."""

    def __init__(self, tokenizer, text: str):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        # drop zero-width tokens (e.g. a lone SentencePiece "▁")
        self.offsets = [(s, e) for s, e in enc["offset_mapping"] if e > s]
        self.starts = [s for s, _ in self.offsets]

    def __len__(self) -> int:
        return len(self.offsets)

    def token_range(self, start: int, end: int) -> tuple[int, int]:
        """Indices [i, j) of tokens that start inside [start, end)."""
        return bisect.bisect_left(self.starts, start), bisect.bisect_left(self.starts, end)


def token_windows(tok: TokenOffsets, size: int, overlap: int, lo: int = 0, hi: int | None = None) -> list[tuple[int, int]]:
    hi = len(tok) if hi is None else hi
    if size <= 0:
        raise ValueError("chunk size must be positive")
    step = max(1, size - overlap)
    spans, i = [], lo
    while i < hi:
        j = min(i + size, hi)
        spans.append((tok.offsets[i][0], tok.offsets[j - 1][1]))
        if j == hi:
            break
        i += step
    return spans


@dataclass
class Chunker:
    name: str
    boundaries: str  # "token" | "sentence"
    size: int  # target chunk size in tokens of the embedding model's tokenizer
    overlap: int = 0
    segmenter: str = "punct"
    prefix_title: bool = False
    late: bool = False
    late_max_length: int | None = None  # late chunking only: override the encoder's context window (tokens)

    def spans(self, text: str, tokenizer) -> list[tuple[int, int]]:
        tok = TokenOffsets(tokenizer, text)
        if len(tok) == 0:
            return []
        if self.boundaries == "token":
            return token_windows(tok, self.size, self.overlap)
        if self.boundaries == "sentence":
            return self._sentence_spans(text, tok)
        raise ValueError(f"unknown boundaries {self.boundaries!r}")

    def _sentence_spans(self, text: str, tok: TokenOffsets) -> list[tuple[int, int]]:
        """Greedily pack consecutive sentences up to ``size`` tokens; split over-long sentences by tokens."""
        out: list[tuple[int, int]] = []
        cur_start = cur_end = None
        cur_len = 0
        for s, e in get_segmenter(self.segmenter)(text):
            i, j = tok.token_range(s, e)
            n = j - i
            if n == 0:
                continue
            if n > self.size:  # flush, then hard-split the long sentence
                if cur_start is not None:
                    out.append((cur_start, cur_end))
                    cur_start, cur_len = None, 0
                out.extend(token_windows(tok, self.size, 0, i, j))
                continue
            if cur_start is not None and cur_len + n > self.size:
                out.append((cur_start, cur_end))
                cur_start, cur_len = None, 0
            if cur_start is None:
                cur_start = s
            cur_end, cur_len = e, cur_len + n
        if cur_start is not None:
            out.append((cur_start, cur_end))
        return out


PRESETS = {
    "token": dict(boundaries="token"),
    "token_title": dict(boundaries="token", prefix_title=True),
    "sentence": dict(boundaries="sentence"),
    "late": dict(boundaries="token", late=True),
    "late_sentence": dict(boundaries="sentence", late=True),
}


def build_chunker(cfg: dict, size: int) -> Chunker:
    """``cfg`` comes from configs/chunker/<name>.yaml; ``size`` is the (possibly language-normalised) budget."""
    name = cfg["name"]
    params = {**PRESETS.get(cfg.get("preset", name), {}), **{k: v for k, v in cfg.items() if k not in ("name", "preset")}}
    return Chunker(name=name, size=size, **params)


def chunk_article(article: Article, chunker: Chunker, tokenizer, norm: NormConfig
                  ) -> tuple[list[Chunk], str, list[tuple[int, int]]]:
    """Chunk one article. Returns chunks (original offsets), the normalised text and the chunk spans in it.

    Boundaries are computed on the normalised text; ``Chunk.text`` is the
    normalised slice and ``Chunk.start/end`` are offsets in the original text.
    """
    ntext, imap = normalize_with_map(article.text, norm)
    chunks, nspans = [], chunker.spans(ntext, tokenizer)
    for k, (s, e) in enumerate(nspans):
        os_, oe = to_original_span(s, e, imap)
        chunks.append(Chunk(f"{article.article_id}::{chunker.name}::{k}", article.article_id, os_, oe, ntext[s:e]))
    return chunks, ntext, nspans


def size_for_language(base_size: int, lang: str, mode: str, phi: dict[str, float] | None) -> int:
    """Raw sizing uses the same token budget for every language; normalised sizing scales it by phi_L."""
    if mode == "raw":
        return base_size
    if mode == "normalised":
        if not phi or lang not in phi:
            raise ValueError(f"normalised sizing needs phi for {lang!r}; run scripts/compute_phi.py first")
        return max(16, round(base_size * phi[lang]))
    raise ValueError(f"unknown size mode {mode!r}")
