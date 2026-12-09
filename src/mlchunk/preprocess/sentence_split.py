"""Sentence segmentation returning character spans.

``punct`` is a dependency-free splitter that knows Arabic punctuation (؟ ؛ ۔)
and treats line breaks as hard boundaries. Stronger segmenters (CAMeL Tools,
SaT/wtpsplit) are planned ablations; add them here behind the same interface.
"""
from __future__ import annotations

import re

# a sentence ends at . ! ? ؟ … ۔ (optionally followed by closing quotes/brackets) + whitespace, or at a newline
_BOUNDARY = re.compile(r"(?<=[.!?؟…۔])[\"'»”)\]]*\s+|\n+")


def split_punct(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        end = m.start()
        if end > start and text[start:end].strip():
            spans.append(_strip(text, start, end))
        start = m.end()
    if start < len(text) and text[start:].strip():
        spans.append(_strip(text, start, len(text)))
    return spans


def _strip(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


SEGMENTERS = {"punct": split_punct}


def get_segmenter(name: str):
    if name not in SEGMENTERS:
        raise ValueError(f"unknown segmenter {name!r}; available: {sorted(SEGMENTERS)}")
    return SEGMENTERS[name]
