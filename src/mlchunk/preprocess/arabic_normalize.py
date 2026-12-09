"""Optional Arabic orthographic normalisation that keeps a map back to original offsets.

Every flag is independent so that its effect can be measured in an ablation.
The same normaliser must be applied to queries and chunks.

``normalize_with_map`` returns the normalised string and, for every character
of it, the index of the original character it came from. Chunk boundaries are
computed on the normalised text and mapped back, so relevance projection is
always done in original-text coordinates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Arabic diacritics (harakat, tanwin, shadda, sukun, superscript alef, Quranic marks)
_DIACRITICS = set(chr(c) for c in list(range(0x0610, 0x061B)) + list(range(0x064B, 0x0660)) + [0x0670]
                  + list(range(0x06D6, 0x06DD)) + list(range(0x06DF, 0x06E9)) + list(range(0x06EA, 0x06EE)))
_TATWEEL = "ـ"
_ALEF_VARIANTS = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}  # أ إ آ ٱ -> ا
_ALEF_MAQSURA = {"ى": "ي"}  # ى -> ي
_TEH_MARBUTA = {"ة": "ه"}  # ة -> ه
_DIGITS = {**{chr(0x0660 + i): str(i) for i in range(10)}, **{chr(0x06F0 + i): str(i) for i in range(10)}}


@dataclass(frozen=True)
class NormConfig:
    enabled: bool = False
    alef: bool = True
    alef_maqsura: bool = True
    teh_marbuta: bool = False
    diacritics: bool = True
    tatweel: bool = True
    digits: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "NormConfig":
        if not d:
            return cls(enabled=False)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def normalize_with_map(text: str, cfg: NormConfig) -> tuple[str, list[int]]:
    """Return (normalised_text, index_map) with len(index_map) == len(normalised_text)."""
    if not cfg.enabled:
        return text, list(range(len(text)))
    table: dict[str, str] = {}
    if cfg.alef:
        table.update(_ALEF_VARIANTS)
    if cfg.alef_maqsura:
        table.update(_ALEF_MAQSURA)
    if cfg.teh_marbuta:
        table.update(_TEH_MARBUTA)
    if cfg.digits:
        table.update(_DIGITS)
    drop = set()
    if cfg.diacritics:
        drop |= _DIACRITICS
    if cfg.tatweel:
        drop.add(_TATWEEL)
    out, idx = [], []
    for i, ch in enumerate(text):
        if ch in drop:
            continue
        out.append(table.get(ch, ch))  # every replacement is 1 char -> 1 char
        idx.append(i)
    return "".join(out), idx


def normalize(text: str, cfg: NormConfig) -> str:
    return normalize_with_map(text, cfg)[0]


def to_original_span(start: int, end: int, index_map: list[int]) -> tuple[int, int]:
    """Map a [start, end) span in normalised text back to the original text."""
    if end <= start:
        raise ValueError("empty span")
    return index_map[start], index_map[end - 1] + 1


_WORD = re.compile(r"\w+", re.UNICODE)


def simple_words(text: str) -> list[str]:
    """Lower-cased word tokens for BM25 (language-agnostic, Unicode-aware)."""
    return _WORD.findall(text.lower())
