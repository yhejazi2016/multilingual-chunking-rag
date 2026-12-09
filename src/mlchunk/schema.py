"""Core data types shared by every stage of the pipeline.

All character offsets refer to the *original* article text unless a field
name says otherwise. Keeping offsets in the original text is what lets us
project relevance labels onto chunks produced by any strategy.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Span:
    """A labelled region of an article, e.g. an original MIRACL passage or an MLQA answer."""
    unit_id: str
    start: int
    end: int


@dataclass
class Article:
    article_id: str
    title: str
    text: str
    units: list[Span] = field(default_factory=list)  # original passages / contexts with spans

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Article":
        return cls(d["article_id"], d["title"], d["text"], [Span(**u) for u in d.get("units", [])])


@dataclass
class Chunk:
    chunk_id: str
    article_id: str
    start: int  # offset in the original article text
    end: int
    text: str  # text that is embedded (normalised if normalisation is on; no title prefix)


@dataclass
class RelevantSpan:
    """A gold region for one query: (article, start, end, grade)."""
    article_id: str
    start: int
    end: int
    grade: int = 1
