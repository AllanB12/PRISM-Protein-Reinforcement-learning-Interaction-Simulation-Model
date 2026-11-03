"""The Paper record shared by every source, and merging of duplicates across sources."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Paper:
    title: str
    authors: list[str] = field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    citations: int = 0
    snippet: str | None = None  # short excerpt (Google Scholar)
    abstract: str | None = None  # full abstract (Europe PMC)
    url: str | None = None
    pdf_url: str | None = None
    source_domain: str | None = None
    doi: str | None = None
    pmid: str | None = None
    publication_types: list[str] = field(default_factory=list)
    is_retracted: bool = False
    is_preprint: bool | None = None
    influential_citations: int | None = None  # Semantic Scholar
    sources: list[str] = field(default_factory=list)  # which databases returned it

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Paper:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @property
    def text(self) -> str:
        """Best available descriptive text: the abstract, else the snippet."""
        return self.abstract or self.snippet or ""

    @property
    def link(self) -> str | None:
        return f"https://doi.org/{self.doi}" if self.doi else self.url


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:120]


def is_truncated(text: str | None) -> bool:
    return bool(text) and text.rstrip().endswith(("…", "..."))


def merge_papers(papers: list[Paper]) -> list[Paper]:
    """Merge records of the same paper (same DOI or same title) from different sources."""
    merged: list[Paper] = []
    by_doi: dict[str, Paper] = {}
    by_title: dict[str, Paper] = {}
    for p in papers:
        doi = p.doi.lower() if p.doi else None
        title_key = normalize_title(p.title)
        existing = (by_doi.get(doi) if doi else None) or by_title.get(title_key)
        if existing is None:
            existing = Paper.from_dict(p.to_dict())
            merged.append(existing)
        else:
            _merge_into(existing, p)
        if existing.doi:
            by_doi[existing.doi.lower()] = existing
        by_title[title_key] = existing
    return merged


def _merge_into(a: Paper, b: Paper) -> None:
    if not a.authors or (len(b.authors) > len(a.authors)):
        a.authors = b.authors or a.authors
    # Google Scholar truncates venue names ("Journal of Biological …"); prefer a complete one.
    if not a.venue or (is_truncated(a.venue) and b.venue and not is_truncated(b.venue)):
        a.venue = b.venue or a.venue
    a.year = a.year or b.year
    a.citations = max(a.citations, b.citations)  # databases count differently; take the highest
    if b.abstract and len(b.abstract) > len(a.abstract or ""):
        a.abstract = b.abstract
    a.snippet = a.snippet or b.snippet
    a.url = a.url or b.url
    a.pdf_url = a.pdf_url or b.pdf_url
    a.source_domain = a.source_domain or b.source_domain
    a.doi = a.doi or b.doi
    a.pmid = a.pmid or b.pmid
    a.publication_types = list(dict.fromkeys(a.publication_types + b.publication_types))
    a.is_retracted = a.is_retracted or b.is_retracted
    # A published (non-preprint) record anywhere means a peer-reviewed version exists.
    if a.is_preprint is False or b.is_preprint is False:
        a.is_preprint = False
    elif a.is_preprint or b.is_preprint:
        a.is_preprint = True
    if b.influential_citations is not None:
        a.influential_citations = max(a.influential_citations or 0, b.influential_citations)
    a.sources = list(dict.fromkeys(a.sources + b.sources))
