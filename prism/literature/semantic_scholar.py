"""Semantic Scholar enrichment (free): full venue names, publication types, influential citations.

Used only to enrich papers that already have a DOI, in a single batch request. The
keyless tier is shared and often returns HTTP 429, so failures are non-fatal. A free
API key (https://www.semanticscholar.org/product/api#api-key-form) in
SEMANTIC_SCHOLAR_API_KEY makes it reliable.
"""

from __future__ import annotations

import os
import time

import requests

from .cache import get_cache
from .paper import Paper

BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "venue,journal,publicationVenue,publicationTypes,citationCount,influentialCitationCount,openAccessPdf"


def enrich_with_semantic_scholar(papers: list[Paper], retries: int = 2) -> None:
    """Fill in details in place. Raises on failure so the caller can record a warning."""
    cache = get_cache()
    with_doi = [p for p in papers if p.doi]
    missing = [p.doi.lower() for p in with_doi if cache.get("semantic_scholar", p.doi.lower()) is None]

    if missing:
        headers = {}
        if key := os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
            headers["x-api-key"] = key
        for attempt in range(retries + 1):
            resp = requests.post(
                BATCH_URL,
                params={"fields": FIELDS},
                json={"ids": [f"DOI:{d}" for d in missing]},
                headers=headers,
                timeout=30,
            )
            if resp.status_code != 429 or attempt == retries:
                break
            time.sleep(2 * (attempt + 1))
        resp.raise_for_status()
        for doi, record in zip(missing, resp.json()):
            # Cache misses too ({}), so unknown DOIs aren't re-requested every run.
            cache.set("semantic_scholar", doi, record or {})

    for p in with_doi:
        record = cache.get("semantic_scholar", p.doi.lower()) or {}
        if record:
            _apply(p, record)


def _apply(p: Paper, r: dict) -> None:
    venue = (r.get("journal") or {}).get("name") or (r.get("publicationVenue") or {}).get("name") or r.get("venue")
    if venue and (not p.venue or p.venue.rstrip().endswith(("…", "..."))):
        p.venue = venue
    p.publication_types = list(dict.fromkeys(p.publication_types + (r.get("publicationTypes") or [])))
    p.citations = max(p.citations, r.get("citationCount") or 0)
    if r.get("influentialCitationCount") is not None:
        p.influential_citations = r["influentialCitationCount"]
    if not p.pdf_url:
        p.pdf_url = (r.get("openAccessPdf") or {}).get("url") or None
    if "semantic_scholar" not in p.sources:
        p.sources.append("semantic_scholar")
