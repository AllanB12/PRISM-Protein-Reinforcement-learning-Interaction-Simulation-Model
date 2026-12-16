"""Europe PMC search (free, no key): full abstracts, DOIs, and retraction flags.

API docs: https://europepmc.org/RestfulWebService
"""

from __future__ import annotations

import html
import re

import requests

from .paper import Paper

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
RETRACTION_TYPES = {"retracted publication", "retraction of publication"}


def build_query(subject: str, focus: str = "") -> str:
    """Restrict matches to title/abstract; full-text matches drag in off-topic papers.

    Each word is matched separately (papers write "KRAS ... G12C" or "K-Ras(G12C)"), and
    gene-style symbols also match their hyphenated spelling (KRAS -> K-RAS).
    """
    terms = []
    for word in subject.split():
        variants = [word]
        if re.fullmatch(r"[A-Za-z][A-Za-z]{2,}\d*", word) and word.isupper():
            variants.append(f"{word[0]}-{word[1:]}")
        terms.append(" OR ".join(f'TITLE_ABS:"{v}"' for v in variants))
    query = " AND ".join(f"({t})" if " OR " in t else t for t in terms)
    if focus.strip():
        query += f" AND TITLE_ABS:({focus.strip()})"
    return query


def search_europepmc(query: str, max_results: int = 10, sort_by_citations: bool = False) -> list[Paper]:
    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": max(1, min(max_results, 100)),
    }
    if sort_by_citations:
        params["sort"] = "CITED desc"
    resp = requests.get(SEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    return [_to_paper(r) for r in resp.json().get("resultList", {}).get("result", [])]


def _to_paper(r: dict) -> Paper:
    pub_types = r.get("pubTypeList", {}).get("pubType", [])
    if isinstance(pub_types, str):
        pub_types = [pub_types]
    is_preprint = r.get("source") == "PPR" or any(t.lower() == "preprint" for t in pub_types)
    venue = r.get("journalInfo", {}).get("journal", {}).get("title")
    if not venue and is_preprint:
        venue = r.get("bookOrReportDetails", {}).get("publisher")  # e.g. "bioRxiv"
    doi = r.get("doi")
    pdf_url = next(
        (
            u.get("url")
            for u in r.get("fullTextUrlList", {}).get("fullTextUrl", [])
            if u.get("documentStyle") == "pdf" and u.get("availabilityCode") in ("OA", "F")
        ),
        None,
    )
    year = r.get("pubYear")
    return Paper(
        title=_clean(r.get("title", "")).rstrip("."),
        authors=[a.strip() for a in r.get("authorString", "").rstrip(".").split(",") if a.strip()],
        venue=venue,
        year=int(year) if str(year).isdigit() else None,
        citations=int(r.get("citedByCount", 0) or 0),
        abstract=_clean(r.get("abstractText", "")) or None,
        url=f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
        pdf_url=pdf_url,
        source_domain="europepmc.org",
        doi=doi,
        pmid=r.get("pmid"),
        publication_types=pub_types,
        is_retracted=any(t.lower() in RETRACTION_TYPES for t in pub_types),
        is_preprint=is_preprint,
        sources=["europe_pmc"],
    )


def _clean(text: str) -> str:
    """Strip the HTML tags Europe PMC leaves in titles/abstracts (<i>, <h4>, <sub>...)."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()
