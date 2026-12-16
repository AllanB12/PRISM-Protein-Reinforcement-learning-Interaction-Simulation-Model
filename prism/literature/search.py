"""Combined literature search: Google Scholar + Europe PMC, enriched by Semantic Scholar."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .cache import get_cache
from .europepmc import build_query, search_europepmc
from .paper import Paper, merge_papers
from .scholar import search_google_scholar
from .semantic_scholar import enrich_with_semantic_scholar

# Google Scholar can stall for a long time when it starts serving CAPTCHAs.
SOURCE_TIMEOUT_SECONDS = 90
# Comma-separated subset of: google_scholar, europe_pmc, semantic_scholar
ALL_SOURCES = ("google_scholar", "europe_pmc", "semantic_scholar")
# Sources that timed out in this process. Once Scholar starts blocking it keeps
# blocking, so later searches skip it instead of waiting out the timeout again.
_stalled_sources: set[str] = set()


@dataclass
class SearchResult:
    papers: list[Paper]
    warnings: list[str] = field(default_factory=list)  # sources that failed, so callers can report gaps


def enabled_sources() -> set[str]:
    return {s.strip() for s in os.getenv("PRISM_SOURCES", ",".join(ALL_SOURCES)).split(",") if s.strip()}


def search_literature(subject: str, focus: str = "", max_results: int = 10) -> SearchResult:
    """Search every enabled source, merge duplicates, and return the combined list."""
    sources = enabled_sources()
    scholar_query = f'"{subject}" {focus}'.strip()
    epmc_query = build_query(subject, focus)

    jobs: dict[str, Callable[[], list[dict]]] = {}
    if "google_scholar" in sources:
        jobs["Google Scholar"] = lambda: _cached(
            "google_scholar", f"{scholar_query}|{max_results}",
            lambda: search_google_scholar(scholar_query, max_results),
        )
    if "europe_pmc" in sources:
        # Relevance order favours recent work; citation order surfaces landmark papers.
        jobs["Europe PMC"] = lambda: _cached(
            "europe_pmc", f"{epmc_query}|{max_results}|relevance",
            lambda: search_europepmc(epmc_query, max_results),
        ) + _cached(
            "europe_pmc", f"{epmc_query}|{max_results}|cited",
            lambda: search_europepmc(epmc_query, max_results, sort_by_citations=True),
        )

    papers: list[Paper] = []
    warnings: list[str] = []
    if "Google Scholar" in jobs and _stalled_sources & {"Google Scholar"}:
        del jobs["Google Scholar"]
        warnings.append("Google Scholar skipped: it stopped responding earlier in this run (likely blocking automated searches)")

    threads = {name: _start(fn) for name, fn in jobs.items()}
    deadline = time.monotonic() + SOURCE_TIMEOUT_SECONDS
    for name, (thread, box) in threads.items():
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            _stalled_sources.add(name)
            warnings.append(f"{name} timed out after {SOURCE_TIMEOUT_SECONDS}s (it may be blocking automated searches)")
        elif "error" in box:
            warnings.append(f"{name} search failed: {box['error']}")
        else:
            papers.extend(Paper.from_dict(d) for d in box["result"])

    merged = merge_papers(papers)
    if "semantic_scholar" in sources and any(p.doi for p in merged):
        try:
            enrich_with_semantic_scholar(merged)
        except Exception as e:
            warnings.append(f"Semantic Scholar enrichment skipped: {e}")
    return SearchResult(merged, warnings)


def _start(fn: Callable[[], list[dict]]) -> tuple[threading.Thread, dict]:
    """Run fn in a daemon thread, so a stalled scraper can't stop the program from exiting."""
    box: dict = {}

    def run() -> None:
        try:
            box["result"] = fn()
        except Exception as e:
            box["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


def _cached(source: str, key: str, fetch: Callable[[], list[Paper]]) -> list[dict]:
    cache = get_cache()
    hit = cache.get(f"search:{source}", key)
    if hit is not None:
        return hit
    result = [p.to_dict() for p in fetch()]
    cache.set(f"search:{source}", key, result)
    return result
