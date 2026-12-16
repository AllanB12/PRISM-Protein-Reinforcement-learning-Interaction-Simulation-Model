"""Google Scholar search via the free ``scholarly`` library.

Google Scholar has no official API; ``scholarly`` scrapes it. Google rate-limits
scrapers, so expect occasional CAPTCHAs/blocks on heavy repeated use.
"""

from __future__ import annotations

import logging
import re
from itertools import islice

from .paper import Paper


class GoogleScholarBlocked(RuntimeError):
    pass


def _refuse_captcha(self, url):
    raise GoogleScholarBlocked("Google Scholar asked for a CAPTCHA")


def _configure_scholarly():
    """Make scholarly fail fast when Google blocks it.

    By default, on a CAPTCHA scholarly launches a hidden Firefox through Selenium to try
    to solve it. That can't succeed unattended, and the browser outlives Python.
    """
    from scholarly import scholarly
    from scholarly._proxy_generator import ProxyGenerator

    ProxyGenerator._handle_captcha2 = _refuse_captcha
    scholarly.set_retries(2)
    logging.getLogger("scholarly").setLevel(logging.WARNING)  # it logs every request at INFO
    return scholarly


def search_google_scholar(query: str, max_results: int = 10) -> list[Paper]:
    """Search Google Scholar and return up to ``max_results`` (1-20) papers."""
    scholarly = _configure_scholarly()  # imported lazily: slow import

    max_results = max(1, min(max_results, 20))
    try:
        results = list(islice(scholarly.search_pubs(query), max_results))
    except Exception as e:
        if type(e).__name__ == "MaxTriesExceededException":
            raise GoogleScholarBlocked("Google Scholar is blocking automated searches; try again later") from e
        raise
    papers = []
    for pub in results:
        bib = pub.get("bib", {})
        authors = bib.get("author", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(" and ")]
        year = bib.get("pub_year")
        url = pub.get("pub_url")
        papers.append(
            Paper(
                title=bib.get("title", ""),
                authors=authors,
                venue=bib.get("venue") or None,
                year=int(year) if str(year).isdigit() else None,
                citations=pub.get("num_citations", 0) or 0,
                snippet=bib.get("abstract"),
                url=url,
                pdf_url=pub.get("eprint_url"),
                source_domain=_domain(url),
                sources=["google_scholar"],
            )
        )
    return papers


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    m = re.match(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1) if m else None
