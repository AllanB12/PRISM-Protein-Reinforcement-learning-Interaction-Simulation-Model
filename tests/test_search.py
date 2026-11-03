import time

from prism.literature import search
from prism.literature.paper import Paper


def test_stalled_source_times_out_and_is_skipped_afterwards(monkeypatch):
    monkeypatch.setattr(search, "SOURCE_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(search, "_stalled_sources", set())
    monkeypatch.setenv("PRISM_SOURCES", "google_scholar,europe_pmc")
    scholar_calls = []

    def stalled_scholar(query, n):
        scholar_calls.append(query)
        time.sleep(30)  # simulates Google serving a CAPTCHA
        return []

    monkeypatch.setattr(search, "search_google_scholar", stalled_scholar)
    monkeypatch.setattr(search, "search_europepmc",
                        lambda q, n, sort_by_citations=False: [Paper("KRAS paper", sources=["europe_pmc"])])

    start = time.monotonic()
    first = search.search_literature("KRAS", "", 4)
    second = search.search_literature("KRAS", "structure", 4)

    assert time.monotonic() - start < 5  # didn't wait for the stalled scraper
    assert [p.title for p in first.papers] == ["KRAS paper"]
    assert "timed out" in first.warnings[0]
    assert "skipped" in second.warnings[0]
    assert len(scholar_calls) == 1  # not retried once it stalled
