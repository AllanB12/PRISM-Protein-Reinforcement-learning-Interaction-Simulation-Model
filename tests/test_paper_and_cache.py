from prism.literature.cache import Cache
from prism.literature.europepmc import _to_paper, build_query
from prism.literature.paper import Paper, merge_papers


def test_merge_combines_scholar_and_europepmc_records():
    scholar = Paper("Targeting KRAS mutant cancers with a covalent G12C-specific inhibitor",
                    ["MR Janes"], "Cell", 2018, 1347, snippet="short", sources=["google_scholar"])
    epmc = Paper("Targeting KRAS Mutant Cancers with a Covalent G12C-Specific Inhibitor.",
                 ["Janes MR", "Zhang J", "Li LS"], "Cell", 2018, 900, abstract="long abstract text",
                 doi="10.1016/j.cell.2018.01.006", sources=["europe_pmc"])
    [merged] = merge_papers([scholar, epmc])
    assert merged.doi == "10.1016/j.cell.2018.01.006"
    assert merged.citations == 1347  # highest count wins
    assert merged.abstract == "long abstract text"
    assert merged.sources == ["google_scholar", "europe_pmc"]
    assert merged.link == "https://doi.org/10.1016/j.cell.2018.01.006"


def test_merge_prefers_complete_venue_and_published_version():
    a = Paper("Same paper", venue="Journal of Biological …", is_preprint=True)
    b = Paper("Same paper", venue="The Journal of biological chemistry", is_preprint=False)
    [merged] = merge_papers([a, b])
    assert merged.venue == "The Journal of biological chemistry"
    assert merged.is_preprint is False


def test_merge_keeps_distinct_papers():
    assert len(merge_papers([Paper("Paper one"), Paper("Paper two")])) == 2


def test_europepmc_record_parsing():
    record = {
        "id": "123", "source": "MED", "pmid": "123", "doi": "10.1/x",
        "title": "Structure of <i>KRAS</i> G12C.", "authorString": "Smith A, Jones B.",
        "pubYear": "2020", "citedByCount": 42,
        "journalInfo": {"journal": {"title": "Nature"}},
        "abstractText": "<h4>Background</h4>KRAS binds SOS1.",
        "pubTypeList": {"pubType": ["Retracted Publication", "Journal Article"]},
    }
    p = _to_paper(record)
    assert p.title == "Structure of KRAS G12C"
    assert p.authors == ["Smith A", "Jones B"]
    assert p.abstract == "Background KRAS binds SOS1."
    assert p.is_retracted and p.is_preprint is False and p.year == 2020


def test_europepmc_query_restricts_to_title_and_abstract():
    assert build_query("chignolin", "folding") == 'TITLE_ABS:"chignolin" AND TITLE_ABS:(folding)'


def test_europepmc_query_matches_words_separately_and_hyphenated_symbols():
    assert build_query("KRAS G12C") == '(TITLE_ABS:"KRAS" OR TITLE_ABS:"K-RAS") AND TITLE_ABS:"G12C"'


def test_cache_round_trip_and_expiry(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    cache.set("ns", "k", {"a": [1, 2]})
    assert cache.get("ns", "k") == {"a": [1, 2]}
    assert cache.get("ns", "missing") is None
    expired = Cache(tmp_path / "c.sqlite", ttl_days=0)
    assert expired.get("ns", "k") is None


def test_disabled_cache_stores_nothing():
    cache = Cache(None)
    cache.set("ns", "k", 1)
    assert cache.get("ns", "k") is None
