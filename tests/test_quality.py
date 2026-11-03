import datetime as dt

import pytest

from prism.literature.paper import Paper
from prism.literature.quality import assess_paper

TODAY = dt.date(2026, 10, 25)


WEEK3_REFERENCES = [
    Paper("Reinforcement Learning Based Adaptive Sampling: REAPing Rewards by Exploring Protein Conformational Landscapes",
          ["Z Shamsi", "KJ Cheng", "D Shukla"], "The Journal of Physical Chemistry B", 2018, 100,
          doi="10.1021/acs.jpcb.8b06521"),
    Paper("Multiagent Reinforcement Learning-Based Adaptive Sampling for Conformational Dynamics of Proteins",
          ["DE Kleiman", "D Shukla"], "Journal of Chemical Theory and Computation", 2022, 30,
          doi="10.1021/acs.jctc.2c00683"),
    Paper("Adaptive CVgen: Leveraging reinforcement learning for advanced sampling in protein folding and chemical reactions",
          ["W Shen", "K Wan", "D Li"], "Proceedings of the National Academy of Sciences", 2024, 20,
          doi="10.1073/pnas.2414205121"),
    Paper("Enhancing Biomolecular Sampling with Reinforcement Learning: A Tree Search Molecular Dynamics Simulation Method",
          ["K Shin", "DP Tran", "K Takemura"], "ACS Omega", 2019, 30, doi="10.1021/acsomega.9b01480"),
    Paper("Adaptive simulations, towards interactive protein-ligand modeling",
          ["D Lecina", "JF Gilabert", "V Guallar"], "Scientific Reports", 2017, 40,
          doi="10.1038/s41598-017-08445-5"),
    Paper("Stability-aware training of machine learning force fields with differentiable Boltzmann estimators",
          ["S Raja", "I Amin", "F Pedregosa", "AS Krishnapriyan"], "Transactions on Machine Learning Research", 2025, 10,
          url="https://openreview.net/forum?id=ZckLMG00sO"),
]
WEEK3_POSTER = Paper(
    "Cumulative latent instability (CLI) analysis of data-driven molecular dynamics simulations",
    ["B Isamura", "P Popelier"], "EuChemS CompChem2025 poster", 2025, 0,
    url="https://indico.unina.it/event/105/contributions/2508/",
)


@pytest.mark.parametrize("paper", WEEK3_REFERENCES, ids=lambda p: p.title[:40])
def test_week3_references_are_recommended(paper):
    q = assess_paper(paper, TODAY)
    assert q.recommendation == "recommended", q.signals
    assert q.peer_reviewed is True


def test_conference_poster_is_flagged_for_caution():
    q = assess_paper(WEEK3_POSTER, TODAY)
    assert q.recommendation == "caution"
    assert any("poster" in s for s in q.signals)


def test_truncated_scholar_venue_is_recognised():
    q = assess_paper(Paper("Oncogenic KRAS G12C", ["A", "B"], "Journal of Biological …", 2022, 21), TODAY)
    assert q.peer_reviewed is True
    assert q.recommendation == "recommended"


def test_europepmc_style_venue_names():
    for venue in ("Science (New York, N.Y.)", "Structure (London, England : 1993)", "Nature"):
        q = assess_paper(Paper("x", ["A", "B"], venue, 2015, 300), TODAY)
        assert "High-impact" in " ".join(q.signals), venue


def test_retracted_flag_is_red_flag():
    q = assess_paper(Paper("Great results", ["A", "B"], "Nature", 2015, 900, is_retracted=True), TODAY)
    assert q.tier == "red_flag" and q.recommendation == "not_recommended"


def test_retraction_in_title_is_red_flag():
    assert assess_paper(Paper("Retracted: p53 study", ["A"], "Science", 2015, 50), TODAY).tier == "red_flag"


def test_predatory_publisher_is_red_flag():
    p = Paper("p53 cures everything", ["A"], "J Proteomics Bioinform", 2019, 1, source_domain="omicsonline.org")
    assert assess_paper(p, TODAY).recommendation == "not_recommended"


def test_preprint_flag_means_not_peer_reviewed():
    q = assess_paper(Paper("New p53 insight", ["A", "B"], "Research Square", 2025, 3, is_preprint=True), TODAY)
    assert q.peer_reviewed is False and q.recommendation == "caution"


def test_review_is_noted():
    q = assess_paper(Paper("KRAS review", ["A", "B"], "Nature Reviews Cancer", 2020, 500,
                           publication_types=["Review"]), TODAY)
    assert q.is_review and any("Review article" in s for s in q.signals)


def test_landmark_paper_is_strong():
    p = Paper("The first 30 years of p53", ["AJ Levine", "M Oren"], "Nature Reviews Cancer", 2009, 2500,
              "x", pdf_url="u")
    assert assess_paper(p, TODAY).tier == "strong"
