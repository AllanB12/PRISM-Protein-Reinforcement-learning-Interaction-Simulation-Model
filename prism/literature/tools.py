"""LangChain tools exposing the literature agent to other agents."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from .quality import assess_paper
from .search import search_literature
from prism.molecule_store import MoleculeStore



@tool
def search_molecule_literature(molecule: str, focus: str = "", max_results: int = 10) -> str:
    """Search the literature (Google Scholar, Europe PMC, Semantic Scholar) for papers about a molecule and score their quality.

    Args:
        molecule: Molecule name, e.g. "ethanol", "aspirin", "benzene".
        focus: Optional topic to narrow the search (e.g. "density", "boiling point",
            "molecular dynamics"). Leave empty for a general search.
        max_results: Number of papers to request from each source (1-20).

    Returns a JSON list of papers, each with metadata (title, authors, venue, year,
    citations, link, snippet) and a quality assessment (score 0-100, tier,
    recommendation, peer_reviewed, and the signals behind the score), sorted best-first.
    """
    result = search_literature(molecule, focus, max(1, min(max_results, 20)))
    papers = []
    for p in result.papers:
        q = assess_paper(p)
        text = p.text
        papers.append({
            "title": p.title,
            "authors": p.authors[:4],  # keep output compact for small context windows
            "venue": p.venue,
            "year": p.year,
            "citations": p.citations,
            "link": p.link,
            "snippet": text[:400] + "..." if len(text) > 400 else text,
            "quality": {**q.to_dict(), "recommendation": q.recommendation},
        })
    papers.sort(key=lambda r: r["quality"]["score"], reverse=True)
    return json.dumps({"papers": papers, "warnings": result.warnings}, ensure_ascii=False)


@tool
def get_molecule_properties(molecule: str, focus: str = "") -> str:
    """Look up a small molecule's physical properties as reported in the published literature.

    Searches several literature databases, filters out low-quality papers, reads the best
    ones, and returns property values (e.g. boiling point, density, viscosity, vapor
    pressure, dielectric constant) in standard units. Returns:
    {"molecule": {"name": ..., "smiles": ...}, "properties": {"boiling_point": {"value": 78.37, "unit": "C"}, ...}}
    Properties the papers don't report are left out. Takes 1-3 minutes on first lookup;
    repeat lookups are cached.

    Args:
        molecule: Molecule name, e.g. "ethanol".
        focus: Optional extra search topic, e.g. "dielectric constant".
    """
    from .report import build_molecule_report  # deferred: pulls in the LLM stack

    #return build_molecule_report(molecule, focus).summary().model_dump_json()
    report = build_molecule_report(molecule, focus)
    summary = report.summary()

    if report.properties or report.molecule.smiles:
        MoleculeStore().save(summary.model_dump())

    return summary.model_dump_json()


# For the conversational literature agent.
LITERATURE_TOOLS = [search_molecule_literature]
# For the PRISM orchestrator: the literature agent as a single tool.
ORCHESTRATOR_TOOLS = [get_molecule_properties]
