"""Build a MoleculeReport: search -> score -> read top papers -> extract values -> combine."""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter

from langchain_core.language_models import BaseChatModel

from .extraction import aggregate_values, extract_from_paper
from .llm import DEFAULT_MODEL, make_llm
from .paper import Paper, merge_papers, normalize_title
from .quality import QualityAssessment, assess_paper
from .schema import ALL_PROPERTIES, Molecule, MoleculeReport, PaperSummary
from .search import search_literature

log = logging.getLogger(__name__)

# Search angles likely to surface papers that state property values in their abstracts.
DEFAULT_FOCI = (
    "thermophysical properties",
    "density OR viscosity",
    "boiling point OR vapor pressure",
    "molecular dynamics",
)
MAX_PAPERS_IN_REPORT = 25


def build_molecule_report(
    molecule: str,
    focus: str = "",
    model: str = DEFAULT_MODEL,
    papers_to_read: int = 12,
    results_per_search: int = 8,
    llm: BaseChatModel | None = None,
) -> MoleculeReport:
    llm = llm or make_llm(model, thinking=False)  # extraction is a fill-in-the-form task
    foci = (focus,) + DEFAULT_FOCI if focus else DEFAULT_FOCI

    per_focus: list[list[Paper]] = []
    warnings: list[str] = []
    for f in foci:  # sequential on purpose: parallel Google Scholar queries get blocked faster
        result = search_literature(molecule, f, results_per_search)
        per_focus.append(result.papers)
        warnings.extend(w for w in result.warnings if w not in warnings)
    if not any(per_focus):
        warnings.append("No papers found from any source")

    scored = [(p, assess_paper(p)) for p in merge_papers([p for ps in per_focus for p in ps])]
    scored.sort(key=lambda pq: pq[1].score, reverse=True)

    extracted = []
    for paper, quality in select_papers_to_read(per_focus, molecule, papers_to_read):
        try:
            extraction = extract_from_paper(llm, model, molecule, paper)
        except Exception as e:
            warnings.append(f"Could not extract from '{paper.title[:60]}': {e}")
            continue
        log.info("Extracted %d values from %s", len(extraction.claims), paper.title[:60])
        extracted.append((paper, quality, extraction))

    properties = aggregate_values(extracted)
    smiles = Counter(e.smiles for _, _, e in extracted if e.smiles).most_common(1)
    if not smiles:
        warnings.append("No SMILES string found in the papers read")
    return MoleculeReport(
        molecule=Molecule(name=molecule, smiles=smiles[0][0] if smiles else None),
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        model=model,
        properties=properties,
        papers=[_summary(p, q) for p, q in scored[:MAX_PAPERS_IN_REPORT]],
        gaps=[p for p in ALL_PROPERTIES if p not in properties],
        warnings=warnings,
    )


def select_papers_to_read(
    per_focus: list[list[Paper]], molecule: str, k: int
) -> list[tuple[Paper, QualityAssessment]]:
    """Pick up to k papers, taking turns between the searches.

    Ranking everything together lets a few highly cited papers on one topic crowd out the
    rest. Within each search, the best papers that have text and mention the molecule come
    first, preferring full abstracts.
    """
    name = molecule.lower()
    queues = []
    for papers in per_focus:
        candidates = [(p, assess_paper(p)) for p in papers]
        candidates = [
            (p, q) for p, q in candidates
            if q.recommendation != "not_recommended" and p.text and name in f"{p.title} {p.text}".lower()
        ]
        candidates.sort(key=lambda pq: (pq[0].abstract is not None, pq[1].score), reverse=True)
        queues.append(candidates)

    chosen: list[tuple[Paper, QualityAssessment]] = []
    seen: set[str] = set()
    while len(chosen) < k and any(queues):
        for queue in queues:
            while queue:
                paper, quality = queue.pop(0)
                key = normalize_title(paper.title)
                if key not in seen:
                    seen.add(key)
                    chosen.append((paper, quality))
                    break
            if len(chosen) >= k:
                break
    return chosen


def _summary(p: Paper, q: QualityAssessment) -> PaperSummary:
    return PaperSummary(
        title=p.title, authors=p.authors[:6], venue=p.venue, year=p.year, citations=p.citations,
        link=p.link, doi=p.doi, quality_score=q.score, quality_tier=q.tier,
        recommendation=q.recommendation, peer_reviewed=q.peer_reviewed, is_review=q.is_review,
        signals=q.signals, sources=p.sources,
    )
