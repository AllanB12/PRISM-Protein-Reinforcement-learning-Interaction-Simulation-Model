"""Build a MoleculeReport: PubChem first, then the literature for whatever PubChem lacks.

Literature path: search -> score -> read top papers -> extract values -> combine.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter

from langchain_core.language_models import BaseChatModel

from . import pubchem
from .extraction import aggregate_values, extract_from_paper
from .llm import DEFAULT_MODEL, make_llm
from .paper import Paper, merge_papers, normalize_title
from .quality import QualityAssessment, assess_paper
from .schema import ALL_PROPERTIES, Molecule, MoleculeReport, PaperSummary, PropertyDetail, ValueSource
from .search import search_literature
from .units import significant

log = logging.getLogger(__name__)

# Search angles used when many properties are missing (e.g. the molecule isn't in PubChem).
DEFAULT_FOCI = (
    "thermophysical properties",
    "density OR viscosity",
    "boiling point OR vapor pressure",
    "molecular dynamics",
)
# When only a few properties are missing, search for each one directly.
MAX_TARGETED_FOCI = 4
SEARCH_TERMS = {
    "logp": "partition coefficient",
    "dielectric_constant": "dielectric constant OR permittivity",
    "enthalpy_of_vaporization": "enthalpy of vaporization",
    "water_solubility": "aqueous solubility",
}
MAX_PAPERS_IN_REPORT = 25


def build_molecule_report(
    molecule: str,
    focus: str = "",
    model: str = DEFAULT_MODEL,
    papers_to_read: int = 12,
    results_per_search: int = 8,
    llm: BaseChatModel | None = None,
    use_pubchem: bool = True,
    use_literature: bool = True,
) -> MoleculeReport:
    warnings: list[str] = []
    properties: dict[str, PropertyDetail] = {}
    smiles: str | None = None
    cid: int | None = None

    if use_pubchem:
        try:
            record = pubchem.lookup(molecule)
            cid, smiles = record.cid, record.smiles
            properties = pubchem_properties(record)
            log.info("PubChem CID %d: %d properties", cid, len(properties))
        except pubchem.PubChemNotFound as e:
            warnings.append(f"{e}; using the literature only")
        except Exception as e:
            warnings.append(f"PubChem lookup failed ({e}); using the literature only")

    missing = [p for p in ALL_PROPERTIES if p not in properties]
    papers: list[PaperSummary] = []
    if use_literature and missing:
        llm = llm or make_llm(model, thinking=False)  # extraction is a fill-in-the-form task
        found, lit_smiles, papers, lit_warnings = _from_literature(
            molecule, missing, focus, model, llm, papers_to_read, results_per_search
        )
        properties.update({p: d for p, d in found.items() if p in missing})
        smiles = smiles or lit_smiles
        warnings.extend(w for w in lit_warnings if w not in warnings)
    if not smiles:
        warnings.append("No SMILES found")

    return MoleculeReport(
        molecule=Molecule(name=molecule, smiles=smiles),
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        model=model,
        pubchem_cid=cid,
        properties={p: properties[p] for p in ALL_PROPERTIES if p in properties},
        papers=papers,
        gaps=[p for p in ALL_PROPERTIES if p not in properties],
        warnings=warnings,
    )


def pubchem_properties(record: pubchem.PubChemRecord) -> dict[str, PropertyDetail]:
    """Turn a PubChem record into property details, choosing one value per property."""

    def source(value: float, unit: str, venue: str, evidence: str, conditions: str | None = None) -> ValueSource:
        return ValueSource(
            source="pubchem", title=f"PubChem CID {record.cid}: {venue}", link=record.url, venue=venue,
            quality_tier="database", value=significant(value), unit=unit, conditions=conditions, evidence=evidence,
        )

    def from_value(v: pubchem.PubChemValue) -> ValueSource:
        conditions = f"at {v.temperature_c:g} °C" if v.temperature_c is not None else None
        return source(v.value, v.unit, v.source, v.text, conditions)

    details: dict[str, PropertyDetail] = {}
    if record.molecular_mass:
        details["molecular_mass"] = PropertyDetail(
            value=record.molecular_mass, unit="g/mol", confidence="high",
            sources=[source(record.molecular_mass, "g/mol", "PubChem (computed from formula)",
                            f"Molecular weight {record.molecular_mass} g/mol")],
        )
    for prop, candidates in record.values.items():
        chosen, agreeing, others = pubchem.choose(prop, candidates)
        agreeing.sort(key=lambda c: c is not chosen)  # chosen value first
        details[prop] = PropertyDetail(
            value=significant(chosen.value), unit=chosen.unit,
            confidence="high" if len(agreeing) >= 2 else "medium",
            sources=[from_value(c) for c in agreeing], other_values=[from_value(c) for c in others],
        )
    if "logp" not in details and record.xlogp is not None:
        details["logp"] = PropertyDetail(  # a computed estimate, so never "high"
            value=record.xlogp, unit="", confidence="medium",
            sources=[source(record.xlogp, "", "PubChem (XLogP3, computed)",
                            f"XLogP3 = {record.xlogp} (computed estimate, not measured)", "computed")],
        )
    return details


def _from_literature(molecule, missing, focus, model, llm, papers_to_read, results_per_search):
    """Search and read papers for the missing properties. Returns (properties, smiles, papers, warnings)."""
    if len(missing) <= MAX_TARGETED_FOCI:
        foci = tuple(SEARCH_TERMS.get(p, p.replace("_", " ")) for p in missing)
    else:
        foci = DEFAULT_FOCI
    if focus:
        foci = (focus,) + foci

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

    smiles = Counter(e.smiles for _, _, e in extracted if e.smiles).most_common(1)
    papers = [_summary(p, q) for p, q in scored[:MAX_PAPERS_IN_REPORT]]
    return aggregate_values(extracted), smiles[0][0] if smiles else None, papers, warnings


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
