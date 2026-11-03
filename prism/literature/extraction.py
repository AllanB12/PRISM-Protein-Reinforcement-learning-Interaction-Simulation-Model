"""Extract numeric molecule properties from paper abstracts, then combine them across papers.

The model reads ONE paper at a time (small local models are far more accurate that
way) and must quote its evidence. A value is kept only if its quoted sentence is in the
paper and contains that number, which filters out most hallucinations.
"""

from __future__ import annotations

import hashlib
import re
import statistics
import unicodedata

from langchain_core.language_models import BaseChatModel

from .cache import get_cache
from .paper import Paper, normalize_title
from .quality import QualityAssessment
from .schema import SCHEMA_VERSION, PaperExtraction, PropertyClaim, PropertyDetail, ValueSource
from .units import to_canonical

MAX_CLAIMS_PER_PAPER = 10
# Values within this tolerance count as the same measurement (rounding, slightly different conditions).
RELATIVE_TOLERANCE = 0.02
ABSOLUTE_TOLERANCE = {"C": 1.0}  # temperatures near 0 °C need an absolute tolerance
# Everything except temperatures in °C and logP must be positive.
MUST_BE_POSITIVE = {
    "molecular_mass", "critical_pressure", "density", "vapor_pressure", "enthalpy_of_vaporization",
    "heat_capacity", "dielectric_constant", "refractive_index", "viscosity", "surface_tension",
    "diffusion_coefficient", "water_solubility",
}

EXTRACTION_PROMPT = """\
Extract measured or reported physical and chemical properties of the pure molecule \
{molecule} from the research paper below.

Rules:
- Only include values the text explicitly states for pure {molecule}. Do not add outside knowledge.
- Skip values for mixtures or solutions (e.g. "{molecule}-water mixtures"), other compounds, \
or changes/differences ("increased by 5 °C").
- "value" is the number exactly as written; "unit" is the unit exactly as written.
- "evidence" must be copied word-for-word from the text and contain the number.
- Put measurement conditions (temperature, pressure) in "conditions" if stated.
- "smiles": only if a SMILES string is written in the text; otherwise null.
- If the paper reports no property values for pure {molecule}, set about_molecule to false.
- Return at most {max_claims} claims. It is fine to return none.

Properties (use exactly these names):
molecular_mass, boiling_point, melting_point, flash_point, critical_temperature, \
critical_pressure, density, vapor_pressure, enthalpy_of_vaporization, heat_capacity, \
dipole_moment, dielectric_constant, refractive_index, logp, viscosity, surface_tension, \
diffusion_coefficient, water_solubility

Title: {title}

Text: {text}
"""
# Changes whenever the prompt changes, so stale cached extractions aren't reused.
PROMPT_VERSION = hashlib.sha1(EXTRACTION_PROMPT.encode()).hexdigest()[:8]


def extract_from_paper(
    llm: BaseChatModel, model_name: str, molecule: str, paper: Paper
) -> PaperExtraction:
    """Extract verified property values from one paper, using the cache when possible."""
    cache = get_cache()
    key = f"{model_name}|{SCHEMA_VERSION}|{PROMPT_VERSION}|{molecule.lower()}|{paper.doi or normalize_title(paper.title)}"
    # The raw model output is cached and checked on every read, so improved checks
    # also apply to papers that were already read.
    cached = cache.get("extraction", key)
    if cached is not None:
        result = PaperExtraction(**cached)
    else:
        prompt = EXTRACTION_PROMPT.format(
            molecule=molecule, title=paper.title, text=paper.text, max_claims=MAX_CLAIMS_PER_PAPER
        )
        result = llm.with_structured_output(PaperExtraction, method="json_schema").invoke(prompt)
        cache.set("extraction", key, result.model_dump())

    text = f"{paper.title} {paper.text}"
    return PaperExtraction(
        about_molecule=result.about_molecule,
        smiles=result.smiles if result.smiles and result.smiles in text else None,
        claims=[] if not result.about_molecule else [
            c for c in result.claims[:MAX_CLAIMS_PER_PAPER]
            if is_supported(c, text) and is_about_molecule(c, molecule, paper.title) and is_plausible(c)
        ],
    )


def is_about_molecule(claim: PropertyClaim, molecule: str, title: str) -> bool:
    """The molecule must be named in the quoted evidence or the paper's title.

    Catches values for other compounds in the same abstract, e.g. "ranged from -5.9 kcal/mol
    for dichloromethane to -13.5 kcal/mol for toluene" in a paper that also mentions ethanol.
    """
    name = molecule.lower()
    return name in claim.evidence.lower() or name in title.lower()


def is_plausible(claim: PropertyClaim) -> bool:
    """Reject values that can't be physically right, such as a negative density."""
    if claim.property in MUST_BE_POSITIVE and claim.value <= 0:
        return False
    return True


def is_supported(claim: PropertyClaim, text: str) -> bool:
    """True if the quoted evidence is in the paper text and contains the claimed number."""
    evidence = _norm(claim.evidence.strip(" .\"'"))
    if len(evidence) < 5:
        return False
    if evidence not in _norm(text):
        # Allow light paraphrase (dropped words, changed punctuation) only.
        words = evidence.split()
        text_words = set(_norm(text).split())
        if sum(w in text_words for w in words) / len(words) < 0.9:
            return False
    return any(_close(n, claim.value) for n in numbers_in(claim.evidence))


def numbers_in(text: str) -> list[float]:
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    return [float(m.replace(",", "")) for m in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)]


def aggregate_values(
    extracted: list[tuple[Paper, QualityAssessment, PaperExtraction]],
) -> dict[str, PropertyDetail]:
    """Combine values for each property across papers.

    Values are converted to a standard unit, grouped when they agree within tolerance, and
    the group backed by the most (then best-quality) papers is chosen.
    """
    by_property: dict[str, list[tuple[ValueSource, bool]]] = {}
    for paper, quality, extraction in extracted:
        for c in extraction.claims:
            value, unit = to_canonical(c.property, c.value, c.unit)
            source = ValueSource(
                title=paper.title, link=paper.link, year=paper.year, venue=paper.venue,
                quality_tier=quality.tier, value=value, unit=unit, conditions=c.conditions,
                evidence=c.evidence,
            )
            by_property.setdefault(c.property, []).append((source, quality.recommendation == "recommended"))

    details = {}
    for prop, entries in by_property.items():
        clusters = _cluster(entries)
        best = max(clusters, key=lambda cl: (len({s.title for s, _ in cl}), sum(r for _, r in cl)))
        sources = _one_per_paper([s for s, _ in best])
        recommended = any(r for _, r in best)
        conflict = len(clusters) > 1
        if conflict or not recommended:
            confidence = "low"
        elif len(sources) >= 2:
            confidence = "high"
        else:
            confidence = "medium"
        details[prop] = PropertyDetail(
            value=round(statistics.median(s.value for s in sources), 6),
            unit=sources[0].unit,
            confidence=confidence,
            conflict=conflict,
            sources=sources,
            other_values=_one_per_paper([s for cl in clusters if cl is not best for s, _ in cl]),
        )
    return dict(sorted(details.items()))


def _cluster(entries: list[tuple[ValueSource, bool]]) -> list[list[tuple[ValueSource, bool]]]:
    clusters: list[list[tuple[ValueSource, bool]]] = []
    for entry in sorted(entries, key=lambda e: (e[0].unit, e[0].value)):
        s = entry[0]
        last = clusters[-1][-1][0] if clusters else None
        if last and last.unit == s.unit and _agree(last.value, s.value, s.unit):
            clusters[-1].append(entry)
        else:
            clusters.append([entry])
    return clusters


def _agree(a: float, b: float, unit: str) -> bool:
    if unit in ABSOLUTE_TOLERANCE:
        return abs(a - b) <= ABSOLUTE_TOLERANCE[unit]
    return abs(a - b) <= RELATIVE_TOLERANCE * max(abs(a), abs(b))


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _one_per_paper(sources: list[ValueSource]) -> list[ValueSource]:
    seen, out = set(), []
    for s in sources:
        if s.title not in seen:
            seen.add(s.title)
            out.append(s)
    return out


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‐-―−]", "-", text)  # unify dashes
    text = re.sub(r"[‘’“”]", "'", text)  # unify quotes
    text = re.sub(r"[^\w\s\-.'°%/+]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
