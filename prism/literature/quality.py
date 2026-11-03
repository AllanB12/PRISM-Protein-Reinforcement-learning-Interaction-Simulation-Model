"""Rule-based quality signals for a paper.

Deliberately transparent and conservative: it produces a score plus the reasons
behind it. Treat the output as evidence, not a verdict.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .paper import Paper, is_truncated

# Regexes matched against the lowercased venue / domain / URL. Not exhaustive -
# extend these as the project grows.
TOP_VENUES = (
    r"^nature\b", r"nature\.com", r"^science\b", r"science\.org", r"^cell$", r"cell\.com",
    r"\bpnas\b", r"proceedings of the national academy", r"\belife\b", r"^molecular cell",
    r"nucleic acids res", r"plos biology", r"\bembo\b", r"journal of molecular biology",
    r"^structure\b", r"lancet", r"\bnejm\b", r"new england journal",
    r"journal of the american chemical society", r"\bjacs\b",
    r"\bneurips\b", r"neural information processing systems", r"\bicml\b",
    r"international conference on machine learning", r"\biclr\b",
    r"international conference on learning representations",
)
REPUTABLE_VENUES = (
    r"journal of biological chemistry", r"^biochemistry", r"protein science", r"^proteins\b",
    r"bioinformatics", r"plos", r"scientific reports", r"\bfebs\b", r"biophysical journal",
    r"journal of chemical (information|theory)", r"journal of physical chemistry",
    r"journal of medicinal chemistry", r"pubs\.acs\.org", r"\bacs\b", r"frontiers in",
    r"international journal of molecular sciences", r"biochimica et biophysica", r"oncogene",
    r"cancer research", r"^neuron", r"^immunity", r"genes (&|and) development", r"genome research",
    r"communications biology", r"cell death", r"signal transduction and targeted therapy",
    r"archives of biochemistry", r"human mutation", r"transactions on machine learning research",
    # Physical chemistry / thermophysical property journals (small-molecule data)
    r"journal of chemical thermodynamics", r"journal of chemical (and|&) engineering data",
    r"fluid phase equilibria", r"journal of molecular liquids", r"journal of chemical physics",
    r"physical chemistry chemical physics", r"journal of solution chemistry", r"thermochimica acta",
    r"industrial (and|&) engineering chemistry research", r"aiche journal",
    r"international journal of thermophysics", r"journal of physical and chemical reference data",
    r"openreview\.net", r"springer", r"wiley", r"elsevier", r"sciencedirect", r"ncbi\.nlm\.nih\.gov",
)
# Full names used to recognise venues that Google Scholar cuts short ("Journal of Biological …").
KNOWN_VENUE_NAMES = (
    "journal of biological chemistry", "journal of molecular biology",
    "proceedings of the national academy of sciences", "nucleic acids research",
    "journal of chemical information and modeling", "journal of chemical theory and computation",
    "journal of physical chemistry b", "the journal of physical chemistry b",
    "journal of the american chemical society", "journal of medicinal chemistry",
    "acs medicinal chemistry letters", "biophysical journal", "biochimica et biophysica acta",
    "international journal of molecular sciences", "plos computational biology", "plos one",
    "communications biology", "scientific reports", "protein science", "cancer research",
    "nature structural & molecular biology", "nature chemical biology", "nature communications",
    "nature reviews drug discovery", "nature reviews cancer", "signal transduction and targeted therapy",
    "archives of biochemistry and biophysics", "cell death & differentiation",
    "transactions on machine learning research", "frontiers in molecular biosciences",
)
PREPRINT_MARKERS = ("biorxiv", "medrxiv", "arxiv", "chemrxiv", "preprints.org", "research square", "ssrn")
# Conference abstracts and posters are only lightly reviewed, unlike full conference papers.
CONFERENCE_MARKERS = (r"\bposter\b", r"indico\.", r"\bconference\b", r"\bsymposium\b", r"\bmeeting\b", r"\babstracts?\b")
# Publishers repeatedly flagged for predatory practices. Matching one is a red
# flag that warrants manual review, not proof of bad science.
PREDATORY_MARKERS = (
    "omics international", "omicsonline", "scirp", "scientific research publishing",
    "science publishing group", "sciencepg", "juniper publishers", "lupine publishers",
    "austin publishing", "longdom", "imedpub", "crimson publishers", "academic journals",
    "global journals", "waset", "world academy of science, engineering",
)
NON_RESEARCH_TYPES = {"editorial", "comment", "letter", "news", "erratum", "published erratum"}

Recommendation = Literal["recommended", "caution", "not_recommended"]


@dataclass
class QualityAssessment:
    score: int  # 0-100
    tier: str  # "strong" | "moderate" | "weak" | "red_flag"
    signals: list[str] = field(default_factory=list)
    peer_reviewed: bool | None = None
    is_review: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def recommendation(self) -> Recommendation:
        if self.tier == "red_flag":
            return "not_recommended"
        if self.tier == "strong" or (self.tier == "moderate" and self.peer_reviewed):
            return "recommended"
        return "caution"


def assess_paper(paper: Paper, today: dt.date | None = None) -> QualityAssessment:
    current_year = (today or dt.date.today()).year
    signals: list[str] = []
    score = 0.0
    venue = _expand_truncated(paper.venue)
    fields = [f.lower() for f in (venue, paper.source_domain, paper.url) if f]
    haystack = " ".join(fields)
    title = paper.title.lower()
    pub_types = {t.lower() for t in paper.publication_types}
    is_review = bool(pub_types & {"review", "review-article", "systematic review"})

    if paper.is_retracted:
        return QualityAssessment(0, "red_flag", ["Marked as retracted by the publisher/database"], None, is_review)
    if (
        title.startswith(("retracted", "retraction", "[retracted"))
        or "retraction notice" in title
        or "retraction of publication" in pub_types
    ):
        return QualityAssessment(0, "red_flag", ["Retraction notice or retracted paper"], None, is_review)

    # Citation velocity (citations per year since publication), log-scaled: up to 40 pts.
    age = max(1, current_year - paper.year + 1) if paper.year else None
    if age:
        per_year = paper.citations / age
        score += min(40.0, 20.0 * math.log10(1 + per_year))
        signals.append(f"{paper.citations} citations over ~{age} yr ({per_year:.1f}/yr)")
        if age <= 2:
            signals.append("Recent paper - low citation count is expected, weigh venue more")
    else:
        score += min(30.0, 8.0 * math.log10(1 + paper.citations))
        signals.append(f"{paper.citations} citations; publication year unknown")
    if paper.influential_citations and paper.influential_citations >= 10:
        score += 5
        signals.append(f"{paper.influential_citations} influential citations (Semantic Scholar)")

    # Venue: up to 35 pts, or a heavy penalty.
    peer_reviewed: bool | None = None
    if any(m in haystack for m in PREDATORY_MARKERS):
        score -= 40
        signals.append("Venue/publisher matches a known predatory-publisher list - verify manually")
    elif paper.is_preprint or any(m in haystack for m in PREPRINT_MARKERS):
        score += 8
        peer_reviewed = False
        signals.append("Preprint - not peer reviewed")
    elif _matches(fields, TOP_VENUES):
        score += 35
        peer_reviewed = True
        signals.append(f"High-impact venue ({venue or paper.source_domain})")
    elif _matches(fields, REPUTABLE_VENUES):
        score += 25
        peer_reviewed = True
        signals.append(f"Established peer-reviewed venue ({venue or paper.source_domain})")
    elif _matches(fields, CONFERENCE_MARKERS):
        score += 8
        signals.append("Conference abstract/poster - not a full peer-reviewed paper")
    elif venue:
        score += 12
        signals.append(f"Venue not in reference lists ({venue}) - unknown reputation")
    else:
        signals.append("No venue information")

    # Article type: reviews are fine for an overview; editorials/comments carry no new data.
    if is_review:
        signals.append("Review article - good overview; cite the primary studies for specific values")
    if pub_types & NON_RESEARCH_TYPES and not is_review:
        score -= 10
        signals.append("Not original research (editorial/comment/letter)")

    # Recency: up to 10 pts. Older work isn't bad, but protein-function claims get revised.
    if paper.year:
        score += max(0.0, 10.0 - (current_year - paper.year) / 2)

    # Accessibility / completeness: up to 15 pts.
    if paper.pdf_url:
        score += 5
        signals.append("Full text available")
    if len(paper.authors) >= 2:
        score += 5
    if paper.text:
        score += 5

    score_int = int(max(0, min(100, round(score))))
    if score < 0 or "predatory" in " ".join(signals):
        tier = "red_flag"
    elif score_int >= 65:
        tier = "strong"
    elif score_int >= 40:
        tier = "moderate"
    else:
        tier = "weak"
    return QualityAssessment(score_int, tier, signals, peer_reviewed, is_review)


def _expand_truncated(venue: str | None) -> str | None:
    """Map a cut-off venue like "Journal of Biological …" to its full known name."""
    if not is_truncated(venue):
        return venue
    prefix = venue.rstrip().rstrip("….").strip().lower()
    if len(prefix) >= 8:
        for name in KNOWN_VENUE_NAMES:
            if name.startswith(prefix):
                return name
    return prefix


def _matches(fields: list[str], patterns: tuple[str, ...]) -> bool:
    return any(re.search(p, f) for p in patterns for f in fields)
