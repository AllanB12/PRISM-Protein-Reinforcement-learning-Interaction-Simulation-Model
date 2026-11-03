"""Live evaluation: does the search find well-known papers, and does it grade them well?

Hits the real literature APIs (no LLM). Re-run after changing sources or scoring and
compare. Add cases as the project grows - especially proteins PRISM will simulate.

  .venv\\Scripts\\python scripts\\eval_literature.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from prism.literature.paper import merge_papers  # noqa: E402
from prism.literature.quality import assess_paper  # noqa: E402
from prism.literature.search import search_literature  # noqa: E402

# (protein, focus, distinctive lowercase fragments of titles that a good search should find)
CASES = [
    ("KRAS G12C", "", [
        "allosterically control gtp affinity",  # Ostrem et al., Nature 2013
        "covalent g12c-specific inhibitor",  # Janes et al., Cell 2018
        "amg 510 drives anti-tumour immunity",  # Canon et al., Nature 2019
    ]),
    ("MDM2", "p53", [
        "mdm2 oncoprotein bound to the p53",  # Kussie et al., Science 1996
        "small-molecule antagonists of mdm2",  # Vassilev et al., Science 2004 (nutlins)
    ]),
    ("green fluorescent protein", "crystal structure", [
        "crystal structure of the aequorea victoria green fluorescent protein",  # Ormö et al., Science 1996
    ]),
    ("chignolin", "", [
        "10 residue folded peptide designed by segment statistics",  # Honda et al., Structure 2004
    ]),
]


def main() -> None:
    found_total = expected_total = 0
    for protein, focus, expected in CASES:
        result = search_literature(protein, focus, max_results=10)
        papers = sorted(merge_papers(result.papers), key=lambda p: assess_paper(p).score, reverse=True)
        print(f"\n=== {protein} {focus} — {len(papers)} papers")
        for w in result.warnings:
            print(f"  ! {w}")
        for fragment in expected:
            expected_total += 1
            match = next(((i, p) for i, p in enumerate(papers, 1) if fragment in p.title.lower()), None)
            if match:
                found_total += 1
                rank, p = match
                q = assess_paper(p)
                print(f"  FOUND  rank {rank:>2}  {q.tier:<8} {q.recommendation:<12} {p.title[:70]}")
            else:
                print(f"  MISSED {fragment}")
    print(f"\nRecall: {found_total}/{expected_total} expected papers found")


if __name__ == "__main__":
    main()
