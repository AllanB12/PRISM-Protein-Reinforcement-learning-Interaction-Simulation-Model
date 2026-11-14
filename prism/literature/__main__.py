"""CLI.

  python -m prism.literature "ethanol"                     # find and grade papers (chat agent)
  python -m prism.literature "ethanol" --report            # extract properties (JSON)
  python -m prism.literature "ethanol" --report --out ethanol.json   # + ethanol.details.json
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    # Windows consoles default to a legacy code page that garbles en dashes, ellipses, etc.
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()

    parser = argparse.ArgumentParser(description="Find research papers about a molecule and extract its properties.")
    parser.add_argument("query", help='Molecule to research, e.g. "ethanol" or "aspirin"')
    parser.add_argument("--report", action="store_true", help="Extract properties (JSON) instead of listing papers")
    parser.add_argument("--focus", default="", help="Extra search topic for --report, e.g. 'dielectric constant'")
    parser.add_argument("--out", type=Path, help="Write --report output here; details go to <name>.details.json")
    parser.add_argument("--model", help="Ollama model name (default: PRISM_MODEL or qwen3:14b)")
    parser.add_argument("--thinking", action="store_true", help="Enable the model's thinking mode (slower)")
    parser.add_argument("--no-cache", action="store_true", help="Ignore and don't write the local cache")
    parser.add_argument("--pubchem-only", action="store_true", help="Skip the literature search (fast, no Ollama needed)")
    parser.add_argument("--no-pubchem", action="store_true", help="Use the literature only")
    parser.add_argument("--store", nargs="?", const="molecule_db", metavar="PATH",
                        help="Also save --report output to the molecule database (default folder: molecule_db)")
    args = parser.parse_args()

    if args.no_cache:
        from .cache import Cache, set_cache

        set_cache(Cache(None))
    if args.thinking:
        import os

        os.environ["PRISM_THINKING"] = "1"

    from .llm import DEFAULT_MODEL

    model = args.model or DEFAULT_MODEL
    if args.report:
        from .report import build_molecule_report

        # Progress from our pipeline only; scholarly and the HTTP client are very chatty.
        logging.basicConfig(level=logging.WARNING, format="%(message)s")
        logging.getLogger("prism").setLevel(logging.INFO)
        report = build_molecule_report(
            args.query, args.focus, model=model,
            use_pubchem=not args.no_pubchem, use_literature=not args.pubchem_only,
        )
        output = report.summary().model_dump_json(indent=4)
        if args.out:
            details = args.out.with_name(f"{args.out.stem}.details.json")
            args.out.write_text(output, encoding="utf-8")
            details.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            print(f"Wrote {len(report.properties)} properties to {args.out} (sources in {details})")
        else:
            print(output)
        if args.store:
            from prism.molecule_store import MoleculeStore

            MoleculeStore(args.store).save(report.summary().model_dump())
            print(f"Saved {report.molecule.name} to the molecule database in {args.store}")
    else:
        from .agent import research_molecule

        print(research_molecule(args.query, model=model))


if __name__ == "__main__":
    main()
