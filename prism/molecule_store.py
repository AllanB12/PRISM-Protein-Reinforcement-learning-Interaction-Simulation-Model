"""The molecule property database (the "Vector Database" in the architecture diagram).

Wraps Allan's MoleculeDatabase (molecule_database.py at the repo root, backed by Chroma).
The Literature Review Agent writes its compact output here, and the LLM front end reads it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "molecule_db"


def _molecule_database_class():
    # Loaded by path so it works no matter which directory Python was started from.
    spec = importlib.util.spec_from_file_location("molecule_database", ROOT / "molecule_database.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MoleculeDatabase


def plain_name(name: str) -> str:
    """Simulation runs use 'md17/ethanol'; the property database uses 'ethanol'."""
    return name.strip().split("/", 1)[-1]


class MoleculeStore:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self.db = _molecule_database_class()(str(self.path))

    def names(self) -> list[str]:
        records = self.db.collection.get(where={"kind": "record"}, include=["metadatas"])
        return sorted(m["name"] for m in records["metadatas"])

    def get(self, name: str, properties: list[str] | None = None) -> dict[str, Any] | None:
        """The stored record, optionally only some properties; None if the molecule isn't stored."""
        record = self.db.search(plain_name(name))
        if record is None or not properties:
            return record
        stored = record.get("properties", {})
        result = {"molecule": record["molecule"], "properties": {p: stored[p] for p in properties if p in stored}}
        missing = [p for p in properties if p not in stored]
        if missing:
            result["not_available"] = missing
        return result

    def save(self, summary: dict[str, Any]) -> None:
        """Store a compact {molecule, properties} record, replacing any earlier one."""
        self.db.store(summary)

    def research(self, name: str, use_literature: bool = False) -> dict[str, Any]:
        """Look a molecule up with the Literature Review Agent and store the result.

        PubChem only by default (about 10 seconds); with the literature step it takes 1-2 minutes.
        """
        from prism.literature.report import build_molecule_report  # deferred: heavy imports

        report = build_molecule_report(plain_name(name), use_literature=use_literature)
        summary = report.summary().model_dump()
        if report.properties or report.molecule.smiles:
            self.save(summary)
        return {**summary, "not_available": report.gaps, "warnings": report.warnings,
                "stored": bool(report.properties or report.molecule.smiles)}
