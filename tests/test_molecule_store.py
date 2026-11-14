"""Round trip through Allan's MoleculeDatabase (Chroma). Downloads Chroma's ~80 MB embedding
model the first time it runs on a machine."""

import pytest

pytest.importorskip("chromadb")

from prism.literature import report as report_module  # noqa: E402
from prism.literature.schema import Molecule, MoleculeReport, PropertyDetail, ValueSource  # noqa: E402
from prism.molecule_store import MoleculeStore, plain_name  # noqa: E402

ETHANOL = {"molecule": {"name": "ethanol", "smiles": "CCO"},
           "properties": {"density": {"value": 0.7893, "unit": "g/cm3"},
                          "boiling_point": {"value": 78.24, "unit": "C"}}}


def test_plain_name():
    assert plain_name("md17/ethanol") == "ethanol" and plain_name(" Ethanol ") == "Ethanol"


def test_save_and_get(tmp_path):
    store = MoleculeStore(tmp_path / "db")
    store.save(ETHANOL)
    assert store.names() == ["ethanol"]
    assert store.get("md17/Ethanol") == ETHANOL
    partial = store.get("ethanol", ["density", "viscosity"])
    assert partial["properties"] == {"density": {"value": 0.7893, "unit": "g/cm3"}}
    assert partial["not_available"] == ["viscosity"]
    assert store.get("methane") is None


def test_research_stores_the_literature_agent_output(tmp_path, monkeypatch):
    source = ValueSource(source="pubchem", title="t", quality_tier="database", value=0.7893, unit="g/cm3", evidence="e")
    fake = MoleculeReport(
        molecule=Molecule(name="ethanol", smiles="CCO"), generated_at="now", model="none",
        properties={"density": PropertyDetail(value=0.7893, unit="g/cm3", confidence="high", sources=[source])},
        gaps=["viscosity"],
    )
    monkeypatch.setattr(report_module, "build_molecule_report", lambda name, use_literature=False: fake)
    store = MoleculeStore(tmp_path / "db")
    result = store.research("md17/ethanol")
    assert result["stored"] and result["not_available"] == ["viscosity"]
    assert store.get("ethanol")["properties"]["density"]["value"] == 0.7893
