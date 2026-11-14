"""Output contract between the Literature Review Agent and the Orchestrator.

Two outputs per molecule:
  * MoleculeProperties - the compact format the Orchestrator uses:
        {"molecule": {"name": "Ethanol", "smiles": "CCO"},
         "properties": {"boiling_point": {"value": 78.37, "unit": "C"}, ...}}
  * MoleculeReport - the details behind it: every value found, its source (PubChem or a paper),
    the original text or quoted evidence, confidence, conflicts, papers searched, gaps and warnings.

See docs/literature_agent.md. Bump SCHEMA_VERSION on any breaking change so consumers
(and cached extractions) can tell versions apart.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "2.1"

# Fixed property names keep keys consistent across molecules and runs.
PropertyName = Literal[
    "molecular_mass",
    "boiling_point",
    "melting_point",
    "flash_point",
    "critical_temperature",
    "critical_pressure",
    "density",
    "vapor_pressure",
    "enthalpy_of_vaporization",
    "heat_capacity",
    "dipole_moment",
    "dielectric_constant",
    "refractive_index",
    "logp",
    "viscosity",
    "surface_tension",
    "diffusion_coefficient",
    "water_solubility",
]
ALL_PROPERTIES: tuple[str, ...] = PropertyName.__args__  # type: ignore[attr-defined]


# ---- What the LLM extracts from ONE paper ---------------------------------------

class PropertyClaim(BaseModel):
    property: PropertyName
    value: float = Field(description="The number exactly as reported in the text")
    unit: str = Field(description='Unit as written in the text, e.g. "°C", "K", "g/cm3", "kg m-3"; "" if unitless')
    conditions: str | None = Field(None, description='Measurement conditions if stated, e.g. "at 25 °C", "at 1 atm"')
    evidence: str = Field(description="A sentence or phrase copied word-for-word from the text that states this value")


class PaperExtraction(BaseModel):
    about_molecule: bool = Field(description="True if the paper reports properties of the pure molecule itself")
    smiles: str | None = Field(None, description="SMILES string, only if it is written in the text")
    claims: list[PropertyClaim] = Field(default_factory=list)


# ---- Compact output (the format the Orchestrator receives) ----------------------

class Molecule(BaseModel):
    name: str
    smiles: str | None = None


class PropertyValue(BaseModel):
    value: float
    unit: str


class MoleculeProperties(BaseModel):
    molecule: Molecule
    properties: dict[str, PropertyValue] = Field(default_factory=dict)


# ---- Detailed output (sources and confidence behind every value) -----------------

class ValueSource(BaseModel):
    source: Literal["pubchem", "literature"] = "literature"
    title: str
    link: str | None = None
    year: int | None = None
    venue: str | None = Field(None, description="Journal, or the database PubChem took the value from (e.g. HSDB)")
    quality_tier: str = Field(description='Paper quality tier, or "database" for PubChem')
    value: float
    unit: str
    conditions: str | None = None
    evidence: str = Field(description="The quoted sentence (literature) or the original PubChem text")


class PropertyDetail(BaseModel):
    value: float
    unit: str
    confidence: Literal["high", "medium", "low"]
    conflict: bool = Field(False, description="True if papers report clearly different values")
    sources: list[ValueSource] = Field(description="Entries supporting the chosen value")
    other_values: list[ValueSource] = Field(
        default_factory=list, description="Entries with different values, e.g. measured at other temperatures"
    )


class PaperSummary(BaseModel):
    title: str
    authors: list[str]
    venue: str | None
    year: int | None
    citations: int
    link: str | None
    doi: str | None
    quality_score: int
    quality_tier: str
    recommendation: Literal["recommended", "caution", "not_recommended"]
    peer_reviewed: bool | None
    is_review: bool
    signals: list[str]
    sources: list[str]


class MoleculeReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    molecule: Molecule
    generated_at: str
    model: str
    pubchem_cid: int | None = None
    properties: dict[str, PropertyDetail] = Field(default_factory=dict)
    papers: list[PaperSummary] = Field(default_factory=list, description="Papers searched (only for gaps PubChem left)")
    gaps: list[str] = Field(default_factory=list, description="Properties with no value found")
    warnings: list[str] = Field(default_factory=list, description="Source failures or other caveats")

    def summary(self) -> MoleculeProperties:
        """The compact format: just the chosen value and unit for each property."""
        return MoleculeProperties(
            molecule=self.molecule,
            properties={k: PropertyValue(value=d.value, unit=d.unit) for k, d in self.properties.items()},
        )
