# Literature Review Agent: output contract

This is what the Orchestrator, or any other component, receives when it asks the Literature
Review Agent about a small molecule. The code version is
[`prism/literature/schema.py`](../prism/literature/schema.py) (schema version `2.1`).

**Please review the property list below.** If the Molecular Simulation Anomaly Agent or the
database needs a property that isn't listed, add it to `PropertyName` in `schema.py` (and its
standard unit in `units.py`), then bump `SCHEMA_VERSION`.

## Where the values come from

1. **PubChem first.** This gives the SMILES, the molecular mass, and measured values that
   PubChem collects from curated sources (CRC Handbook, HSDB, NTP, DrugBank…).
2. **Literature for the gaps.** For properties PubChem doesn't have, the agent searches
   papers and has a local model read their abstracts.

PubChem's value always wins when both sources have one.

## How to call it

As a LangChain tool, from any agent. It returns the compact format below as a JSON string:

```python
from prism.literature import ORCHESTRATOR_TOOLS   # [get_molecule_properties]
create_agent(model, tools=[*ORCHESTRATOR_TOOLS, ...])
```

As plain Python:

```python
from prism.literature import build_molecule_report

report = build_molecule_report("ethanol")                         # PubChem + literature
report = build_molecule_report("ethanol", use_literature=False)   # PubChem only, ~10 s
report.summary()   # MoleculeProperties: the compact format
report             # MoleculeReport: the details
```

From the command line. This writes `ethanol.json` and `ethanol.details.json`:

```powershell
.venv\Scripts\python -m prism.literature "ethanol" --report --out ethanol.json
.venv\Scripts\python -m prism.literature "ethanol" --report --pubchem-only --out ethanol.json
```

## Compact format: `MoleculeProperties`

```json
{
    "molecule": {
        "name": "ethanol",
        "smiles": "CCO"
    },
    "properties": {
        "molecular_mass": {"value": 46.07, "unit": "g/mol"},
        "boiling_point": {"value": 78.24, "unit": "C"},
        "density": {"value": 0.7893, "unit": "g/cm3"}
    }
}
```

| Field | Meaning |
|---|---|
| `molecule.name` | The name that was asked for |
| `molecule.smiles` | SMILES from PubChem (or from a paper if PubChem doesn't know the molecule), else `null` |
| `properties` | One entry per property found, keyed by the fixed names below. **Properties that weren't found are left out**, never guessed. |
| `value` | A number, already converted to the property's standard unit, rounded to 6 significant figures |
| `unit` | Always the standard unit for that property, so consumers never need to convert |

## Properties and standard units

| Property | Unit | Property | Unit |
|---|---|---|---|
| `molecular_mass` | `g/mol` | `enthalpy_of_vaporization` | `kJ/mol` |
| `boiling_point` | `C` | `heat_capacity` | `J/(mol*K)` |
| `melting_point` | `C` | `dipole_moment` | `D` |
| `flash_point` | `C` | `dielectric_constant` | `""` (none) |
| `critical_temperature` | `C` | `refractive_index` | `""` (none) |
| `critical_pressure` | `MPa` | `logp` | `""` (none) |
| `density` | `g/cm3` | `viscosity` | `mPa*s` |
| `vapor_pressure` | `kPa` | `surface_tension` | `mN/m` |
| `water_solubility` | `g/L` | `diffusion_coefficient` | `cm2/s` |

PubChem values in units the converter doesn't recognize are skipped. A paper value in an
unrecognized unit keeps its original unit, so check `unit` before using a value.

## Details format: `MoleculeReport`

The same data, plus everything needed to check where it came from.

| Field | Meaning |
|---|---|
| `schema_version`, `generated_at`, `model` | Contract version, when it was generated, and which local model read the papers |
| `molecule` | Same as the compact format |
| `pubchem_cid` | PubChem compound ID, or `null` if PubChem doesn't know the molecule |
| `properties` | For each property: `value`, `unit`, `confidence`, `conflict`, `sources` (entries supporting the value), and `other_values` (entries with different values, e.g. measured at other temperatures) |
| `papers` | Papers searched for the gaps, best first, each with a quality score, tier, and `recommended` / `caution` / `not_recommended` recommendation. Empty if no literature search was needed |
| `gaps` | Property names with no value found |
| `warnings` | Sources that failed or were skipped, e.g. Google Scholar blocking |

Each entry in `sources` and `other_values` has:

| Field | PubChem entry | Paper entry |
|---|---|---|
| `source` | `"pubchem"` | `"literature"` |
| `title`, `link` | PubChem compound page | The paper |
| `venue` | The database PubChem took it from, e.g. `Hazardous Substances Data Bank (HSDB)` | The journal |
| `quality_tier` | `"database"` | The paper's quality tier |
| `value`, `unit` | Converted value | Converted value |
| `conditions` | Measurement temperature, e.g. `at 20 °C`, or `computed` | As stated in the paper |
| `evidence` | PubChem's original text, e.g. `0.7893 g/cu cm at 20 °C` | The quoted sentence |

### How the value and confidence are chosen

**PubChem:** for temperature-dependent properties (density, vapor pressure, viscosity…),
values measured between 15 and 30 °C are preferred, then values with no stated
temperature. The entry closest to the median of that group is chosen, so the value always
matches a real PubChem entry.

**Literature:** values that agree within 2% (or 1 °C for temperatures) count as the same
measurement. The group supported by the most papers is chosen, and its median is reported.

| Confidence | Meaning |
|---|---|
| **high** | PubChem: 2 or more entries agree. Literature: 2 or more papers agree, at least one recommended |
| **medium** | PubChem: a single entry, or the computed XLogP3 estimate for `logp`. Literature: one recommended paper |
| **low** | Literature only: lower-quality papers (preprints, unknown journals), **or** papers disagree (`conflict: true`) |

The compact format doesn't include confidence. If a consumer needs to ignore low-confidence
values, it should read the details format.

## Guarantees

**PubChem values** are skipped when they are bounds ("greater than 100 mg/mL"),
qualitative ("miscible"), zero or negative for a property that must be positive ("0 mmHg
(approx)"), or in an unrecognized unit. Compounds that decompose before boiling get no
boiling point.

**Literature values** are only kept if all of these hold:

- The quoted evidence sentence appears in the paper's title or abstract.
- That sentence contains the reported number.
- The molecule is named in the sentence or in the paper's title. This stops values for
  other compounds in the same abstract from being picked up.
- The value is physically possible. For example, a negative density or viscosity is rejected.

Retracted papers and papers from known predatory publishers are never read.

## Known limitations (as of 2026-11-10)

- **Coverage varies by molecule.** From PubChem: ethanol and benzene 14 properties, toluene 12,
  naphthalene 11, water 10, aspirin 7, uracil and malonaldehyde 3–4.
- **Some properties are rarely found.** PubChem has no heat capacity, dipole moment,
  dielectric constant or diffusion coefficient for most molecules, and abstracts rarely
  state them (the literature step found none for ethanol).
- **Temperature-dependent values** are as close to room temperature as PubChem offers; check
  `conditions`. Ethanol's vapor pressure, for example, comes from a measurement at 19 °C.
- **Abstracts only.** Values that only appear in a paper's full text or tables are missed.
- **Google Scholar blocks quickly**, so the literature search relies on Europe PMC, which is
  biomedical and has limited physical chemistry coverage. Semantic Scholar is rate-limited
  without a free API key.
- **Speed:** PubChem only takes about 10 seconds. With the literature step, about 1–2
  minutes. Repeat lookups use the 30-day cache in `.cache/literature.sqlite`. Pass
  `--no-cache` to refresh.
