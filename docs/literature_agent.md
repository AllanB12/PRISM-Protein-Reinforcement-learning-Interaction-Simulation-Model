# Literature Review Agent: output contract

This is what the Orchestrator, or any other component, receives when it asks the Literature
Review Agent about a small molecule. The code version is
[`prism/literature/schema.py`](../prism/literature/schema.py) (schema version `2.0`).

**Please review the property list below.** If the Molecular Simulation Anomaly Agent or the
database needs a property that isn't listed, add it to `PropertyName` in `schema.py` (and its
standard unit in `units.py`), then bump `SCHEMA_VERSION`.

## How to call it

As a LangChain tool, from any agent. It returns the compact format below as a JSON string:

```python
from prism.literature import ORCHESTRATOR_TOOLS   # [get_molecule_properties]
create_agent(model, tools=[*ORCHESTRATOR_TOOLS, ...])
```

As plain Python:

```python
from prism.literature import build_molecule_report

report = build_molecule_report("ethanol")
report.summary()   # MoleculeProperties: the compact format
report             # MoleculeReport: the details
```

From the command line. This writes `ethanol.json` and `ethanol.details.json`:

```powershell
.venv\Scripts\python -m prism.literature "ethanol" --report --out ethanol.json
```

## Compact format: `MoleculeProperties`

```json
{
    "molecule": {
        "name": "Ethanol",
        "smiles": "CCO"
    },
    "properties": {
        "molecular_mass": {"value": 46.07, "unit": "g/mol"},
        "boiling_point": {"value": 78.37, "unit": "C"},
        "density": {"value": 0.789, "unit": "g/cm3"}
    }
}
```

| Field | Meaning |
|---|---|
| `molecule.name` | The name that was asked for |
| `molecule.smiles` | SMILES string, or `null` if none appeared in the papers read |
| `properties` | One entry per property found, keyed by the fixed names below. **Properties that weren't found are left out**, never guessed. |
| `value` | A number, already converted to the property's standard unit |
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

If a paper uses a unit the converter doesn't recognize, the value keeps its original unit.
Check `unit` before using a value.

## Details format: `MoleculeReport`

The same data, plus everything needed to check where it came from.

| Field | Meaning |
|---|---|
| `schema_version`, `generated_at`, `model` | Contract version, when it was generated, and which local model read the papers |
| `molecule` | Same as the compact format |
| `properties` | For each property: `value`, `unit`, `confidence`, `conflict`, `sources` (papers supporting the value), and `other_values` (papers reporting a different value) |
| `papers` | Up to 25 papers found, best first, each with a quality score, tier, and `recommended` / `caution` / `not_recommended` recommendation |
| `gaps` | Property names with no value found |
| `warnings` | Sources that failed or were skipped, e.g. Google Scholar blocking |

Each entry in `sources` and `other_values` has the paper's `title`, `link`, `year`, `venue`,
`quality_tier`, the `value` and `unit` it reported (converted), any measurement `conditions`
(e.g. "at 25 °C"), and the quoted `evidence` sentence.

### How the value and confidence are chosen

Values that agree within 2% (or 1 °C for temperatures) count as the same measurement. The
group supported by the most papers is chosen, and its median is reported.

| Confidence | Meaning |
|---|---|
| **high** | 2 or more papers agree, at least one of them recommended |
| **medium** | One recommended paper |
| **low** | Only lower-quality papers (preprints, unknown journals), **or** papers disagree (`conflict: true`, disagreeing values listed in `other_values`) |

The compact format doesn't include confidence. If a consumer needs to ignore low-confidence
values, it should read the details format.

## Guarantees

A value is only kept if all of these hold:

- The quoted evidence sentence appears in the paper's title or abstract.
- That sentence contains the reported number.
- The molecule is named in the sentence or in the paper's title. This stops values for
  other compounds in the same abstract from being picked up.
- The value is physically possible. For example, a negative density or viscosity is rejected.

Retracted papers and papers from known predatory publishers are never read.

## Known limitations (as of 2026-11-03)

- **Sparse results for common molecules.** Values come only from abstracts, and abstracts
  rarely restate textbook properties. In testing, ethanol returned **no** properties and no
  SMILES. A free database such as PubChem would fix this and is the planned next step.
- **SMILES is usually `null`** for the same reason.
- **Abstracts only.** Values that only appear in a paper's full text or tables are missed.
- **Google Scholar blocks quickly**, so in practice the search relies on Europe PMC, which is
  biomedical and has limited physical chemistry coverage. Semantic Scholar is rate-limited
  without a free API key.
- **Speed:** a first lookup takes about 2–4 minutes. Repeat lookups use the 30-day cache in
  `.cache/literature.sqlite`. Pass `--no-cache` to refresh.
