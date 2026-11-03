# Literature Review Agent: output contract

This is what the Orchestrator receives when it asks the Literature Review Agent about a
protein. It is the "Properties of Proteins" arrow in the architecture diagram. The code
version is [`prism/literature/schema.py`](../prism/literature/schema.py).

**Please review the property categories below.** If the Molecular Simulation Anomaly Agent
or the LLM component needs something that isn't listed, add a category here and in
`schema.py`, and bump `SCHEMA_VERSION`.

## How to call it

As a LangChain tool, from any agent:

```python
from prism.literature import ORCHESTRATOR_TOOLS   # [get_protein_properties]
create_agent(model, tools=[*ORCHESTRATOR_TOOLS, ...])
```

As plain Python:

```python
from prism.literature import build_protein_report
report = build_protein_report("KRAS G12C", focus="binding partners")
report.properties  # list[ProteinProperty]
```

From the command line:

```powershell
.venv\Scripts\python -m prism.literature "KRAS G12C" --report --out kras.json
```

## What comes back: `ProteinReport`

| Field | Meaning |
|---|---|
| `schema_version` | Version of this contract (currently `1.0`) |
| `protein`, `focus` | What was asked |
| `generated_at`, `model` | When, and which local model extracted the properties |
| `properties` | List of `ProteinProperty`, see below |
| `papers` | The papers found, best first, each with a quality score, a tier, and a `recommended` / `caution` / `not_recommended` recommendation |
| `gaps` | Property categories where nothing was found, e.g. "No stability information found" |
| `warnings` | Sources that failed or timed out, so missing data can be explained |

### `ProteinProperty`

| Field | Example |
|---|---|
| `category` | `structure` |
| `name` | `PDB structure` |
| `value` | `6OIM` |
| `confidence` | `high` / `medium` / `low` |
| `conflict` | `true` if papers report different values for a measured quantity |
| `sources` | Papers this came from, each with title, link, year, venue, quality tier, and the quoted `evidence` sentence |

### Property categories

| Category | What it covers |
|---|---|
| `structure` | Solved structures, PDB IDs, domains, fold |
| `binding_partner` | Proteins, ligands, drugs, or nucleic acids it binds |
| `binding_site` | Residues or pockets involved in binding |
| `conformational_state` | Distinct states (active/inactive, open/closed) and transitions |
| `stability` | Melting temperature, folding free energy, half-life |
| `mutation_effect` | What specific mutations do |
| `function` | Biological role or catalytic activity |
| `simulation_setup` | MD settings used in published work: force field, water model, temperature, timescale |
| `other` | Anything else important |

## How confidence is decided

- **high**: found in 2 or more papers, including at least one recommended paper
- **medium**: found in 1 recommended paper
- **low**: only found in papers marked "caution" (preprints, unknown venues), **or** papers
  disagree on the value of a measured quantity (`conflict: true`)

Papers marked `not_recommended` (retracted or predatory) are never read.

## Guarantees and limits

- Every property quotes the sentence it came from, and the agent checks that this sentence
  appears in the paper's text. Claims whose evidence can't be found are dropped.
- Properties come from **abstracts**, not full papers. Details only found in methods
  sections (for example exact simulation settings) are often missing.
- Results are cached for 30 days in `.cache/literature.sqlite`. Pass `--no-cache` to refresh.

## Known limitations (as of 2026-10-25)

Found while testing on KRAS G12C. Check properties before relying on them.

- **Mutant attribution:** the evidence check confirms that a sentence is in the paper, not that
  it is about the exact variant asked for. For example, MRTX1133 (a KRAS G12D inhibitor) was
  listed as a KRAS G12C binding partner because a paper mentioned both.
- **Vague values:** some properties are too general to be useful (`"small molecules"`,
  `"crystallographic studies"`).
- **Few high-confidence properties:** each paper tends to report different facts, so most
  properties come from a single paper and are rated `medium`.
- **Google Scholar blocks quickly:** after one or two searches it usually starts asking for a
  CAPTCHA, and the agent then relies on Europe PMC. Semantic Scholar is rate-limited without a
  free API key.
- **The Orchestrator's own LLM can still misstate things** when summarising the properties for a
  user. Read the `evidence` field when it matters.
