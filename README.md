# PRISM — Protein Reinforcement-learning Interaction Simulation Model

## Literature Review Agent (`prism/literature`)

Given a small molecule, the agent searches the research literature, grades each paper's
quality, reads the best abstracts, and extracts the molecule's physical properties. In the
architecture diagram, this is the Literature Review Agent that sends properties to the
Orchestrator.

Output (`ethanol.json`):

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

A second file (`ethanol.details.json`) records where every value came from: the source
papers, the quoted sentence, a confidence level, any disagreeing values, and the papers
that were searched.

Everything is free. The paper databases have free APIs, and the language model (Qwen3 14B)
runs locally through [Ollama](https://ollama.com).

> **Current limitation:** values come only from paper abstracts, and abstracts rarely restate
> textbook properties of common molecules. In testing, ethanol returned **no** properties and
> no SMILES. Missing values are left out rather than guessed. See
> [Known limitations](#known-limitations).

### Setup

1. Install Ollama from https://ollama.com/download, then download the model (~9 GB):
   ```powershell
   ollama pull qwen3:14b
   ```
   On a GPU with less than 12 GB of memory, use `qwen3:8b` instead and set
   `PRISM_MODEL=qwen3:8b` in `.env`.
2. Install the Python dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-dev.txt
   copy .env.example .env
   ```

### Usage

Run these from the project folder. Calling `.venv\Scripts\python` directly means you don't
need to activate the virtual environment (PowerShell often blocks the activate script).

```powershell
# Extract properties -> ethanol.json (your format) + ethanol.details.json (sources)
.venv\Scripts\python -m prism.literature "ethanol" --report --out ethanol.json

# Add an extra search topic
.venv\Scripts\python -m prism.literature "ethanol" --report --focus "dielectric constant" --out ethanol.json

# List the papers found, sorted into recommended / use with caution / not recommended
.venv\Scripts\python -m prism.literature "ethanol"

# Stand-in Orchestrator that calls the agent as a tool
.venv\Scripts\python examples\orchestrator_stub.py "What are the boiling point and density of ethanol?"
```

A report takes about 2–4 minutes the first time. Repeat runs are faster because searches and
extractions are cached. Generated `.json` files in the project root are git-ignored.

Options: `--model qwen3:8b`, `--thinking` (turns on the model's thinking mode, slower),
`--no-cache` (fetch everything fresh).

From Python, or as a tool for another LangChain agent:

```python
from prism.literature import build_molecule_report, ORCHESTRATOR_TOOLS

report = build_molecule_report("ethanol")
report.summary()   # the compact format above
report.properties  # values with sources, evidence and confidence

# create_agent(model, tools=[*ORCHESTRATOR_TOOLS, ...])  # get_molecule_properties
```

### Properties

Property names are fixed so the keys are always the same. Values are converted to the
standard unit shown, so K becomes °C and kg/m³ becomes g/cm³.

| Property | Unit | Property | Unit |
|---|---|---|---|
| `molecular_mass` | g/mol | `enthalpy_of_vaporization` | kJ/mol |
| `boiling_point` | C | `heat_capacity` | J/(mol*K) |
| `melting_point` | C | `dipole_moment` | D |
| `flash_point` | C | `dielectric_constant` | (none) |
| `critical_temperature` | C | `refractive_index` | (none) |
| `critical_pressure` | MPa | `logp` | (none) |
| `density` | g/cm3 | `viscosity` | mPa*s |
| `vapor_pressure` | kPa | `surface_tension` | mN/m |
| `water_solubility` | g/L | `diffusion_coefficient` | cm2/s |

Only properties found in the literature appear in the output. The rest are listed under
`gaps` in the details file.

### How it works

| Step | Module | What it does |
|---|---|---|
| Search | `europepmc.py`, `scholar.py`, `search.py` | Searches Europe PMC and Google Scholar from several angles (thermophysical properties, density/viscosity, boiling point/vapor pressure, molecular dynamics) and merges duplicates |
| Enrich | `semantic_scholar.py` | Adds full journal names and publication types. Optional, because the free tier is often rate-limited |
| Grade | `quality.py` | Scores each paper 0–100 with reasons: citations per year, journal reputation, preprint/conference/predatory status, retractions. Retracted and predatory papers are never read |
| Extract | `extraction.py` | The local model reads one abstract at a time and reports values with a quoted sentence |
| Check | `extraction.py` | Drops a value unless the quote is in the paper and contains that number, the molecule is named in the quote or the title, and the value is physically possible (e.g. no negative density) |
| Combine | `units.py`, `extraction.py` | Converts units, groups values that agree within 2%, picks the value backed by the most papers, and flags disagreements |
| Cache | `cache.py` | Stores searches and model answers in `.cache/literature.sqlite` for 30 days |
| Connect | `tools.py` | `get_molecule_properties` for the Orchestrator, and `search_molecule_literature` for the chat agent |

Confidence in the details file:

| Confidence | Meaning |
|---|---|
| **high** | 2 or more papers agree, at least one of them recommended |
| **medium** | One recommended paper |
| **low** | Only lower-quality papers (preprints, unknown journals), or papers disagree |

### Known limitations

- **Sparse results for common molecules.** Abstracts usually describe what a paper *does* with
  a molecule, not its basic properties. A database such as PubChem (free) would fill the
  `molecule` block and the common properties reliably. That is the planned next step.
- **SMILES is usually `null`.** It's only filled in if a SMILES string appears in an abstract.
- **Google Scholar blocks quickly.** After a search or two it asks for a CAPTCHA. The agent
  then skips it and relies on Europe PMC.
- **Semantic Scholar is rate-limited** without a free API key (`SEMANTIC_SCHOLAR_API_KEY`).
- **Europe PMC is biomedical**, so physical chemistry coverage is limited.

### Testing

```powershell
.venv\Scripts\python -m pytest                    # offline unit tests (fast, no Ollama or internet needed)
.venv\Scripts\python scripts\eval_literature.py   # live check: does search find known landmark papers?
```

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `PRISM_MODEL` | `qwen3:14b` | Ollama model |
| `PRISM_THINKING` | `0` | `1` turns on thinking mode |
| `PRISM_SOURCES` | all | Comma-separated subset of `google_scholar,europe_pmc,semantic_scholar` |
| `SEMANTIC_SCHOLAR_API_KEY` | none | Free key that makes Semantic Scholar reliable |
| `PRISM_CACHE_PATH` | `.cache/literature.sqlite` | `off` disables the cache |
| `PRISM_CACHE_TTL_DAYS` | `30` | How long cached results stay valid |
