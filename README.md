# PRISM — Protein Reinforcement-learning Interaction Simulation Model

## Literature Review Agent (`prism/literature`)

Given a small molecule, the agent finds its SMILES and physical properties. It takes
measured values from [PubChem](https://pubchem.ncbi.nlm.nih.gov), then searches the
research literature for any properties PubChem doesn't have. In the architecture diagram,
this is the Literature Review Agent that sends properties to the Orchestrator.

Output (`ethanol.json`, trimmed; ethanol gets 14 properties):

```json
{
    "molecule": {
        "name": "ethanol",
        "smiles": "CCO"
    },
    "properties": {
        "molecular_mass": {"value": 46.07, "unit": "g/mol"},
        "boiling_point": {"value": 78.24, "unit": "C"},
        "density": {"value": 0.7893, "unit": "g/cm3"},
        "viscosity": {"value": 1.074, "unit": "mPa*s"}
    }
}
```

A second file (`ethanol.details.json`) records where every value came from: PubChem (with
its original source, e.g. CRC Handbook or HSDB, and the original text) or a paper (with the
quoted sentence). It also gives a confidence level and values measured at other conditions.

Everything is free. PubChem and the paper databases have free APIs, and the language model
(Qwen3 14B) runs locally through [Ollama](https://ollama.com).

| Molecule (MD17) | Properties found from PubChem |
|---|---|
| ethanol, benzene | 14 |
| toluene | 12 |
| naphthalene | 11 |
| water | 10 |
| aspirin | 7 |
| uracil, malonaldehyde | 3–4 |

Missing values are left out rather than guessed.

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

# PubChem only: ~10 seconds, no Ollama needed
.venv\Scripts\python -m prism.literature "ethanol" --report --pubchem-only --out ethanol.json

# Also save to the molecule property database (molecule_db/) for the LLM front end
.venv\Scripts\python -m prism.literature "ethanol" --report --store

# Add an extra literature search topic
.venv\Scripts\python -m prism.literature "ethanol" --report --focus "dielectric constant" --out ethanol.json

# List the papers found, sorted into recommended / use with caution / not recommended
.venv\Scripts\python -m prism.literature "ethanol"

# Stand-in Orchestrator that calls the agent as a tool
.venv\Scripts\python examples\orchestrator_stub.py "What are the boiling point and density of ethanol?"
```

A full report takes about 1–2 minutes the first time, mostly for the literature search.
Repeat runs are faster because PubChem lookups, searches and extractions are cached.
Generated `.json` files in the project root are git-ignored.

Options: `--pubchem-only`, `--no-pubchem` (literature only), `--model qwen3:8b`,
`--thinking` (turns on the model's thinking mode, slower), `--no-cache` (fetch everything fresh).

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

Only properties that were found appear in the output. The rest are listed under `gaps` in
the details file.

### How it works

**1. PubChem** (`pubchem.py`). This step looks up the SMILES, the molecular mass, and the
measured values PubChem collects from curated sources (CRC Handbook, HSDB, NTP…). PubChem
stores these as text, often several per property ("0.7893 g/cu cm at 20 °C", "0.79 at
68 °F"). Each one is parsed and converted, and the value measured closest to room
temperature is chosen. Bounds ("greater than 100 mg/mL"), zero readings ("0 mmHg (approx)")
and decomposition temperatures are skipped. If PubChem has no measured logP, its computed
XLogP3 estimate is used at medium confidence.

**2. Literature, only for properties PubChem lacks:**

| Step | Module | What it does |
|---|---|---|
| Search | `europepmc.py`, `scholar.py`, `search.py` | Searches Europe PMC and Google Scholar for each missing property (or broader angles if many are missing) and merges duplicates |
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
| **high** | PubChem: 2 or more entries agree. Literature: 2 or more papers agree, at least one recommended |
| **medium** | PubChem: a single entry, or the computed XLogP3. Literature: one recommended paper |
| **low** | Only lower-quality papers (preprints, unknown journals), or papers disagree |

### Known limitations

- **Some properties are rarely found.** PubChem has no heat capacity, dipole moment,
  dielectric constant or diffusion coefficient for most molecules. The literature step looks
  for them, but abstracts rarely state them (it found none for ethanol).
- **Temperature-dependent values** (vapor pressure, density…) are taken as close to room
  temperature as PubChem offers. Check `conditions` in the details file. For example,
  ethanol's vapor pressure is from a measurement at 19 °C.
- **Less common molecules** have fewer PubChem entries (uracil, malonaldehyde: 3–4
  properties). Molecules PubChem doesn't know fall back to the literature only.
- **Google Scholar blocks quickly.** After a search or two it asks for a CAPTCHA. The agent
  then skips it and relies on Europe PMC, which is biomedical and has limited physical
  chemistry coverage.
- **Semantic Scholar is rate-limited** without a free API key (`SEMANTIC_SCHOLAR_API_KEY`).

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

## LLM Front End (`prism/llm`)

A chat interface for exploring PRISM's data in plain language, using the local Qwen3 model.
In the architecture diagram, this is the LLM reading both databases:

- **Simulation Database:** the runs written by the RL simulation agent
  (`PRISM_MACE_CP2K_DQN/PRISM/storage.py`, file `PRISM_MACE_CP2K_DQN/PRISM/outputs/simulations.sqlite`).
- **Molecule property database:** Allan's `molecule_database.py` (Chroma), filled by the
  Literature Review Agent. If you ask about a molecule that isn't stored yet, the chat looks
  it up through the Literature Review Agent (PubChem, about 10 seconds) and stores it.

```powershell
# Load the real closed-loop runs from Wulver (19 molecules x 11 decision rules, CP2K-checked)
.venv\Scripts\python scripts\make_demo_db.py wulver_results\spice --cases wulver_results\figures\molecule_cases.csv
#   add --runs <folder with outputs/spice/runs/eval*.sqlite from Wulver> for step-by-step records

# Interactive chat over those runs
.venv\Scripts\python -m prism.llm

# One question
.venv\Scripts\python -m prism.llm --ask "Compare the rules on molecule M2"
```

Options: `--molecules PATH` (molecule database folder, default `molecule_db`),
`--no-molecules`. The chat still works without a runs database, for molecule questions only.
The first molecule lookup downloads Chroma's embedding model (about 80 MB).

Example questions: "What simulation runs do you have?", "Compare how the RL agent, the
uncertainty threshold and the supervised predictor did on molecule M2", "Did the uncertainty
rule or the RL agent do better on M7?", "What's the boiling point of toluene?"
Molecules can be named by the paper's labels (M1 = largest MACE error ... M19) or SPICE ids.

How it works:

| Part | Module | What it does |
|---|---|---|
| Data | `data.py` | Read-only access to the runs database: run summaries plus DFT share, filters by molecule (label or SPICE id) and decision rule (also plain names such as "RL agent"), and per-molecule comparisons of the rules at matched DFT budgets with the winner computed in code. Never returns coordinates; more than 25 runs are summarised instead of listed |
| Molecules | `prism/molecule_store.py` | Reads and writes the molecule property database; shared with the literature agent's `--store` |
| Tools | `agent.py` | Simulation: `list_simulation_runs`, `get_simulation_run`, `get_simulation_steps` (up to 50 steps per call), `compare_simulation_runs`, `compare_rules_on_molecule`. Molecules: `list_stored_molecules`, `get_molecule_properties`, `research_molecule_properties` |
| Grounding | `grounding.py` | Every number in an answer must match the data it looked up (allowing for rounding and percentages). If not, the model is asked to rewrite once; numbers still unverified are flagged under the answer |
| Caveats | `agent.py` | Whenever simulation data is used, the caveats (errors are vs CP2K PBE while MACE learned wB97M; times are cluster wall-clock; short small-molecule runs) are added by code, not left to the model |

## Orchestrator and demo (`examples/`)

The orchestrator routes one question to the right component (LLM front end, Literature Review
Agent, or RL Simulation Agent) and answers in plain language. New simulations need the MACE /
CP2K stack and trained models, which are on Wulver; on a laptop it explains that instead of failing.

```powershell
.venv\Scripts\python examples\orchestrator_stub.py "What are the boiling point and density of ethanol?"
.venv\Scripts\python examples\orchestrator_stub.py --chat          # several questions in a row
.venv\Scripts\python examples\demo.py --warm                       # before recording a demo
.venv\Scripts\python examples\demo.py                              # scripted demo, Enter = next question
.venv\Scripts\streamlit run examples\app.py                       # web UI at http://localhost:8501
```

The web UI (`examples/app.py`) has two views:
- **Ask PRISM:** a chat with the orchestrator. Each answer is tagged with the component that produced it and how long it took. The demo questions are buttons in the sidebar.
- **Results:** the closed-loop comparison table and figures, and a molecule explorer for M1–M19. These are read from `wulver_results/figures`, or from the folder set in `PRISM_RESULTS`.

It runs locally, because it needs Ollama. `.streamlit/config.toml` sets the theme and turns off Streamlit's usage statistics.

Recording guide, narration and shot list: [docs/demo_video.md](docs/demo_video.md).

The database's `search_similar` (cosine similarity between molecules) is **not** given to the
chat yet. It compares values as text embeddings, so every molecule scores about 0.99 against
every other (benzene vs ethanol 0.988, benzene vs toluene 0.987). Comparing normalized
numeric property vectors would make it meaningful.

The first answer takes about 30–40 seconds while the model loads onto the GPU; later answers
take a few seconds. The chat keeps only questions and answers between turns, not raw data,
so long conversations fit in the model's context window. Database files (`*.sqlite`) are
git-ignored.
