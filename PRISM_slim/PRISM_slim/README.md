# PRISM slim prototype

**Scope:** Coordinate-updating velocity-Verlet molecular simulation, basic trainable force calculators, online DQN switching, separate SQLite results storage, JSON export for an LLM. Two Python files; no pretrained weights or output data bundled.

**Important:** Molecule-independent *software interface* does not mean chemically general *accuracy*. The radial pair potential omits angular / many-body interactions and its learned parameters only cover chemistries in training. The "high" branch is a second ML model, **not real DFT**, and its superiority is not guaranteed. MD outputs are exploratory software demonstrations, **not validated physical trajectories**. Both calculators run each step for RL reward, so cost reduction is only an assumed proxy. Support for chemical elements is restricted to atomic numbers 1–36 in this minimal version.

## Inputs

One or more `.npz` files with `z[N]` atomic numbers, `R[M,N,3]` positions in Å, `F[M,N,3]` forces and `E[M]` energies. Different files can have different atom counts and element compositions. Energy and force units must be specified consistently: eV/eV·Å⁻¹ by default or kcal/mol and kcal/mol·Å⁻¹ with `--unit kcal/mol`. No automatic MD17 parsing is included; extract any MD17 `nequip_npz.npz` and pass its path directly.

## Setup and example

```bash
pip install -r requirements.txt
python prism.py train --data path/to/molecule1.npz path/to/molecule2.npz --unit kcal/mol
python prism.py train-rl --data path/to/molecule1.npz --unit kcal/mol --episodes 100
python prism.py run --data path/to/molecule1.npz --unit kcal/mol
python prism.py export --db runs.sqlite --json llm_export.json
```

The `train` command samples frames and performs a frame-wise holdout for a code sanity check. A scientific test must instead split by molecule/trajectory, assess error across new configurations, compare policies to always-cheap/always-high/threshold, measure wall-clock cost, and replace `high_proxy` with a true ab initio calculator. `train-rl` trains on only one provided frame's trajectory in this slim example; broaden initialization to many molecules before claiming a general policy. Use `--frame` to choose the starting frame.

## Debug map

- `prism.py: load_data` — NPZ validation/unit conversion.
- `prism.py: Potential` — cheap and proxy force models; coordinates and atomic numbers are runtime inputs.
- `prism.py: Simulation` — Verlet time step, observation, reward, termination.
- `prism.py: learn` — DQN training.
- `prism.py: main` — commands and orchestration.
- `storage.py` — persistent runs and JSON export (completely separate from your literature vector DB).

**Model limitations:** Pair potentials fail for many physical chemistry tasks; no charge state, bond connectivity, cell/PBC, spin, environment, or quantum accuracy. Force-only fitting leaves energy offsets unconstrained. The initial DQN input comprises six summary features and may generalize poorly. This prototype does not claim to handle literally *all possible molecules* scientifically.
