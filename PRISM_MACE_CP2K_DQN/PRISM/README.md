# PRISM: mdCATH/SPICE + MACE + DQN + genuine CP2K DFT

This is a **research starting point**, not a validated molecular simulation package. The DQN chooses an MLFF (MACE) or a real CP2K DFT calculation at each step. Molecules can have different numbers of atoms. mdCATH and SPICE are trained and evaluated **separately**. A saved SQLite run can be exported as JSON for your LLM.

**Major limitations:** MD convergence and reproducibility must be investigated; a MACE model is only transferable within its trained chemical domain. The supplied NPZ files **do not provide charge, spin, cell, bond topology, or solvent**. This package cannot recover these accurately. mdCATH's forces are classical-force-field references, not DFT, and its E=0 values are missing labels. SPICE's DFT labels can use a different level of theory from CP2K's configurable PBE default. A 706-atom protein generally makes on-demand DFT impractically costly; the default CP2K safety limit is 80 atoms. No proxy is presented as ab initio.

## Files

- `config.json` — **all adjustable settings**: dataset root, CUDA, MACE and DQN settings, reward weights, CP2K details, resource limits.
- `dataset.py` — dataset discovery, molecule-held-out splits and EXTXYZ conversion.
- `engines.py` — MACE and CP2K calculators, physical-state observations, and leapfrog/velocity-Verlet-equivalent coordinate updates.
- `dqn.py` — offline Double-DQN, validation and early stopping.
- `prism.py` — small CLI that connects components.
- `storage.py` — SQLite run recording and JSON output for the LLM.
- `systems.json` — **explicit** charge/multiplicity/periodicity overrides per molecule.
- `tests/` — local unit tests (do not require an installed DFT engine).

No trained models, data, generated reports or databases are bundled.

## 1. Set up

**Use Linux for the GPU cluster.** Install a compatible CUDA PyTorch build for your GPUs first using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then:

```bash
python -m pip install -r requirements.txt
```

CP2K is a **separate native scientific program**, not installed by pip. It must be installed or loaded via a cluster module. In `config.json`, set `cp2k.command` to the *CP2K shell* startup command, for example `cp2k.psmp -s` or `mpirun -np 4 cp2k.psmp -s` (depending on cluster configuration). Also ensure CP2K basis/potential data files can be found (often using `CP2K_DATA_DIR`). The ASE CP2K calculator uses a persistent shell process; a plain `cp2k -i file.inp` command is **not** interchangeable.

Change `data_root` in `config.json` if not on Windows. The supplied root is `D:\PRISM_data\DATAPATH`. Under WSL it is often `/mnt/d/PRISM_data/DATAPATH`. For a cluster copy, use its actual Linux filesystem path.

Required dataset structure:

```text
DATAPATH/
  mdcath/<CATH-ID>/full/train/nequip_npz.npz
  mdcath/<CATH-ID>/full/test/nequip_npz.npz
  spice/<SPICE-ID>/full/train/nequip_npz.npz
  spice/<SPICE-ID>/full/test/nequip_npz.npz
```

The two `manifest_*.json` files may remain in the root; these are **not** parsed, because the user's example did not specify their JSON schema. Directory `train` and `test` locations define their respective splits. A hashed, held-out set of **molecule IDs** from `train` is used for validation, never random frames from the same molecule. If the same molecule occurs in both train and test, the program stops.

## 2. Train cheap MLFF on each family

```bash
python prism.py inspect --family spice
python prism.py prepare --family spice
python prism.py train-mace --family spice

python prism.py inspect --family mdcath
python prism.py prepare --family mdcath
python prism.py train-mace --family mdcath

# Evaluate force precision on the held-out NPZ references, even without CP2K:
python prism.py benchmark-mace --family spice
python prism.py benchmark-mace --family mdcath
```

The `prepare` command writes EXTXYZ for the **official MACE trainer**, rather than reimplementing MACE. By default, it samples 200 molecules per split and five frames per molecule; edit `data.prepare_molecules_per_split` and `data.prepare_frames_per_molecule` to scale on the cluster. `null` for the molecule count processes **all** available molecules (potentially very large), so start small.

The `benchmark-mace` results are saved to `outputs/<family>/mace_benchmark.json`. This is force RMSE against **SPICE DFT labels** or **mdCATH classical force labels**, respectively; it is NOT CP2K online policy evaluation.

For mdCATH, energy training has weight **zero**; force references remain in eV/Å. MACE **may still learn an energy potential** in a force-only fit, but its absolute energy reference is not established. For SPICE, energy and force labels are enabled. The exporter explicitly treats geometries as **nonperiodic** because the NPZ examples do not contain a cell; this is a physical approximation for mdCATH, not proof of nonperiodicity.

MACE checkpoints are copied automatically to `outputs/spice/mace.model` and `outputs/mdcath/mace.model` when training finishes. You can instead use an established foundation model by changing the corresponding `mace.<family>.backend` from `trained` to `off` (organic) or `mp` (materials). Such model choices are **not guaranteed** to cover every protein/ion or all elements, and their reference methods differ.

## 3. Set up genuine DFT safely

The simplified NPZ data contain no molecular charge, spin multiplicity, or periodic box. For each system that will actually invoke CP2K, add an entry to `systems.json`, for example **only if chemically verified**:

```json
{
  "spice/spice-EXAMPLE-ID": {
    "charge": 0,
    "multiplicity": 1,
    "pbc": [false, false, false]
  }
}
```

This is an **illustrative schema, not an assertion that your molecules are neutral singlets**. For periodic systems you must also provide `"cell": [[a_x,a_y,a_z],[b_x,b_y,b_z],[c_x,c_y,c_z]]` in Å. Without a cell, a nonperiodic finite box is built with an explicit vacuum margin for CP2K. It does **not** reconstruct an absent solvent or topology. The system charge and electron-count/multiplicity parity are checked. A known charge/spin error cannot be fixed by changing DFT convergence parameters.

There is an optional `chemistry.explicit_assumption` in `config.json`, initially `null` (disabled). Setting it to a complete charge/multiplicity/PBC object explicitly applies that approximation to systems without individual metadata, and prints a warning for every system. **Do not use this to claim correct SPICE or mdCATH quantum reference results.** SPICE includes charged systems, and some protein environments require explicit solvent/electrostatics.

CP2K defaults are **PBE / DZVP-MOLOPT-SR-GTH**, which need verification against the intended scientific reference. They are not identical to all the reference SPICE DFT labels.

The configurable `cp2k.max_atoms` safety guard defaults to **80**. Lower it for initial smoke tests and increase it only after budgeting actual DFT runs. A 706-atom mdCATH case will raise a clear error instead of silently running for days or substituting a model for DFT. Thus **full-protein online DFT is not demonstrated by this package**.

## 4. Collect RL transitions, train and evaluate

```bash
# Runs REAL CP2K once for every state visited; resource intensive even for tiny cases
python prism.py collect --family spice

# Fits the Double-DQN to audited rollouts (no CP2K invoked in this step)
python prism.py train-dqn --family spice

# Full held-out test evaluation (again runs genuine CP2K)
python prism.py evaluate --family spice
```

Use the same commands with `--family mdcath` only for systems meeting the DFT metadata, atom limit, and practical computation requirements. If all mdCATH samples are too large, RL transition collection intentionally fails; it does **not** fake DFT results. A physically defensible fragmentation or QM/MM approach would be a separate research effort.

**Collection:** randomly chooses MLFF or DFT while integrating *real evolving coordinates*. For research reward labels, every visited state is also evaluated by CP2K, even if the MLFF was selected. The extra CP2K result is used to calculate force MSE **after** the action and never goes into the next state unless DFT was explicitly selected. This means **collecting training data cannot demonstrate compute savings**; training-audit time is separately logged.

**Training:** Double-DQN with a replay file, fixed-length aggregation of varying atom counts and element composition, held-out validation, and early stopping on validation Bellman error. This is offline DQN with limited logged action coverage, so it can overfit or make unsupported decisions on new trajectories. Validate actual trajectories before interpreting the policy as trustworthy. The DQN receives the output of MACE plus geometry/momentum summaries, not expensive force labels before making its decision.

**Testing:** compare always-MLFF, always-DFT, a fixed force threshold, random selection, and DQN. All are evaluated from the same initial frame and random velocity seed. Report force RMSE vs CP2K **at each trajectory's visited states**, coordinate RMSE versus the always-DFT trajectory, instability and selected compute seconds separately from DFT audits. Force RMSE of always-DFT is zero *relative to that same engine*; it is not proof that the chosen DFT method is exact physics.

## 5. Simulate and export to the LLM

```bash
python prism.py simulate --family spice --molecule spice-0001d3c0bec1 --split test --policy dqn
python prism.py export
```

Only use IDs that actually occur in the chosen split (inspect lists examples). For precision metrics, run with `--audit` (requires CP2K after MLFF actions):

```bash
python prism.py simulate --family spice --molecule spice-0001d3c0bec1 --policy dqn --audit
python prism.py export --output llm_export.json
```

The export file, located under `outputs/`, provides the latest run summary, a bounded step list, chosen methods, force-error provenance, reward, selected compute time, and additional audit time. In *normal deployment* (`--audit` omitted), steps using MLFF have **null unknown reference force error**; they are not reported as zero.

## 6. Adjustable weights (no editing source)

All in `config.json`:

```json
"reward": {
  "precision_weight": 1.0,
  "cost_weight": 0.1,
  "instability_weight": 2.0,
  "mse_scale": 1.0,
  "mse_clip": null,
  "mlff_cost": 0.02,
  "dft_cost": 1.0
}
```

Reward is `-(precision_weight * (MSE/mse_scale) + cost_weight * selected_normalized_cost + instability_weight * unsafe)` (if `mse_clip` is set to a number, the normalized MSE is capped there; `null` leaves outliers fully penalized). These are **initial hypotheses**, not fitted weights. MSE means squared force-component discrepancy in `(eV/Å)^2`. Cost coefficients are **assumed normalized prices**, not direct measured CPU-seconds; measured runtime is logged separately. If you change reward weights, **recollect** labeled transitions before retraining; existing replay data contain already-calculated rewards. DQN neural weights are initialized reproducibly from `seed`, and saved checkpoints can be used to resume inference. Adjust `rl.hidden_width`, `rl.learning_rate`, `rl.gamma`, validation intervals and MACE training controls in the same configuration.

## 7. Testing

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
```

Unit tests use synthetic NPZ arrays and verify dataset splitting, shape checks, reward behavior, checkpoint training, and database JSON. **Actual MACE training and CP2K execution cannot be tested without installing those programs and having your real new dataset.** Start on one chemically verified small SPICE molecule with two to four simulation steps, inspect DFT convergence and trajectories, then increase budgets.

## References

- [MACE official training docs](https://mace-docs.readthedocs.io/en/latest/guide/training.html)
- [MACE pretrained potentials](https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html)
- [ASE CP2K calculator](https://ase.gitlab.io/ase/ase/calculators/cp2k.html)
- [CP2K first calculation](https://manual.cp2k.org/trunk/getting-started/first-calculation.html)
