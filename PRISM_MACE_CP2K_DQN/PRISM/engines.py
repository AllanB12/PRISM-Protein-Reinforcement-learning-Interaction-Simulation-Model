"""MACE/CP2K adapters and coordinate-changing molecular dynamics.

Ab initio results are computed by CP2K. No learned 'high proxy' exists here.
Both engines are optional imports so dataset inspection works without them.
"""
from __future__ import annotations

import json
import math
import re
import shlex
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np


# Fixed-length and molecule-size-independent observation (no DFT information at choice time).
# 0-18: Allan's original features. 19-20: MACE ensemble force spread (mean, max over atoms).
OBS_SIZE = 21
IDX_FORCE_MAX = 3        # max |F| / force_scale
IDX_LAST_GAP, IDX_HAS_GAP, IDX_LAST_ACTION = 9, 10, 11
IDX_UNC_MEAN, IDX_UNC_MAX = 19, 20
UNC_SCALE = 1.0          # eV/A; ensemble spreads are typically 0.01-1 eV/A


def resolve_device(device: str) -> str:
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device must be auto, cuda, or cpu")
    if device == "cpu":
        return "cpu"
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_mace(config: dict, family: str, model_path: str | Path | None = None):
    """Return an ASE calculator, using either a trained model or an explicit foundation model."""
    from mace.calculators import MACECalculator, mace_off, mace_mp
    spec = config["mace"][family]
    device = resolve_device(config["device"])
    dtype = spec.get("dtype", "float32")
    backend = spec["backend"]
    if backend == "trained":
        model = Path(model_path or spec["model_path"]).expanduser()
        if not model.is_file():
            raise FileNotFoundError(f"MACE checkpoint not found: {model}. Run train-mace first.")
        return MACECalculator(model_paths=str(model), device=device, default_dtype=dtype)
    if backend == "off":
        return mace_off(model=spec.get("foundation", "medium"), device=device, default_dtype=dtype)
    if backend == "mp":
        return mace_mp(model=spec.get("foundation", "medium"), device=device, default_dtype=dtype)
    raise ValueError("mace backend must be trained, off, or mp")


def ensemble_paths(config: dict, family: str) -> list[Path]:
    """Model files of the MACE ensemble (prism.py train-mace --member k writes them here)."""
    size = int(config["mace"][family].get("ensemble_size", 0))
    folder = Path(config["output_dir"]) / family / "ensemble"
    return [folder / f"m{k}.model" for k in range(size)]


def make_cheap(config: dict, family: str):
    """The cheap force model used in simulations.

    With mace.<family>.ensemble_size > 0 this is MACE's committee calculator over the ensemble:
    forces are the member mean and results["forces_var"] gives the spread used as uncertainty
    (the on-the-fly / FLARE-style signal). Otherwise the single trained model, with no spread.
    """
    paths = ensemble_paths(config, family)
    if not paths:
        return make_mace(config, family)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Ensemble members missing: {missing}. Run wulver/ensemble.sbatch "
                                f"or set mace.{family}.ensemble_size to 0.")
    from mace.calculators import MACECalculator
    spec = config["mace"][family]
    return MACECalculator(model_paths=[str(p) for p in paths], device=resolve_device(config["device"]),
                          default_dtype=spec.get("dtype", "float32"))


def force_uncertainty(calc, n_atoms: int) -> np.ndarray:
    """Per-atom ensemble spread |std(F)| in eV/A from the last calculation; zeros for one model."""
    var = getattr(calc, "results", {}).get("forces_var")
    if var is None:
        return np.zeros(n_atoms)
    return np.sqrt(np.sum(np.asarray(var, dtype=np.float64), axis=1))


def get_system(config: dict, molecule_key: str, z: np.ndarray) -> dict:
    """The NPZ data do not provide electronic charge/spin or PBC.

    Requiring explicit per-system metadata prevents silent chemistry guesses.
    A user can explicitly opt into an approximation for experimental runs.
    """
    path = Path(config["systems_file"]).expanduser()
    data = json.loads(path.read_text()) if path.is_file() else {}
    system = data.get(molecule_key)
    if system is None:
        assumptions = config["chemistry"].get("explicit_assumption")
        if not assumptions:
            raise ValueError(
                f"No charge/multiplicity/PBC for {molecule_key}. Add to {path} "
                "or explicitly set chemistry.explicit_assumption in config.json."
            )
        system = assumptions
        print(f"WARNING: using explicitly opted-in electronic/PBC assumption for {molecule_key}")
    for name in ("charge", "multiplicity", "pbc"):
        if name not in system:
            raise ValueError(f"{molecule_key}: missing {name} in system metadata")
    charge, mult = int(system["charge"]), int(system["multiplicity"])
    if charge != system["charge"] or mult != system["multiplicity"] or mult < 1:
        raise ValueError(f"{molecule_key}: invalid charge/multiplicity")
    electrons = int(z.sum()) - charge
    if electrons < mult - 1 or (electrons - (mult - 1)) % 2:
        raise ValueError(f"{molecule_key}: {electrons} electrons incompatible with multiplicity {mult}")
    pbc = system["pbc"]
    if isinstance(pbc, bool):
        pbc = [pbc] * 3
    if not isinstance(pbc, list) or len(pbc) != 3 or any(not isinstance(x, bool) for x in pbc):
        raise ValueError(f"{molecule_key}: pbc must be bool or list of three bools")
    if any(pbc) and "cell" not in system:
        raise ValueError(f"{molecule_key}: periodic DFT requires explicit cell vectors")
    return {**system, "charge": charge, "multiplicity": mult, "pbc": pbc}


def make_atoms(example: dict, system: dict, config: dict):
    from ase import Atoms

    pos = np.asarray(example["R"], dtype=float).copy()
    atoms = Atoms(numbers=example["z"], positions=pos, pbc=system["pbc"])
    if "cell" in system:
        atoms.set_cell(system["cell"])
    else:
        if any(system["pbc"]):
            raise ValueError("Periodic atoms require a valid cell")
        # CP2K needs a real, finite cell even for isolated molecules.
        # This is an explicit VACUUM approximation, not missing solvent/PBC physics.
        margin = float(config["chemistry"]["vacuum_margin_A"])
        extent = np.ptp(pos, axis=0)
        side = np.maximum(extent + 2 * margin, 2 * margin + 5)
        atoms.set_cell(side)
        atoms.set_positions(pos - pos.min(axis=0) + margin)
    return atoms


def make_cp2k(config: dict, system: dict, label: Path):
    """Actual CP2K DFT via ASE's persistent-shell calculator."""
    from ase import units
    from ase.calculators.cp2k import CP2K

    opts = config["cp2k"]
    if not opts.get("command"):
        raise ValueError("Set cp2k.command to the cluster CP2K shell command, e.g. 'cp2k.psmp -s'")
    # CP2K caps GLOBAL/PROJECT (which ASE fills with the label) at 80 characters, and the shell
    # protocol splits on spaces. So start CP2K inside the run folder and give it only a short,
    # space-free file prefix; the shell writes the .inp/.out files relative to that folder.
    workdir = Path(label).resolve().parent
    workdir.mkdir(parents=True, exist_ok=True)
    prefix = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(label).name)[:40] or "cp2k"
    return CP2K(
        label=prefix, command=f"cd {shlex.quote(str(workdir))} && exec {opts['command']}", xc=opts["xc"],
        basis_set=opts["basis_set"], basis_set_file=opts["basis_set_file"],
        potential_file=opts["potential_file"], cutoff=float(opts["cutoff_Ry"]) * units.Ry,
        max_scf=int(opts["max_scf"]), charge=system["charge"],
        multiplicity=system["multiplicity"], uks=system["multiplicity"] != 1,
        stress_tensor=False,
    )


def calculate(calc, atoms):
    """Return (energy eV, forces eV/A, seconds). Separate Atoms prevents cache leaks."""
    t0 = time.perf_counter()
    sample = atoms.copy()
    sample.calc = calc
    forces = np.asarray(sample.get_forces(), dtype=np.float64)
    energy = float(sample.get_potential_energy())
    elapsed = time.perf_counter() - t0
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise RuntimeError("Calculator returned invalid forces")
    if not np.isfinite(energy):
        raise RuntimeError("Calculator returned invalid energy")
    return energy, forces, elapsed


def observe(atoms, cheap_forces: np.ndarray, step: int, steps: int, last_gap: float | None,
            last_action: int, config: dict, uncertainty: np.ndarray | None = None) -> np.ndarray:
    """Only available information goes into the DQN state. No current DFT reference."""
    f = np.linalg.norm(cheap_forces, axis=1)
    velocities = np.linalg.norm(atoms.get_velocities(), axis=1)
    pos = atoms.get_positions()
    masses = atoms.get_masses()
    com = np.average(pos, weights=masses, axis=0)
    radius = float(np.sqrt(np.average(np.sum((pos - com) ** 2, axis=1), weights=masses)))
    from ase import units
    temp = 2 * atoms.get_kinetic_energy() / max(3 * len(atoms) * units.kB, 1e-9)
    scale = float(config["rl"]["force_scale_eV_A"])
    # Element proportions let one DQN handle different compositions and atom counts.
    z = atoms.get_atomic_numbers()
    common = np.asarray([np.mean(z == n) for n in (1, 6, 7, 8, 15, 16)], dtype=float)
    composition = [*common, max(0.0, 1.0 - common.sum())]
    vec = np.array([
        math.log1p(len(atoms)) / 10.0,
        f.mean() / scale, f.std() / scale, f.max() / scale,
        velocities.mean() / 0.1, velocities.max() / 0.2,
        radius / 20.0, temp / 500.0,
        step / max(steps, 1),
        0.0 if last_gap is None else math.sqrt(max(last_gap, 0)) / scale,
        float(last_gap is not None), float(last_action),
        *composition,
        0.0 if uncertainty is None else float(np.mean(uncertainty)) / UNC_SCALE,
        0.0 if uncertainty is None else float(np.max(uncertainty)) / UNC_SCALE,
    ], dtype=np.float32)
    return np.clip(vec, -20, 20)


def reward(mse: float, action: int, unsafe: bool, config: dict) -> float:
    c = config["reward"]
    norm_mse = mse / float(c["mse_scale"])
    if c.get("mse_clip") is not None:
        norm_mse = min(norm_mse, float(c["mse_clip"]))
    cost = c["dft_cost"] if action else c["mlff_cost"]
    return -float(c["precision_weight"]) * norm_mse - float(c["cost_weight"]) * cost - float(c["instability_weight"]) * int(unsafe)


def simulate(config: dict, frame: dict, cheap_calc, policy, *, audit: bool, seed: int,
             steps: int, store_positions: bool = True, audit_every: int = 1):
    """Single-force-per-step leapfrog (velocity-Verlet-equivalent) integration.

    In audit mode CP2K provides the ground truth at EVERY visited coordinate;
    this incurs real CP2K compute even when the policy selected MLFF. The DFT
    result is never exposed to policy before its action; audited gap only affects
    reward and export, not the next observation unless DFT was selected.
    audit_every=k audits only every k-th step, so longer trajectories cost fewer DFT calls.
    Each transition has a matching entry in "records" with the raw reward ingredients
    (force MSE of the cheap model, action, instability) so rewards can be recomputed offline.
    """
    if audit_every < 1:
        raise ValueError("audit_every must be >= 1")
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    mol = frame["molecule"]
    system = get_system(config, mol, frame["z"])
    max_atoms = int(config["cp2k"]["max_atoms"])
    if len(frame["z"]) > max_atoms:
        raise ValueError(f"{mol}: {len(frame['z'])} atoms exceeds configured CP2K limit "
                         f"{max_atoms}; revise budget or choose a smaller system")
    atoms = make_atoms(frame, system, config)
    init_temp = frame.get("temperature_K") if config["simulation"]["use_source_temperature"] else None
    temperature = init_temp if init_temp is not None else int(config["simulation"]["temperature_K"])
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=np.random.default_rng(seed))
    # A fixed random seed and initial frame makes policy trajectories comparable.
    dt = float(config["simulation"]["timestep_fs"]) * units.fs
    max_displacement = float(config["simulation"]["max_step_displacement_A"])
    max_force = float(config["simulation"]["max_force_eV_A"])
    min_pair_distance = float(config["simulation"]["min_pair_distance_A"])
    momentum_half = None
    last_gap, last_action = None, 0
    history, transitions, records = [], [], []
    positions = [atoms.get_positions().copy()] if store_positions else []
    policy_name = getattr(policy, "name", "custom")
    label = Path(config["output_dir"]) / "cp2k" / mol.replace("/", "_") / f"{policy_name}_{seed}"
    with ExitStack() as stack:
        dft_calc = None
        cheap_energy, cheap_force, cheap_time = calculate(cheap_calc, atoms)
        cheap_unc = force_uncertainty(cheap_calc, len(atoms))
        for t in range(steps):
            state = observe(atoms, cheap_force, t, steps, last_gap, last_action, config, cheap_unc)
            action = int(policy(state, cheap_force))
            if action not in (0, 1):
                raise ValueError(f"Policy returned invalid action {action}")
            high_energy, high_force, dft_time = None, None, 0.0
            if (audit and t % audit_every == 0) or action == 1:
                if dft_calc is None:
                    dft_calc = stack.enter_context(make_cp2k(config, system, label))
                high_energy, high_force, dft_time = calculate(dft_calc, atoms)
            mse = float(np.mean((cheap_force - high_force) ** 2)) if high_force is not None else None
            chosen_force = high_force if action else cheap_force
            assert chosen_force is not None
            if momentum_half is None:
                momentum_half = atoms.get_momenta() + 0.5 * dt * chosen_force
            else:
                momentum_half += dt * chosen_force
            dr = dt * momentum_half / atoms.get_masses()[:, None]
            unsafe = bool(np.max(np.linalg.norm(dr, axis=1)) > max_displacement or
                          np.max(np.linalg.norm(chosen_force, axis=1)) > max_force or
                          not np.isfinite(dr).all())
            if not unsafe and len(atoms) > 1:
                # Avoid nuclear overlaps; KDTree avoids NxN allocations for proteins.
                from scipy.spatial import cKDTree
                future_pos = atoms.get_positions() + dr
                separations, _ = cKDTree(future_pos).query(future_pos, k=2)
                unsafe = bool(np.min(separations[:, 1]) < min_pair_distance)
            if not unsafe:
                atoms.set_positions(atoms.get_positions() + dr)
                # Half-step momenta are a leapfrog representation; observables are approximate.
                atoms.set_momenta(momentum_half)
            # A DFT audit for the reward is NOT part of the deployed action cost.
            step_reward = reward(0.0 if action else (mse or 0.0), action, unsafe, config) if mse is not None else None
            history.append({
                "step": t, "action": "dft" if action else "mlff", "force_mse_eV2_A2":
                    0.0 if action and mse is not None else mse if mse is not None else None,
                "force_rmse_eV_A": 0.0 if action and mse is not None else math.sqrt(mse) if mse is not None else None,
                "reward": step_reward, "unsafe": unsafe,
                "mlff_seconds": cheap_time, "selected_dft_seconds": dft_time if action else 0.0,
                "audit_dft_seconds": dft_time if not action else 0.0,
                "uncertainty_max_eV_A": float(np.max(cheap_unc)),
            })
            # A DFT-observed model gap is available next step ONLY if action==DFT.
            last_gap = mse if action else None
            last_action = action
            if store_positions:
                positions.append(atoms.get_positions().copy())
            # The next observation uses only MLFF, never a hidden DFT value.
            if not unsafe:
                _, next_force, next_time = calculate(cheap_calc, atoms)
                next_unc = force_uncertainty(cheap_calc, len(atoms))
                next_state = observe(atoms, next_force, t + 1, steps, last_gap, last_action, config, next_unc)
            else:
                next_force, next_time, next_unc = cheap_force, cheap_time, cheap_unc
                next_state = np.zeros(OBS_SIZE, dtype=np.float32)
            if step_reward is not None:
                transitions.append((state, action, step_reward, next_state, bool(unsafe or t + 1 == steps)))
                records.append({"step": t, "mse": float(mse), "unsafe": bool(unsafe)})
            if unsafe:
                break
            cheap_force, cheap_time, cheap_unc = next_force, next_time, next_unc
    summary = {
        "molecule": mol, "policy": policy_name, "atoms": len(frame["z"]), "seed": seed,
        "steps": len(history), "temperature_K": temperature, "timestep_fs": config["simulation"]["timestep_fs"],
        "audited": bool(audit), "dft_selected": sum(h["action"] == "dft" for h in history),
        "dft_audits": sum(h["action"] == "mlff" and h["audit_dft_seconds"] > 0 for h in history),
        "selected_wall_seconds": sum(h["mlff_seconds"] + h["selected_dft_seconds"] for h in history),
        "audit_wall_seconds": sum(h["audit_dft_seconds"] for h in history),
        "force_rmse_eV_A": float(np.sqrt(np.mean(audited)))
            if audit and (audited := [h["force_mse_eV2_A2"] for h in history
                                      if h["force_mse_eV2_A2"] is not None]) else None,
        "unstable": any(h["unsafe"] for h in history),
        "reference": "CP2K DFT" if audit else "not available on MLFF-only steps",
    }
    return {"summary": summary, "steps": history, "transitions": transitions,
            "records": records, "positions": positions}
