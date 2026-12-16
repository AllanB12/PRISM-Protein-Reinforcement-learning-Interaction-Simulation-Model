"""PRISM entry point. All user-adjustable settings live in config.json.

Commands: inspect, prepare, train-mace, benchmark-mace, collect, train-dqn, replay-eval,
evaluate, simulate, export.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

from dataset import discover, export_xyz, frame_one, frames, partition, selected
from storage import export_json, record


def read_config(filename: str) -> dict:
    path = Path(filename).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf8"))
    # Windows drive letters are not native Linux paths (including on clusters/WSL).
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", cfg["data_root"]):
        raise ValueError("Windows dataset path in config.json on Linux. Set data_root to a Linux path, e.g. /mnt/d/PRISM_data/DATAPATH")
    for key in ("data_root", "output_dir", "systems_file"):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str(p if p.is_absolute() else path.parent / p)
    for family in ("mdcath", "spice"):
        model = Path(cfg["mace"][family]["model_path"]).expanduser()
        cfg["mace"][family]["model_path"] = str(model if model.is_absolute() else path.parent / model)
    return cfg


def split_data(cfg: dict, family: str):
    return partition(discover(cfg["data_root"], family), seed=cfg["seed"],
                     valid_fraction=cfg["data"]["valid_fraction"])


def inspect(cfg: dict, family: str):
    splits = split_data(cfg, family)
    for split, files in splits.items():
        print(f"{family}/{split}: {len(files)} molecule files; examples: "
              f"{[m.name for m in files[:3]]}")
    print("Dataset manifest files are not required: split labels come from directory names.")
    print("Validation is molecule-held-out from train, not a frame-level split.")


def prepare(cfg: dict, family: str):
    splits = split_data(cfg, family)
    root = Path(cfg["output_dir"]) / family / "prepared"
    counts = export_xyz(splits, root, family, cfg["data"]["prepare_molecules_per_split"],
                        cfg["data"]["prepare_frames_per_molecule"],
                        cfg["data"]["max_atoms_for_mace"])
    print(f"EXTXYZ at {root} — {counts}")
    if family == "mdcath":
        print("mdCATH: E=0 labels are MISSING, and will receive zero energy weight.")
    print("IMPORTANT: no periodic cell in the supplied data; EXTXYZ uses explicitly nonperiodic approximation.")


def mace_member(cfg: dict, family: str, member: int | None):
    """(run name, build folder, model file, seed) for the single model or one ensemble member.

    Ensemble members live under outputs/<family>/ensemble/ so they never share checkpoints
    with the single model; member k is trained with seed = cfg seed + k.
    """
    folder = Path(cfg["output_dir"]) / family
    if member is None:
        return f"prism_{family}", folder / "mace_build", Path(cfg["mace"][family]["model_path"]), int(cfg["seed"])
    ens = folder / "ensemble"
    return (f"prism_{family}_m{member}", ens / f"build_m{member}", ens / f"m{member}.model",
            int(cfg["seed"]) + member)


def train_mace(cfg: dict, family: str, member: int | None = None):
    """Use the official MACE command, keeping third-party training code out of PRISM."""
    executable = shutil.which("mace_run_train")
    if not executable:
        raise RuntimeError("MACE training CLI not found. Install mace-torch on the CUDA cluster.")
    directory = Path(cfg["output_dir"]) / family / "prepared"
    for name in ("train.xyz", "valid.xyz"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing {directory / name}. Run prepare first.")
    name, build, dest, seed = mace_member(cfg, family, member)
    build.mkdir(parents=True, exist_ok=True)
    opts = cfg["mace_training"]
    batch_size = opts.get(f"batch_size_{family}", opts["batch_size"])
    from engines import resolve_device
    cmd = [
        executable, f"--name={name}", f"--train_file={directory / 'train.xyz'}",
        f"--valid_file={directory / 'valid.xyz'}", "--model=MACE",
        f"--hidden_irreps={opts.get(f'hidden_irreps_{family}', opts['hidden_irreps'])}", f"--r_max={opts.get(f'r_max_A_{family}', opts['r_max_A'])}",
        f"--batch_size={batch_size}", f"--max_num_epochs={opts['epochs']}",
        f"--patience={opts['patience']}", f"--lr={opts['learning_rate']}",
        f"--forces_weight={opts['forces_weight']}", "--default_dtype=float32",
        f"--device={resolve_device(cfg['device'])}", f"--seed={seed}",
        "--ema", "--ema_decay=0.99", "--amsgrad",
        # Label names written by dataset.export_xyz.
        "--energy_key=REF_energy", "--forces_key=REF_forces",
        # Resume from build/checkpoints after a cluster time limit or preemption.
        "--restart_latest",
    ]
    # Keep the held-out test dataset out of model training entirely.
    if family == "mdcath":
        elements = json.loads((directory / "elements.json").read_text())
        # No reference energies in mdCATH: forces ONLY. Never fit zero energies.
        cmd.extend(["--energy_weight=0.0", "--E0s=" + str({int(z): 0.0 for z in elements})])
    else:
        cmd.extend([f"--energy_weight={opts['energy_weight_spice']}", "--E0s=average"])
    print("Launching official MACE trainer in", build)
    subprocess.run(cmd, cwd=build, check=True)
    candidates = [p for p in build.rglob("*.model") if name in p.stem]
    if not candidates:
        raise RuntimeError(f"MACE finished but {name}.model was not found under {build}")
    best = sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    print(f"Trained MACE checkpoint saved to {dest}")


def policy_by_name(spec: str, cfg: dict, family: str, *, seed: int):
    """Policies are 'name' or 'name:value'. Every rule reads only the observation, so the same
    policy runs in closed-loop simulation and in offline replay.

      always-mlff, always-dft
      random[:p]          DFT with probability p (default 0.5)
      threshold[:F]       DFT when the largest cheap force exceeds F eV/A
      uncertainty[:U]     DFT when the largest per-atom ensemble spread exceeds U eV/A;
                          the on-the-fly / FLARE-style decision rule (without retraining)
      dqn[:W]             trained agent; W selects dqn_cw<W>.pt from a cost-weight sweep
      regressor:R         supervised baseline: DFT when the predicted force RMSE exceeds R eV/A
    """
    from engines import IDX_FORCE_MAX, IDX_UNC_MAX, UNC_SCALE
    kind, _, value = spec.partition(":")
    scale = float(cfg["rl"]["force_scale_eV_A"])
    if kind == "dqn":
        from dqn import policy_from_checkpoint
        filename = Path(cfg["output_dir"]) / family / (f"dqn_cw{value}.pt" if value else "dqn.pt")
        if not filename.is_file():
            raise FileNotFoundError(f"Missing {filename}; run collect, then train-dqn")
        choose = policy_from_checkpoint(filename, cfg)
        choose.name = spec
        return choose
    if kind == "random":
        p_dft = float(value) if value else 0.5
        rng = random.Random(seed)
        def choose(_obs, _forces):
            return int(rng.random() < p_dft)
    elif kind == "always-mlff":
        def choose(_obs, _forces):
            return 0
    elif kind == "always-dft":
        def choose(_obs, _forces):
            return 1
    elif kind == "threshold":
        cutoff = float(value) if value else float(cfg["rl"]["threshold_force_eV_A"])
        def choose(obs, _forces):
            return int(obs[IDX_FORCE_MAX] * scale > cutoff)
    elif kind == "uncertainty":
        tau = float(value) if value else float(cfg["rl"]["uncertainty_threshold_eV_A"])
        def choose(obs, _forces):
            return int(obs[IDX_UNC_MAX] * UNC_SCALE > tau)
    elif kind == "regressor":
        from dqn import error_model_from_checkpoint
        filename = Path(cfg["output_dir"]) / family / "error_model.pt"
        if not filename.is_file():
            raise FileNotFoundError(f"Missing {filename}; run train-regressor")
        if not value:
            raise ValueError("regressor needs a threshold, e.g. regressor:0.4 (predicted RMSE, eV/A)")
        predict, tau = error_model_from_checkpoint(filename, cfg), float(value)
        def choose(obs, _forces):
            return int(predict(obs) > tau)
    else:
        raise ValueError(f"Unknown policy: {spec}")
    choose.name = spec
    return choose


def rl_molecules(cfg: dict, family: str, split: str, count: int | None) -> list:
    """Molecules CP2K can run: have charge/spin metadata and rl_min_atoms..rl_max_atoms atoms.
    Deterministic order (the dataset partition), so every job and shard sees the same list."""
    path = Path(cfg["systems_file"])
    systems = json.loads(path.read_text()) if path.is_file() else {}
    lo = int(cfg["data"].get("rl_min_atoms", 1))
    hi = min(int(cfg["data"].get("rl_max_atoms", cfg["cp2k"]["max_atoms"])), int(cfg["cp2k"]["max_atoms"]))
    chosen = []
    for mol in split_data(cfg, family)[split]:
        if mol.key not in systems:
            continue
        with np.load(mol.path) as npz:
            n = len(npz["z"])
        if lo <= n <= hi:
            chosen.append(mol)
            if count and len(chosen) >= count:
                break
    return chosen


def single_run(cfg: dict, family: str, molecule: str, split: str, frame: int,
               policy_name: str, steps: int, audit: bool, seed: int):
    from engines import make_cheap, simulate
    splits = split_data(cfg, family)
    matches = [m for m in splits[split] if m.name == molecule]
    if not matches:
        raise ValueError(f"Molecule '{molecule}' not found in {family}/{split}; use inspect")
    sample = frame_one(matches[0], frame)
    cheap = make_cheap(cfg, family)
    policy = policy_by_name(policy_name, cfg, family, seed=seed)
    result = simulate(cfg, sample, cheap, policy, audit=audit, seed=seed, steps=steps)
    run_id = record(Path(cfg["output_dir"]) / "simulations.sqlite", result)
    print(json.dumps({"run_id": run_id, **result["summary"]}, indent=2))


def benchmark_mace(cfg: dict, family: str, member: int | None = None):
    """Held-out force precision against NPZ labels, without any DFT engine.

    For mdCATH the labels are classical MD, NOT quantum reference forces.
    For SPICE they are its published DFT forces, which may differ from CP2K.
    """
    from engines import calculate, make_atoms, make_mace
    count = cfg["data"].get("benchmark_molecules", cfg["data"]["evaluation_molecules"])
    mols = selected(split_data(cfg, family)["test"], count)
    if not mols:
        raise ValueError("No held-out test molecules")
    model = mace_member(cfg, family, member)[2]
    calc = make_mace(cfg, family, model_path=model)
    entries = []
    all_error = 0.0
    all_values = 0
    for mol in mols:
        total_error, n, duration = 0.0, 0, 0.0
        for example in frames(mol, cfg["data"]["prepare_frames_per_molecule"]):
            if len(example["z"]) > cfg["data"]["max_atoms_for_mace"]:
                continue
            # NPZ data have no PBC cell. This is the same nonperiodic
            # approximation used in the EXTXYZ preparation step.
            atoms = make_atoms(example, {"pbc": [False] * 3}, cfg)
            _, predicted, seconds = calculate(calc, atoms)
            difference = predicted - example["F"]
            total_error += float(np.square(difference).sum())
            n += difference.size
            duration += seconds
        if n:
            entries.append({"molecule": mol.key, "atoms": len(example["z"]),
                            "force_mse_eV2_A2": total_error / n,
                            "force_rmse_eV_A": float(np.sqrt(total_error / n)),
                            "mlff_seconds": duration})
            all_error += total_error
            all_values += n
    if not all_values:
        raise RuntimeError("No test configurations fit within the MLFF atom limit")
    report = {"family": family, "model": str(model), "reference": "SPICE DFT" if family == "spice" else "mdCATH classical MD",
              "pbc_assumption": "nonperiodic; no cell given in NPZ",
              "force_mse_eV2_A2": all_error / all_values,
              "force_rmse_eV_A": float(np.sqrt(all_error / all_values)), "molecules": entries}
    folder = Path(cfg["output_dir"]) / family
    folder.mkdir(parents=True, exist_ok=True)
    name = "mace_benchmark.json" if member is None else f"mace_benchmark_m{member}.json"
    (folder / name).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "molecules"}, indent=2))


def collect(cfg: dict, family: str, split: str | None = None, shard: int = 0, num_shards: int = 1):
    """CP2K-audited trajectories under a random behaviour policy, split across shards.

    train/valid: data.collect_steps steps, audited every data.collect_audit_every steps.
    test: data.evaluation_steps steps, audited at EVERY step; these feed replay-eval.
    Each shard saves after every molecule, so a timeout loses at most one molecule, and a
    molecule that fails in CP2K is logged and skipped. The policy never sees DFT before acting.
    """
    from engines import make_cheap, simulate
    from dqn import save_transitions
    if not 0 <= shard < num_shards:
        raise ValueError("Need 0 <= shard < num_shards")
    d = cfg["data"]
    counts = {"train": d["collect_molecules_per_split"],
              "valid": d.get("collect_valid_molecules", d["collect_molecules_per_split"]),
              "test": d["evaluation_molecules"]}
    cheap = make_cheap(cfg, family)
    folder = Path(cfg["output_dir"]) / family
    for part in ([split] if split else ["train", "valid"]):
        steps = d["evaluation_steps"] if part == "test" else d["collect_steps"]
        audit_every = 1 if part == "test" else int(d.get("collect_audit_every", 1))
        behaviour = f"random:{d.get('collect_dft_probability', 0.5)}"
        mols = list(enumerate(rl_molecules(cfg, family, part, counts[part])))[shard::num_shards]
        tag = f"{part}_s{shard:03d}of{num_shards:03d}"
        out = folder / "transitions" / f"{tag}.npz"
        transitions, extras = [], {"mse": [], "unsafe": [], "step": [], "traj": []}
        print(f"{tag}: {len(mols)} molecules, {steps} steps, audit every {audit_every}", flush=True)
        for index, mol in mols:
            sample = frame_one(mol, index=0)
            try:
                policy = policy_by_name(behaviour, cfg, family, seed=cfg["seed"] + index)
                result = simulate(cfg, sample, cheap, policy, audit=True, seed=int(cfg["seed"] + index),
                                  steps=steps, store_positions=False, audit_every=audit_every)
            except Exception as exc:   # one bad molecule (e.g. SCF failure) must not end the shard
                print(f"FAILED {mol.key}: {exc!r}", flush=True)
                continue
            transitions.extend(result["transitions"])
            for rec in result["records"]:
                extras["mse"].append(rec["mse"])
                extras["unsafe"].append(rec["unsafe"])
                extras["step"].append(rec["step"])
                extras["traj"].append(index)
            record(folder / "runs" / f"{tag}.sqlite", result)
            if transitions:
                save_transitions(out, transitions, **extras)
            s = result["summary"]
            print(f"{part} {mol.key}: {s['atoms']} atoms, {s['steps']} steps, {s['dft_selected']} DFT + "
                  f"{s['dft_audits']} audits, {s['selected_wall_seconds'] + s['audit_wall_seconds']:.0f} s",
                  flush=True)
        print(f"Saved {len(transitions)} audited transitions to {out}" if transitions
              else f"WARNING: no transitions for {tag}", flush=True)


def transition_files(cfg: dict, family: str, part: str) -> list[Path]:
    folder = Path(cfg["output_dir"]) / family
    files = sorted((folder / "transitions").glob(f"{part}_s*.npz"))
    legacy = folder / f"{part}_transitions.npz"
    return files or ([legacy] if legacy.is_file() else [])


def train_dqn(cfg: dict, family: str, cost_weight: float | None = None):
    import copy
    from dqn import train
    folder = Path(cfg["output_dir"]) / family
    tag = ""
    if cost_weight is not None:
        cfg = copy.deepcopy(cfg)
        cfg["reward"]["cost_weight"] = cost_weight
        tag = f"_cw{cost_weight:g}"
    train_files, valid_files = transition_files(cfg, family, "train"), transition_files(cfg, family, "valid")
    if not train_files or not valid_files:
        raise FileNotFoundError(f"No train/valid transitions under {folder}; run collect first")
    report = train(cfg, train_files, valid_files, folder / f"dqn{tag}.pt")
    report["cost_weight"] = cfg["reward"]["cost_weight"]
    (folder / f"dqn_training{tag}.json").write_text(json.dumps(report, indent=2))
    print({key: val for key, val in report.items() if key != "history"})
    print("Held-out Bellman loss is a diagnostic, NOT evidence of better online MD.")


def train_regressor(cfg: dict, family: str):
    from dqn import train_error_model
    folder = Path(cfg["output_dir"]) / family
    train_files, valid_files = transition_files(cfg, family, "train"), transition_files(cfg, family, "valid")
    if not train_files or not valid_files:
        raise FileNotFoundError(f"No train/valid transitions under {folder}; run collect first")
    report = train_error_model(cfg, train_files, valid_files, folder / "error_model.pt")
    (folder / "error_model_training.json").write_text(json.dumps(report, indent=2))
    print({key: val for key, val in report.items() if key != "history"})


def replay_eval(cfg: dict, family: str):
    """Offline comparison of decision rules on the fully audited held-out test trajectories.

    Every rule decides on the SAME recorded states, so DFT use and force error are directly
    comparable, and thresholds can be swept for free. Each rule's own history (last action,
    last observed gap) is replayed into its observation. Limitation: the states come from the
    behaviour policy's trajectory, so feedback of a rule's choices on the dynamics is not
    captured; closed-loop `evaluate` runs check a few operating points for that.
    """
    import copy
    from dqn import read_arrays
    from engines import IDX_FORCE_MAX, IDX_HAS_GAP, IDX_LAST_ACTION, IDX_LAST_GAP, IDX_UNC_MAX, UNC_SCALE
    folder = Path(cfg["output_dir"]) / family
    files = transition_files(cfg, family, "test")
    if not files:
        raise FileNotFoundError(f"No test transitions under {folder}; run collect --split test")
    data = read_arrays(files)
    if "mse" not in data:
        raise ValueError("Test transitions lack raw records; re-collect with this version")
    order = np.lexsort((data["step"], data["traj"]))
    s, mse, traj = data["s"][order], data["mse"][order].astype(float), data["traj"][order]
    rmse = np.sqrt(mse)
    scale = float(cfg["rl"]["force_scale_eV_A"])
    bad = float(cfg["rl"].get("bad_step_rmse_eV_A", 0.5))
    cpu = copy.deepcopy(cfg)
    cpu["device"] = "cpu"
    quantiles = np.linspace(0.05, 0.95, 19)
    specs = ["always-mlff", "always-dft"] + [f"random:{p:.1f}" for p in np.arange(0.1, 1.0, 0.1)]
    specs += [f"threshold:{v:.6g}" for v in np.unique(np.quantile(s[:, IDX_FORCE_MAX] * scale, quantiles))]
    specs += [f"uncertainty:{v:.6g}" for v in np.unique(np.quantile(s[:, IDX_UNC_MAX] * UNC_SCALE, quantiles))]
    specs += ["dqn:" + p.stem[len("dqn_cw"):] for p in sorted(folder.glob("dqn_cw*.pt"))]
    if (folder / "dqn.pt").is_file():
        specs.append("dqn")
    predictor = None
    if (folder / "error_model.pt").is_file():
        from dqn import error_model_from_checkpoint
        predictor = error_model_from_checkpoint(folder / "error_model.pt", cpu)
        predicted = predictor.many(s)
        specs += [f"regressor:{v:.6g}" for v in np.unique(np.quantile(predicted, quantiles))]
    oracle = [("oracle", float(v)) for v in np.unique(np.quantile(rmse, quantiles))]

    # Uncertainty over held-out molecules: bootstrap whole trajectories (steps within one
    # trajectory are correlated), with the same resamples for every rule so differences are paired.
    _, inv = np.unique(traj, return_inverse=True)
    n_traj = int(inv.max()) + 1
    boot = np.random.default_rng(int(cfg["seed"])).integers(0, n_traj, size=(2000, n_traj))
    steps_per_traj = np.bincount(inv, minlength=n_traj)[boot].sum(axis=1)

    def resampled(actions):
        """(force RMSE, DFT fraction, bad-step fraction) for each bootstrap resample."""
        used = np.where(actions == 1, 0.0, mse)
        sums = [np.bincount(inv, w.astype(float), n_traj)[boot].sum(axis=1)
                for w in (used, actions, (actions == 0) & (rmse > bad))]
        return np.sqrt(sums[0] / steps_per_traj), sums[1] / steps_per_traj, sums[2] / steps_per_traj

    def ci(x):
        return [round(float(v), 6) for v in np.percentile(x, [2.5, 97.5])]

    def score(name, actions):
        used = np.where(actions == 1, 0.0, mse)
        b_rmse, b_dft, b_bad = resampled(actions)
        return {"policy": name, "family": name.split(":")[0], "steps": int(len(actions)),
                "trajectories": n_traj, "dft_fraction": float(actions.mean()),
                "force_rmse_used_eV_A": float(np.sqrt(used.mean())),
                "bad_step_fraction": float(np.mean((actions == 0) & (rmse > bad))),
                "dft_fraction_ci95": ci(b_dft), "force_rmse_ci95": ci(b_rmse), "bad_step_ci95": ci(b_bad)}

    def replay(spec):
        choose = policy_by_name(spec, cpu, family, seed=int(cfg["seed"]))
        actions = np.zeros(len(s), dtype=int)
        last_gap, last_action = None, 0
        for i in range(len(s)):
            if i == 0 or traj[i] != traj[i - 1]:
                last_gap, last_action = None, 0
            obs = s[i].copy()
            obs[IDX_LAST_GAP] = 0.0 if last_gap is None else np.sqrt(max(last_gap, 0.0)) / scale
            obs[IDX_HAS_GAP] = float(last_gap is not None)
            obs[IDX_LAST_ACTION] = float(last_action)
            actions[i] = int(choose(obs, None))
            last_gap = mse[i] if actions[i] else None
            last_action = actions[i]
        return actions

    rows, decisions = [], {}
    for spec in specs:
        decisions[spec] = replay(spec)
        rows.append(score(spec, decisions[spec]))
    for name, v in oracle:   # knows the true error: an upper bound, not a usable method
        rows.append(score(f"oracle:{v:.6g}", (rmse > v).astype(int)))

    # Head-to-head at equal cost: for each agent, the uncertainty threshold (on-the-fly rule) and
    # the oracle that call DFT on the same fraction of steps. The threshold is set from the test
    # set's own uncertainty distribution, which if anything favours the baseline.
    unc = s[:, IDX_UNC_MAX] * UNC_SCALE

    def matched(kind, f, lo, hi):
        """Threshold of a rule whose inputs depend on its own past calls (last observed error),
        found by bisection so that its DFT fraction on the test set matches f."""
        best = None
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            spec = f"{kind}:{mid:.6g}"
            if spec not in decisions:
                decisions[spec] = replay(spec)
            frac = float(decisions[spec].mean())
            if best is None or abs(frac - f) < abs(best[1] - f):
                best = (spec, frac)
            if abs(frac - f) < 0.002:
                break
            lo, hi = (mid, hi) if frac > f else (lo, mid)
        if best[0] not in {r["policy"] for r in rows}:
            rows.append(score(best[0], decisions[best[0]]))
        return best[0]

    comparisons, pooled = [], {"uncertainty": [], "regressor": []}
    for r in [r for r in rows if r["family"] == "dqn" and 0.0 < r["dft_fraction"] < 1.0]:
        f = r["dft_fraction"]
        spec = f"uncertainty:{float(np.quantile(unc, 1.0 - f)):.6g}"
        if spec not in decisions:
            decisions[spec] = replay(spec)
            rows.append(score(spec, decisions[spec]))
        orc = (rmse > np.quantile(rmse, 1.0 - f)).astype(int)
        d_rmse, _, d_bad = resampled(decisions[r["policy"]])
        u_rmse, u_dft, u_bad = resampled(decisions[spec])
        o_rmse = float(np.sqrt(np.where(orc == 1, 0.0, mse).mean()))
        u_row = next(x for x in rows if x["policy"] == spec)
        gap = u_row["force_rmse_used_eV_A"] - o_rmse
        comparisons.append({
            "dqn": r["policy"], "uncertainty": spec,
            "dqn_dft_fraction": f, "uncertainty_dft_fraction": u_row["dft_fraction"],
            "dqn_force_rmse": r["force_rmse_used_eV_A"], "uncertainty_force_rmse": u_row["force_rmse_used_eV_A"],
            "oracle_force_rmse": o_rmse,
            "rmse_difference": r["force_rmse_used_eV_A"] - u_row["force_rmse_used_eV_A"],
            "rmse_difference_ci95": ci(d_rmse - u_rmse),
            "p_dqn_not_better": float(np.mean(d_rmse - u_rmse >= 0.0)),
            "gap_to_oracle_closed": (u_row["force_rmse_used_eV_A"] - r["force_rmse_used_eV_A"]) / gap if gap > 0 else None,
            "dqn_bad_steps": r["bad_step_fraction"], "uncertainty_bad_steps": u_row["bad_step_fraction"],
            "bad_step_difference_ci95": ci(d_bad - u_bad),
        })
        pooled["uncertainty"].append(d_rmse - u_rmse)
        if predictor is not None:
            spec_r = matched("regressor", f, float(predicted.min()) - 1.0, float(predicted.max()) + 1.0)
            r_row = next(x for x in rows if x["policy"] == spec_r)
            g_rmse, _, g_bad = resampled(decisions[spec_r])
            comparisons[-1].update({
                "regressor": spec_r, "regressor_dft_fraction": r_row["dft_fraction"],
                "regressor_force_rmse": r_row["force_rmse_used_eV_A"],
                "rl_minus_regressor": r["force_rmse_used_eV_A"] - r_row["force_rmse_used_eV_A"],
                "rl_minus_regressor_ci95": ci(d_rmse - g_rmse),
                "p_dqn_not_better_than_regressor": float(np.mean(d_rmse - g_rmse >= 0.0)),
                "regressor_bad_steps": r_row["bad_step_fraction"],
            })
            pooled["regressor"].append(d_rmse - g_rmse)
    # One summary over all matched budgets: the mean RMSE difference, with the same trajectory
    # resamples at every budget so the correlation between budgets is respected.
    pooled_comparison = {}
    for name, diffs in pooled.items():
        if diffs:
            mean = np.mean(diffs, axis=0)
            pooled_comparison[name] = {"budgets": len(diffs), "mean_rmse_difference_ci95": ci(mean),
                                       "p_dqn_not_better": float(np.mean(mean >= 0.0))}
    report = {"family": family, "files": [str(f) for f in files], "bad_step_rmse_eV_A": bad,
              "note": "Decisions replayed on fixed, fully audited held-out trajectories. "
                      "95% intervals: 2000 bootstrap resamples of whole trajectories.",
              "rows": rows, "comparisons": comparisons, "pooled_comparison": pooled_comparison}
    (folder / "replay_eval.json").write_text(json.dumps(report, indent=2))
    print(f"{'policy':<24}{'DFT frac':>10}{'RMSE used':>11}{'bad steps':>11}")
    for r in rows:
        print(f"{r['policy']:<24}{r['dft_fraction']:>10.3f}{r['force_rmse_used_eV_A']:>11.4f}{r['bad_step_fraction']:>11.3f}")
    for c in comparisons:
        print(f"{c['dqn']} vs {c['uncertainty']} at {c['dqn_dft_fraction']:.1%} DFT: RMSE {c['dqn_force_rmse']:.4f} vs "
              f"{c['uncertainty_force_rmse']:.4f} (diff 95% CI {c['rmse_difference_ci95']}, oracle {c['oracle_force_rmse']:.4f})")
    for name, pc in pooled_comparison.items():
        print(f"RL minus {name}, mean over {pc['budgets']} budgets: 95% CI {pc['mean_rmse_difference_ci95']}, "
              f"p(not better) {pc['p_dqn_not_better']:.3f}")
    print(f"{len(s)} steps on {n_traj} held-out trajectories -> {folder / 'replay_eval.json'}")


def evaluate(cfg: dict, family: str, shard: int = 0, num_shards: int = 1,
             policies: list[str] | None = None, tag: str = ""):
    """Closed-loop runs: each policy drives its own trajectory, audited by CP2K at every step,
    and positions are compared with the always-DFT trajectory. Policies: `policies`, else
    data.evaluation_policies. A tag keeps a later batch from overwriting an earlier one."""
    from engines import make_cheap, simulate
    mols = list(enumerate(rl_molecules(cfg, family, "test", cfg["data"].get("closed_loop_molecules", 2))))
    mols = mols[shard::num_shards]
    if not mols:
        raise ValueError("No held-out test molecules for this shard")
    cheap = make_cheap(cfg, family)
    names = policies or cfg["data"].get("evaluation_policies",
                                        ["always-dft", "always-mlff", "threshold", "random", "uncertainty", "dqn"])
    tag = f"_{tag}" if tag else ""
    if names[0] != "always-dft":
        raise ValueError("evaluation_policies must start with always-dft (the reference trajectory)")
    folder = Path(cfg["output_dir"]) / family
    summaries = []
    for index, mol in mols:
        sample = frame_one(mol, index=0)
        outputs = {}
        for name in names:
            policy = policy_by_name(name, cfg, family, seed=cfg["seed"] + index)
            try:
                result = simulate(cfg, sample, cheap, policy, audit=True,
                                  seed=int(cfg["seed"] + index), steps=cfg["data"]["evaluation_steps"])
            except Exception as exc:
                print(f"FAILED {mol.key} {name}: {exc!r}", flush=True)
                continue
            record(folder / "runs" / f"eval{tag}_s{shard:03d}of{num_shards:03d}.sqlite", result)
            outputs[name] = result
        if "always-dft" not in outputs:
            continue
        reference = outputs["always-dft"]["positions"]
        for name, result in outputs.items():
            other = result["positions"]
            k = min(len(reference), len(other))
            displacement_rmse = float(np.sqrt(np.mean((np.array(reference[:k]) -
                                                        np.array(other[:k])) ** 2)))
            summaries.append({**result["summary"], "positions_rmse_vs_dft_A": displacement_rmse,
                              "trajectory_compared_steps": k - 1})
        print(json.dumps([x for x in summaries if x["molecule"] == mol.key], indent=1), flush=True)
    if not summaries:
        raise RuntimeError("No test systems satisfy CP2K size/metadata constraints")
    name = f"evaluation{tag}.json" if num_shards == 1 else f"evaluation{tag}_s{shard:03d}of{num_shards:03d}.json"
    (folder / name).write_text(json.dumps(summaries, indent=2))
    print("Evaluation performs CP2K audits on every visited state; audit time is NOT deployment cost.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare", "train-mace", "benchmark-mace", "collect", "train-dqn", "evaluate", "simulate", "train-regressor",
                 "replay-eval"):
        p = sub.add_parser(name)
        p.add_argument("--family", required=True, choices=("mdcath", "spice"))
        if name in ("train-mace", "benchmark-mace"):
            p.add_argument("--member", type=int, default=None,
                           help="ensemble member k (seed + k) instead of the single model")
        if name in ("collect", "evaluate"):
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
        if name == "evaluate":
            p.add_argument("--policies", nargs="+", default=None,
                           help="override data.evaluation_policies; must start with always-dft")
            p.add_argument("--tag", default="", help="suffix for this batch's output files")
        if name == "collect":
            p.add_argument("--split", default=None, choices=("train", "valid", "test"),
                           help="default: train and valid")
        if name == "train-dqn":
            p.add_argument("--cost-weight", type=float, default=None,
                           help="override reward.cost_weight; writes dqn_cw<W>.pt")
        if name == "simulate":
            p.add_argument("--molecule", required=True)
            p.add_argument("--split", default="test", choices=("train", "valid", "test"))
            p.add_argument("--frame", type=int, default=0)
            p.add_argument("--steps", type=int, default=None)
            p.add_argument("--policy", default="dqn",
                           help="always-mlff, always-dft, random[:p], threshold[:F], uncertainty[:U], dqn[:W]")
            p.add_argument("--audit", action="store_true", help="DFT on every step, even when MLFF selected")
    p = sub.add_parser("export")
    p.add_argument("--output", default="llm_export.json")
    args = ap.parse_args()
    cfg = read_config(args.config)
    if args.command == "inspect": inspect(cfg, args.family)
    elif args.command == "prepare": prepare(cfg, args.family)
    elif args.command == "train-mace": train_mace(cfg, args.family, args.member)
    elif args.command == "benchmark-mace": benchmark_mace(cfg, args.family, args.member)
    elif args.command == "collect": collect(cfg, args.family, args.split, args.shard, args.num_shards)
    elif args.command == "train-dqn": train_dqn(cfg, args.family, args.cost_weight)
    elif args.command == "evaluate": evaluate(cfg, args.family, args.shard, args.num_shards, args.policies, args.tag)
    elif args.command == "replay-eval": replay_eval(cfg, args.family)
    elif args.command == "train-regressor": train_regressor(cfg, args.family)
    elif args.command == "simulate":
        single_run(cfg, args.family, args.molecule, args.split, args.frame, args.policy,
                   args.steps or cfg["simulation"]["steps"], args.audit, cfg["seed"])
    elif args.command == "export":
        path = Path(args.output)
        if not path.is_absolute(): path = Path(cfg["output_dir"]) / path
        print("Exported", export_json(Path(cfg["output_dir"]) / "simulations.sqlite", path))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f"PRISM error: {exc}") from exc
