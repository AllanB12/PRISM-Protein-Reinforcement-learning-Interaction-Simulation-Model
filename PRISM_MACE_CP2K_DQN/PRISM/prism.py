"""PRISM entry point. All user-adjustable settings live in config.json.

Commands: inspect, prepare, train-mace, collect, train-dqn, simulate, evaluate, export.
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


def ensemble_paths(cfg: dict, family: str) -> list[Path]:
    size = int(cfg["mace"][family].get("ensemble_size", 0))
    return [mace_member(cfg, family, k)[2] for k in range(size)]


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
        f"--hidden_irreps={opts['hidden_irreps']}", f"--r_max={opts['r_max_A']}",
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


def policy_by_name(kind: str, cfg: dict, family: str, *, seed: int):
    if kind == "dqn":
        from dqn import policy_from_checkpoint
        filename = Path(cfg["output_dir"]) / family / "dqn.pt"
        if not filename.is_file():
            raise FileNotFoundError(f"Missing {filename}; run collect, then train-dqn")
        return policy_from_checkpoint(filename, cfg)
    if kind == "random":
        rng = random.Random(seed)
        def choose(_obs, _forces):
            return rng.randrange(2)
    elif kind == "always-mlff":
        def choose(_obs, _forces):
            return 0
    elif kind == "always-dft":
        def choose(_obs, _forces):
            return 1
    elif kind == "threshold":
        cutoff = float(cfg["rl"]["threshold_force_eV_A"])
        def choose(_obs, forces):
            return int(np.max(np.linalg.norm(forces, axis=1)) > cutoff)
    else:
        raise ValueError(f"Unknown policy: {kind}")
    choose.name = kind
    return choose


def single_run(cfg: dict, family: str, molecule: str, split: str, frame: int,
               policy_name: str, steps: int, audit: bool, seed: int):
    from engines import make_mace, simulate
    splits = split_data(cfg, family)
    matches = [m for m in splits[split] if m.name == molecule]
    if not matches:
        raise ValueError(f"Molecule '{molecule}' not found in {family}/{split}; use inspect")
    sample = frame_one(matches[0], frame)
    cheap = make_mace(cfg, family)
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


def collect(cfg: dict, family: str):
    """Real DFT at every collected state, both for chosen action and counterfactual audit.

    This is intentionally costly. Training never exposes the audit force to its
    policy before action selection. No fabricated 'DFT proxy' is used.
    """
    from engines import make_mace, simulate
    from dqn import save_transitions
    splits = split_data(cfg, family)
    cheap = make_mace(cfg, family)
    destination = Path(cfg["output_dir"]) / family
    for split in ("train", "valid"):
        examples = selected(splits[split], cfg["data"]["collect_molecules_per_split"])
        transitions = []
        for index, mol in enumerate(examples):
            sample = frame_one(mol, index=0)
            if len(sample["z"]) > int(cfg["cp2k"]["max_atoms"]):
                print(f"SKIP {mol.key}: {len(sample['z'])} atoms exceeds DFT limit")
                continue
            policy = policy_by_name("random", cfg, family, seed=cfg["seed"] + index)
            result = simulate(cfg, sample, cheap, policy, audit=True,
                              seed=int(cfg["seed"] + index), steps=cfg["data"]["collect_steps"],
                              store_positions=False)
            transitions.extend(result["transitions"])
            record(Path(cfg["output_dir"]) / "simulations.sqlite", result)
            print(f"Collected {split}: {mol.key}, {len(result['transitions'])} steps")
        if not transitions:
            raise RuntimeError(f"No {split} trajectories collected. Verify CP2K metadata "
                               "and size limit, or use smaller molecules.")
        save_transitions(destination / f"{split}_transitions.npz", transitions)
        print(f"Saved {len(transitions)} audited transitions for {split}")


def train_dqn(cfg: dict, family: str):
    from dqn import train
    folder = Path(cfg["output_dir"]) / family
    report = train(cfg, folder / "train_transitions.npz", folder / "valid_transitions.npz",
                   folder / "dqn.pt")
    (folder / "dqn_training.json").write_text(json.dumps(report, indent=2))
    print({key: val for key, val in report.items() if key != "history"})
    print("Held-out Bellman loss is a diagnostic, NOT evidence of better online MD.")


def evaluate(cfg: dict, family: str):
    from engines import make_mace, simulate
    mols = selected(split_data(cfg, family)["test"], cfg["data"]["evaluation_molecules"])
    if not mols:
        raise ValueError("No held-out test molecules were provided")
    cheap = make_mace(cfg, family)
    summaries = []
    for index, mol in enumerate(mols):
        sample = frame_one(mol, index=0)
        if len(sample["z"]) > int(cfg["cp2k"]["max_atoms"]):
            print(f"SKIP {mol.key}: exceeds DFT atom limit")
            continue
        outputs = {}
        for name in ("always-dft", "always-mlff", "threshold", "random", "dqn"):
            policy = policy_by_name(name, cfg, family, seed=cfg["seed"] + index)
            result = simulate(cfg, sample, cheap, policy, audit=True,
                              seed=int(cfg["seed"] + index), steps=cfg["data"]["evaluation_steps"])
            record(Path(cfg["output_dir"]) / "simulations.sqlite", result)
            outputs[name] = result
        reference = outputs["always-dft"]["positions"]
        for name, result in outputs.items():
            other = result["positions"]
            k = min(len(reference), len(other))
            displacement_rmse = float(np.sqrt(np.mean((np.array(reference[:k]) -
                                                        np.array(other[:k])) ** 2)))
            summaries.append({**result["summary"], "positions_rmse_vs_dft_A": displacement_rmse,
                              "trajectory_compared_steps": k - 1})
    if not summaries:
        raise RuntimeError("No test systems satisfy CP2K size/metadata constraints")
    folder = Path(cfg["output_dir"]) / family
    (folder / "evaluation.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))
    print("Evaluation performs CP2K audits on every visited state; audit time is NOT deployment cost.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare", "train-mace", "benchmark-mace", "collect", "train-dqn", "evaluate", "simulate"):
        p = sub.add_parser(name)
        p.add_argument("--family", required=True, choices=("mdcath", "spice"))
        if name in ("train-mace", "benchmark-mace"):
            p.add_argument("--member", type=int, default=None,
                           help="ensemble member k (seed + k) instead of the single model")
        if name == "simulate":
            p.add_argument("--molecule", required=True)
            p.add_argument("--split", default="test", choices=("train", "valid", "test"))
            p.add_argument("--frame", type=int, default=0)
            p.add_argument("--steps", type=int, default=None)
            p.add_argument("--policy", default="dqn",
                           choices=("dqn", "always-mlff", "always-dft", "threshold", "random"))
            p.add_argument("--audit", action="store_true", help="DFT on every step, even when MLFF selected")
    p = sub.add_parser("export")
    p.add_argument("--output", default="llm_export.json")
    args = ap.parse_args()
    cfg = read_config(args.config)
    if args.command == "inspect": inspect(cfg, args.family)
    elif args.command == "prepare": prepare(cfg, args.family)
    elif args.command == "train-mace": train_mace(cfg, args.family, args.member)
    elif args.command == "benchmark-mace": benchmark_mace(cfg, args.family, args.member)
    elif args.command == "collect": collect(cfg, args.family)
    elif args.command == "train-dqn": train_dqn(cfg, args.family)
    elif args.command == "evaluate": evaluate(cfg, args.family)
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
