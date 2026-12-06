"""CP2K speed and accuracy at a few settings, on held-out SPICE molecules of three sizes.

Run after `source wulver/env.sh cp2k` (reads config.wulver.json). For each molecule and
setting it times a cold call (CP2K start + first SCF) and a warm call on slightly moved atoms,
which is what each later MD step costs. Forces are compared with the reference setting.
Writes outputs/spice/cp2k_benchmark.json.
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # prism.py, engines.py
from prism import read_config, split_data  # noqa: E402
from dataset import frame_one, selected  # noqa: E402
from engines import calculate, get_system, make_atoms, make_cp2k  # noqa: E402

TARGET_ATOMS = (15, 30, 50)
# (cutoff Ry, vacuum margin A); the first is the current config and the reference.
SETTINGS = [(400, 8.0), (400, 5.0), (300, 5.0)]

cfg = read_config(os.environ.get("PRISM_CONFIG", "config.wulver.json"))
systems = json.loads(Path(cfg["systems_file"]).read_text())
pool = []
for mol in selected(split_data(cfg, "spice")["test"], 600):
    with np.load(mol.path) as npz:
        n = len(npz["z"])
    if mol.key in systems and n <= int(cfg["cp2k"]["max_atoms"]):
        pool.append((n, mol))
chosen = []
for target in TARGET_ATOMS:
    n, mol = min(pool, key=lambda item: abs(item[0] - target))
    chosen.append(mol)
print("ranks:", os.environ.get("SLURM_NTASKS"), "molecules:",
      [(m.key, len(frame_one(m)["z"])) for m in chosen], flush=True)

rng = np.random.default_rng(0)
results = []
out = Path(cfg["output_dir"]) / "spice" / "cp2k_benchmark.json"
out.parent.mkdir(parents=True, exist_ok=True)
for mol in chosen:
    frame = frame_one(mol)
    system = get_system(cfg, mol.key, frame["z"])
    shift = rng.normal(scale=0.01, size=frame["R"].shape)
    reference = None
    for cutoff, margin in SETTINGS:
        c = copy.deepcopy(cfg)
        c["cp2k"]["cutoff_Ry"] = cutoff
        c["chemistry"]["vacuum_margin_A"] = margin
        atoms = make_atoms(frame, system, c)
        label = Path(c["output_dir"]) / "cp2k" / "bench" / f"{mol.name}_{cutoff}_{int(margin)}"
        try:
            with make_cp2k(c, system, label) as calc:
                e1, f1, cold = calculate(calc, atoms)
                moved = atoms.copy()
                moved.positions += shift
                _, _, warm = calculate(calc, moved)
        except Exception as exc:   # record and keep going: one bad setting shouldn't stop the run
            row = {"molecule": mol.key, "atoms": len(atoms), "cutoff_Ry": cutoff,
                   "vacuum_margin_A": margin, "error": repr(exc)}
        else:
            row = {"molecule": mol.key, "atoms": len(atoms), "cutoff_Ry": cutoff,
                   "vacuum_margin_A": margin, "box_A": [round(float(x), 1) for x in atoms.cell.lengths()],
                   "cold_seconds": round(cold, 1), "warm_seconds": round(warm, 1), "energy_eV": e1}
            if reference is None:
                reference = (e1, f1)
            else:
                diff = f1 - reference[1]
                row["force_rmse_vs_ref_eV_A"] = float(np.sqrt(np.mean(diff ** 2)))
                row["force_maxdiff_vs_ref_eV_A"] = float(np.abs(diff).max())
                row["energy_diff_vs_ref_eV"] = e1 - reference[0]
        results.append(row)
        print(json.dumps(row), flush=True)
        out.write_text(json.dumps({"ranks": os.environ.get("SLURM_NTASKS"), "results": results}, indent=2))
print("Wrote", out)
