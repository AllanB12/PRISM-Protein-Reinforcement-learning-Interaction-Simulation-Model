"""Smoke test: one CP2K PBE force call on a water molecule through the same ASE path PRISM uses.

Run after `source wulver/env.sh cp2k` (it reads cp2k.command from config.wulver.json).
"""
import json
import os
import time
from pathlib import Path
import sys

import numpy as np
from ase.build import molecule

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # engines.py is one level up
from engines import calculate, make_atoms, make_cp2k  # noqa: E402

cfg = json.loads(Path(os.environ.get("PRISM_CONFIG", "config.wulver.json")).read_text())
cfg["output_dir"] = str(Path("outputs").resolve())
water = molecule("H2O")
system = {"charge": 0, "multiplicity": 1, "pbc": [False] * 3}
atoms = make_atoms({"z": water.numbers, "R": water.positions}, system, cfg)
print("CP2K command:", cfg["cp2k"]["command"])
t0 = time.time()
with make_cp2k(cfg, system, Path(cfg["output_dir"]) / "cp2k" / "check" / "water") as calc:
    energy, forces, _ = calculate(calc, atoms)
print(f"CP2K OK in {time.time() - t0:.1f} s: E = {energy:.4f} eV, max |F| = {np.abs(forces).max():.3f} eV/A")
