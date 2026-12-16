"""Write CP2K charge/multiplicity metadata for SPICE molecules (PRISM_MACE_CP2K_DQN/PRISM/systems.json).

The compiled NPZ files have no charge or spin, and CP2K needs both. SPICE stores a mapped
SMILES per molecule, and its DFT was run at that SMILES' total formal charge. This script
reads the charge from the SMILES, cross-checks it against the sum of SPICE's own MBIS atomic
charges, and takes multiplicity from electron parity (SPICE is closed-shell, so an odd
electron count is reported and skipped rather than guessed).

    python scripts/make_spice_systems.py --spice D:/PRISM_data/raw/spice/SPICE-2.0.1.hdf5 \
        --root D:/PRISM_data/DATAPATH
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np

BRACKET_ATOM = re.compile(r"\[([^\]]+)\]")
CHARGE = re.compile(r"([+-])(\d+|\1*)$")


def smiles_charge(smiles: str) -> int:
    """Total formal charge: sum of the charge suffix of every bracket atom ([N+:3], [Mg+2], [O--])."""
    total = 0
    for atom in BRACKET_ATOM.findall(smiles):
        m = CHARGE.search(atom.split(":")[0])
        if m:
            sign = 1 if m.group(1) == "+" else -1
            tail = m.group(2)
            total += sign * (int(tail) if tail.isdigit() else 1 + len(tail))
    return total


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--spice", type=Path, default=Path("D:/PRISM_data/raw/spice/SPICE-2.0.1.hdf5"))
    p.add_argument("--root", type=Path, default=Path("D:/PRISM_data/DATAPATH"),
                   help="DATAPATH holding manifest_spice.json")
    p.add_argument("--out", type=Path, default=here / "PRISM_MACE_CP2K_DQN" / "PRISM" / "systems.json")
    args = p.parse_args()

    manifest = json.loads((args.root / "manifest_spice.json").read_text())["molecules"]
    mols = manifest.values() if isinstance(manifest, dict) else manifest
    wanted = [m for m in mols if m["status"] in ("converted", "existing")]

    out = json.loads(args.out.read_text()) if args.out.is_file() else {}
    kept = mismatch = odd = 0
    with h5py.File(args.spice) as h:
        for m in wanted:
            g = h[m["spice_name"]]
            smiles = g["smiles"][0]
            smiles = smiles.decode() if isinstance(smiles, bytes) else str(smiles)
            charge = smiles_charge(smiles)
            if "mbis_charges" in g:
                mbis = float(np.nansum(g["mbis_charges"][0]))
                if np.isfinite(mbis) and round(mbis) != charge:
                    mismatch += 1
                    continue
            electrons = int(g["atomic_numbers"][()].astype(np.int64).sum()) - charge
            if electrons % 2:
                odd += 1
                continue
            out[f"spice/{m['molecule']}"] = {"charge": charge, "multiplicity": 1,
                                             "pbc": [False, False, False]}
            kept += 1
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{args.out}: {kept} SPICE systems written; skipped {mismatch} with SMILES/MBIS charge "
          f"disagreement and {odd} with an odd electron count")


if __name__ == "__main__":
    main()
