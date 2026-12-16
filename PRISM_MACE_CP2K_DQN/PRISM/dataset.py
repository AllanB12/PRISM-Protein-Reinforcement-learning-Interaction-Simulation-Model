"""NPZ dataset discovery and molecule-held-out partitions. No dataset is loaded at import."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAMILIES = ("mdcath", "spice")


@dataclass(frozen=True)
class Molecule:
    family: str
    name: str
    path: Path
    split: str

    @property
    def key(self) -> str:
        return f"{self.family}/{self.name}"


def discover(root: str | Path, family: str) -> list[Molecule]:
    """Discover <root>/<family>/<molecule>/full/<train|test>/nequip_npz.npz.

    We never infer train/test labels from random frames or read test files as train.
    """
    root = Path(root).expanduser()
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if not (root / family).is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {root / family}")
    entries = []
    for folder in sorted((root / family).iterdir()):
        if not folder.is_dir():
            continue
        for split in ("train", "test"):
            p = folder / "full" / split / "nequip_npz.npz"
            if p.is_file():
                entries.append(Molecule(family, folder.name, p, split))
    return entries


def partition(entries: list[Molecule], seed: int = 42, valid_fraction: float = 0.1) -> dict[str, list[Molecule]]:
    """Molecule-held-out validation; supplied test remains wholly untouched.

    Files labeled train are partitioned by stable molecule ID, not by frames.
    If a molecule has both train and test files it is rejected (ID leakage).
    """
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")
    train_ids = {m.key for m in entries if m.split == "train"}
    test_ids = {m.key for m in entries if m.split == "test"}
    shared = train_ids & test_ids
    if shared:
        raise ValueError(f"Molecule appears in both train and test: {sorted(shared)[:3]}")
    train_only = [m for m in entries if m.split == "train"]
    if len(train_only) < 2:
        raise ValueError("At least two distinct training molecules are needed for held-out validation")
    # Exact validation count ensures nonempty train and validation for small datasets.
    n_val = max(1, min(len(train_only) - 1, round(len(train_only) * valid_fraction)))
    ordered = sorted(train_only, key=lambda m: hashlib.sha256(f"{seed}:{m.key}".encode()).digest())
    return {"train": ordered[n_val:], "valid": ordered[:n_val],
            "test": sorted((m for m in entries if m.split == "test"), key=lambda m: m.key)}


def selected(entries: list[Molecule], limit: int | None) -> list[Molecule]:
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive (or null for all)")
    return entries if limit is None else entries[:limit]


def frames(mol: Molecule, max_frames: int = 5):
    """Yield a bounded number of reference structures without keeping every NPZ in memory.

    np.load on compressed NPZ arrays still decompresses the R/F array for ONE
    molecule; use small max_frames and sufficient host RAM for large mdCATH files.
    """
    if max_frames < 1:
        raise ValueError("max_frames must be >= 1")
    with np.load(mol.path, allow_pickle=False) as npz:
        keys = set(npz.files)
        if not {"z", "R", "F", "E"} <= keys:
            raise ValueError(f"{mol.path}: missing required z/R/F/E arrays")
        z = np.asarray(npz["z"], dtype=np.int64)
        r = npz["R"]
        f = npz["F"]
        e = np.asarray(npz["E"], dtype=np.float64).reshape(-1)
        if z.ndim != 1 or r.ndim != 3 or r.shape[1:] != (len(z), 3):
            raise ValueError(f"{mol.path}: inconsistent z and R shapes")
        if f.shape != r.shape or e.shape != (len(r),):
            raise ValueError(f"{mol.path}: inconsistent F/E shapes")
        if not np.all(z > 0) or not np.isfinite(r).all() or not np.isfinite(f).all():
            raise ValueError(f"{mol.path}: invalid atomic numbers, positions or forces")
        # An all-zero E vector in mdCATH is missing-label metadata, not energy.
        has_energy = mol.family == "spice" and np.isfinite(e).all()
        if mol.family == "spice" and not has_energy:
            raise ValueError(f"{mol.path}: nonfinite SPICE reference energies")
        indices = np.linspace(0, len(r) - 1, min(max_frames, len(r)), dtype=np.int64)
        temp = npz["temperature_K"] if "temperature_K" in keys else None
        replica = npz["replica"] if "replica" in keys else None
        for i in indices:
            yield {
                "z": z.copy(), "R": np.asarray(r[i], dtype=np.float64).copy(),
                "F": np.asarray(f[i], dtype=np.float64).copy(),
                "E": float(e[i]) if has_energy else None,
                "temperature_K": int(temp[i]) if temp is not None else None,
                "replica": int(replica[i]) if replica is not None else None,
                "frame": int(i), "molecule": mol.key,
            }


def frame_one(mol: Molecule, index: int = 0):
    """Read one geometry (still decompresses the underlying R member)."""
    with np.load(mol.path, allow_pickle=False) as data:
        z = np.asarray(data["z"], dtype=np.int64)
        r = data["R"]
        if index < 0 or index >= len(r):
            raise IndexError(f"Frame {index} not in {mol.path} ({len(r)} frames)")
        temperature = int(data["temperature_K"][index]) if "temperature_K" in data else None
        coords = np.asarray(r[index], dtype=np.float64).copy()
        if coords.shape != (len(z), 3) or not np.isfinite(coords).all():
            raise ValueError(f"Invalid coordinates in {mol.path}")
        return {"z": z.copy(), "R": coords, "temperature_K": temperature,
                "molecule": mol.key, "frame": index}


def export_xyz(split: dict[str, list[Molecule]], output: Path, family: str,
               max_molecules: int | None, frames_per_molecule: int, max_atoms: int):
    """Produce EXTXYZ for the official MACE trainer. Does not invent mdCATH energies."""
    output.mkdir(parents=True, exist_ok=True)
    stats = {}
    all_elements = set()
    for part, molecules in split.items():
        path = output / f"{part}.xyz"
        count = 0
        with path.open("w", encoding="utf8") as out:
            for mol in selected(molecules, max_molecules):
                for sample in frames(mol, frames_per_molecule):
                    z, xyz, force = sample["z"], sample["R"], sample["F"]
                    if len(z) > max_atoms:
                        continue
                    all_elements.update(int(x) for x in z)
                    has_energy = sample["E"] is not None
                    # MACE reads forces from the EXTXYZ property; energy weight 0
                    # prevents missing mdCATH labels being treated as physics.
                    energy = sample["E"] if has_energy else 0.0
                    out.write(f"{len(z)}\n")
                    # REF_ keys: MACE 0.3.16 reads REF_energy/REF_forces by default, and ASE claims
                    # plain energy/forces for its own calculator results.
                    out.write('Properties=species:S:1:pos:R:3:REF_forces:R:3 '
                              f'REF_energy={energy:.12g} config_energy_weight={int(has_energy)} '
                              'pbc="F F F"\n')
                    for atom, pos, frc in zip(z, xyz, force):
                        # ASE symbols provided by table without requiring ASE in loader
                        from_symbol = SYMBOLS.get(int(atom))
                        if from_symbol is None:
                            raise ValueError(f"Unsupported atomic number {atom}; add element to SYMBOLS")
                        out.write(f"{from_symbol} " + " ".join(f"{float(x):.9g}" for x in (*pos, *frc)) + "\n")
                    count += 1
        stats[part] = count
    if not stats["train"] or not stats["valid"]:
        raise ValueError("No usable train/validation frames. Raise limits or inspect data.")
    (output / "elements.json").write_text(__import__("json").dumps(sorted(all_elements)), encoding="utf8")
    return stats


# Periodic table for all valid atomic numbers (not fixed to MD17 elements).
_SYMBOLS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
SYMBOLS = {z: symbol for z, symbol in enumerate(_SYMBOLS, 1)}
