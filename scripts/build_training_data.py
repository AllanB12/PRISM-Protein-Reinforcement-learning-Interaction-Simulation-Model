"""Compile the RL simulation agent's training data (mdCATH + SPICE) into the DATAPATH layout.

The simulator (PRISM_MACE_CP2K_DQN/PRISM, dataset.py) reads one NPZ per molecule at
    <root>/<family>/<molecule>/full/<train|test>/nequip_npz.npz
with z[N], R[M,N,3] in Angstrom, F[M,N,3] in eV/Angstrom and E[M] in eV. This script writes
mdCATH protein domains and SPICE molecules into that layout.

  mdCATH  (huggingface.co/datasets/compsciencelab/mdCATH, CC BY 4.0)
      Protein domains, 5 temperatures x 5 replicas, a frame every 1 ns, classical forces.
      Domains are taken smallest first (the force models compute every atom pair, so cost grows
      with atoms squared) until the size budget is reached. Each domain is downloaded, converted
      and its raw file deleted, so the disk never holds both copies. Re-running resumes.
      No potential energies are published: E is written as zeros (training uses forces only).
  SPICE 2.0.1 (zenodo.org/records/10975225, CC0)
      Small molecules, dipeptides and amino acids at wB97M-D3BJ/def2-TZVPPD. One 37.5 GB file.
      Molecules with elements above Z=36 (iodine) are skipped; the simulator supports Z=1..36.

Molecules are split by molecule, not by frame: about --test-fraction of them go to a test/
folder that `prism.py` never trains on, for the generalization experiment.

  python scripts/build_training_data.py --plan                       # what would be built
  python scripts/build_training_data.py --limit 3 --no-spice         # small trial
  python scripts/build_training_data.py                              # full build (~530 GB)
  python scripts/build_training_data.py --frame-stride 10            # every protein, 1 frame in 10 (~53 GB)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

KCAL_PER_MOL_TO_EV = 0.0433641153087705
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
MAX_Z = 36  # prism.py MASS table

MDCATH_REPO = "compsciencelab/mdCATH"
SPICE_URL = "https://zenodo.org/records/10975225/files/SPICE-2.0.1.hdf5?download=1"
SPICE_MD5 = "bfba2224b6540e1390a579569b475510"
SPICE_FILE = "SPICE-2.0.1.hdf5"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split_of(name: str, test_fraction: float) -> str:
    """Stable split by molecule: the same name always lands in the same split."""
    bucket = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < test_fraction else "train"


def write_npz(folder: Path, **arrays) -> int:
    """Write atomically, so an interrupted run never leaves a half-written training file."""
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "nequip_npz.partial.npz"
    np.savez(partial, **arrays)
    os.replace(partial, folder / "nequip_npz.npz")
    return (folder / "nequip_npz.npz").stat().st_size


def existing_output(root: Path, family: str, name: str) -> Path | None:
    for split in ("train", "test"):
        path = root / family / name / "full" / split / "nequip_npz.npz"
        if path.exists():
            return path
    return None


# ---------------------------------------------------------------- mdCATH


def mdcath_plan(raw: Path, budget_gb: float, max_atoms: int | None) -> list[dict]:
    """Smallest domains first until the raw download size reaches the budget."""
    from huggingface_hub import HfApi, hf_hub_download

    source = hf_hub_download(MDCATH_REPO, "mdcath_source.h5", repo_type="dataset", local_dir=raw)
    with h5py.File(source) as h:
        atoms = {d: int(h[d].attrs["numProteinAtoms"]) for d in h}
    sizes = {
        f.path.removeprefix("data/mdcath_dataset_").removesuffix(".h5"): f.size
        for f in HfApi().list_repo_tree(MDCATH_REPO, "data", repo_type="dataset")
        if hasattr(f, "size")
    }
    plan, total = [], 0
    for domain in sorted(atoms, key=lambda d: (atoms[d], d)):
        if domain not in sizes or (max_atoms and atoms[domain] > max_atoms):
            continue
        if total + sizes[domain] > budget_gb * 1e9:
            break
        total += sizes[domain]
        plan.append({"domain": domain, "atoms": atoms[domain], "bytes": sizes[domain]})
    return plan


def convert_mdcath(h5_path: Path, domain: str, stride: int = 1) -> dict[str, np.ndarray]:
    """All temperatures and replicas of one domain, concatenated in (temperature, replica) order.

    stride keeps every stride-th frame of each trajectory (frames 0, stride, 2*stride, ...), so
    every temperature and replica stays represented. source_frame records each kept frame's
    index within its own trajectory.
    """
    with h5py.File(h5_path) as h:
        g = h[domain]
        z = g["z"][()].astype(np.int64)
        trajectories = [(int(t), int(r)) for t in g if t.isdigit() for r in g[t] if r.isdigit()]
        trajectories.sort()
        lengths = [g[str(t)][str(r)]["coords"].shape[0] for t, r in trajectories]
        counts = [len(range(0, n, stride)) for n in lengths]
        total = sum(counts)
        R = np.empty((total, len(z), 3), np.float32)
        F = np.empty((total, len(z), 3), np.float32)
        temperature = np.empty(total, np.int16)
        replica = np.empty(total, np.int8)
        source_frame = np.empty(total, np.int32)
        i = 0
        for (t, r), n, length in zip(trajectories, counts, lengths):
            traj = g[str(t)][str(r)]
            assert traj["coords"].attrs.get("unit") == "Angstrom", "unexpected coordinate unit"
            assert traj["forces"].attrs.get("unit") == "kcal/mol/Angstrom", "unexpected force unit"
            R[i:i + n] = traj["coords"][::stride]
            F[i:i + n] = traj["forces"][::stride]
            temperature[i:i + n], replica[i:i + n] = t, r
            source_frame[i:i + n] = np.arange(0, length, stride)
            i += n
    F *= KCAL_PER_MOL_TO_EV
    if int(z.max()) > MAX_Z or not (np.isfinite(R).all() and np.isfinite(F).all()):
        raise ValueError("unsupported element or non-finite values")
    return {"z": z, "R": R, "F": F, "E": np.zeros(total, np.float32),
            "temperature_K": temperature, "replica": replica, "source_frame": source_frame}


def build_mdcath(root: Path, raw: Path, plan: list[dict], test_fraction: float,
                 keep_raw: bool, workers: int, stride: int = 1) -> list[dict]:
    from huggingface_hub import hf_hub_download

    def one(item: dict) -> dict:
        domain = item["domain"]
        done = existing_output(root, "mdcath", domain)
        if done:
            return {**item, "split": done.parent.name, "status": "existing"}
        h5 = Path(hf_hub_download(MDCATH_REPO, f"data/mdcath_dataset_{domain}.h5",
                                  repo_type="dataset", local_dir=raw))
        arrays = convert_mdcath(h5, domain, stride)
        split = split_of(f"mdcath/{domain}", test_fraction)
        size = write_npz(root / "mdcath" / domain / "full" / split, **arrays)
        if not keep_raw:
            h5.unlink()
        return {**item, "split": split, "frames": int(len(arrays["R"])), "frame_stride": stride,
                "npz_bytes": size, "status": "converted"}

    results, written = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, item): item for item in plan}
        for n, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                result = future.result()
            except Exception as e:  # keep going; a re-run retries failed domains
                result = {**item, "status": f"failed: {e}"}
            results.append(result)
            written += result.get("npz_bytes", 0)
            log(f"mdCATH {n}/{len(plan)} {item['domain']} ({item['atoms']} atoms): {result['status']}"
                f"  [{written / 1e9:.1f} GB written this run]")
    return results


# ---------------------------------------------------------------- SPICE


def download_spice(raw: Path) -> Path:
    """Resumable download of the single SPICE HDF5 file, checked against Zenodo's MD5."""
    target = raw / SPICE_FILE
    done_marker = raw / (SPICE_FILE + ".md5ok")
    if done_marker.exists():
        return target
    raw.mkdir(parents=True, exist_ok=True)
    have = target.stat().st_size if target.exists() else 0
    request = urllib.request.Request(SPICE_URL, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if have and response.status != 206:
            have = 0  # server ignored the range: start over
        total = have + int(response.headers.get("Content-Length", 0))
        with open(target, "ab" if have else "wb") as out:
            last = time.time()
            while chunk := response.read(8 << 20):
                out.write(chunk)
                have += len(chunk)
                if time.time() - last > 30:
                    log(f"SPICE download {have / 1e9:.1f} / {total / 1e9:.1f} GB")
                    last = time.time()
    md5 = hashlib.md5()
    with open(target, "rb") as f:
        while block := f.read(64 << 20):
            md5.update(block)
    if md5.hexdigest() != SPICE_MD5:
        raise RuntimeError(f"SPICE checksum mismatch ({md5.hexdigest()}); delete {target} and retry")
    done_marker.touch()
    return target


def convert_spice_group(g: h5py.Group) -> dict[str, np.ndarray] | None:
    z = g["atomic_numbers"][()].astype(np.int64)
    if "dft_total_gradient" not in g or int(z.max()) > MAX_Z:
        return None
    R = g["conformations"][()].astype(np.float32) * BOHR_TO_ANGSTROM
    F = -g["dft_total_gradient"][()].astype(np.float32) * (HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    E = g["formation_energy"][()].astype(np.float64) * HARTREE_TO_EV
    # SPICE 2.0.1 has one empty molecule ("54X VAL", shape (0,)); skip anything not [M, N, 3].
    if R.ndim != 3 or R.shape[1:] != (len(z), 3) or F.shape != R.shape or E.shape != (len(R),):
        return None
    keep = np.isfinite(R).all((1, 2)) & np.isfinite(F).all((1, 2)) & np.isfinite(E)
    if keep.sum() < 2:  # prism.py needs 2+ frames to hold one out for validation
        return None
    return {"z": z, "R": R[keep], "F": F[keep], "E": E[keep].astype(np.float32)}


def build_spice(root: Path, h5_path: Path, test_fraction: float, limit: int | None) -> list[dict]:
    results = []
    with h5py.File(h5_path) as h:
        names = sorted(h)
        if limit:
            names = names[:limit]
        for n, name in enumerate(names, 1):
            g = h[name]
            subset = g["subset"][0].decode() if "subset" in g else "unknown"
            # Group names are SMILES or sequences, which aren't safe folder names: use a stable id.
            mol_id = "spice-" + hashlib.sha1(name.encode()).hexdigest()[:12]
            entry = {"molecule": mol_id, "spice_name": name, "subset": subset}
            done = existing_output(root, "spice", mol_id)
            if done:
                results.append({**entry, "split": done.parent.name, "status": "existing"})
                continue
            arrays = convert_spice_group(g)
            if arrays is None:
                results.append({**entry, "status": "skipped"})
                continue
            split = split_of(f"spice/{mol_id}", test_fraction)
            write_npz(root / "spice" / mol_id / "full" / split, **arrays)
            results.append({**entry, "split": split, "atoms": int(len(arrays["z"])),
                            "frames": int(len(arrays["R"])), "status": "converted"})
            if n % 5000 == 0:
                log(f"SPICE {n}/{len(names)} molecules")
    return results


# ---------------------------------------------------------------- main


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Compile mdCATH + SPICE into PRISM's DATAPATH layout.")
    p.add_argument("--root", type=Path, default=Path("D:/PRISM_data/DATAPATH"),
                   help="DATAPATH folder to write (pass the same folder to prism.py --root)")
    p.add_argument("--raw", type=Path, default=Path("D:/PRISM_data/raw"), help="Download folder")
    p.add_argument("--mdcath-gb", type=float, default=590, help="mdCATH download budget in GB")
    p.add_argument("--max-atoms", type=int, help="Skip mdCATH domains larger than this")
    p.add_argument("--limit", type=int, help="Only the first N mdCATH domains / SPICE molecules (trial)")
    p.add_argument("--test-fraction", type=float, default=0.1, help="Share of molecules held out")
    p.add_argument("--no-mdcath", action="store_true")
    p.add_argument("--no-spice", action="store_true")
    p.add_argument("--keep-raw", action="store_true", help="Keep downloaded mdCATH files")
    p.add_argument("--workers", type=int, default=3, help="Domains downloaded and converted in parallel")
    p.add_argument("--frame-stride", type=int, default=1,
                   help="Keep every Nth mdCATH frame of each trajectory (10 cuts ~530 GB to ~53 GB)")
    p.add_argument("--plan", action="store_true", help="Print what would be built, then stop")
    args = p.parse_args()
    if args.frame_stride < 1:
        p.error("--frame-stride must be 1 or more")

    # Free space on the filesystem that will hold the data (not the drive root: /course on Wulver).
    target = args.root
    while not target.exists():
        target = target.parent
    free = shutil.disk_usage(target).free

    if not args.no_mdcath:
        plan = mdcath_plan(args.raw / "mdcath", args.mdcath_gb, args.max_atoms)
        if args.limit:
            plan = plan[:args.limit]
        download = sum(i["bytes"] for i in plan)
        # Output is about 0.9x the download per frame kept; raw files only exist while converting.
        need = 0.9 * download / args.frame_stride + 2 * args.workers * max((i["bytes"] for i in plan), default=0)
        log(f"mdCATH: {len(plan)} domains, {download / 1e9:.0f} GB to download, "
            f"~{need / 1e9:.0f} GB on disk (frame stride {args.frame_stride}), "
            f"{plan[0]['atoms'] if plan else 0}-{plan[-1]['atoms'] if plan else 0} atoms each; "
            f"{free / 1e9:.0f} GB free at {target}")
        if not args.plan:
            if need > free * 0.95:
                sys.exit("Not enough free disk space for this budget; lower --mdcath-gb or raise --frame-stride.")
            results = build_mdcath(args.root, args.raw / "mdcath", plan, args.test_fraction,
                                   args.keep_raw, args.workers, args.frame_stride)
            save_manifest(args.root, "mdcath", {r["domain"]: r for r in results})
    if not args.no_spice and not args.plan:
        h5_path = download_spice(args.raw / "spice")
        results = build_spice(args.root, h5_path, args.test_fraction, args.limit)
        save_manifest(args.root, "spice", {r["molecule"]: r for r in results})
    elif not args.no_spice:
        log("SPICE: one 37.5 GB download; ~2M conformations, molecules with iodine skipped")
    if not args.plan:
        log(f"Done. Check with: python prism.py inspect --family mdcath  (in PRISM_MACE_CP2K_DQN/PRISM, "
            f"data_root = {args.root})")


def save_manifest(root: Path, family: str, entries: dict) -> None:
    """One manifest per family, so the mdCATH and SPICE builds can run at the same time."""
    path = root / f"manifest_{family}.json"
    old = json.loads(path.read_text())["molecules"] if path.exists() else {}
    merged = {**old, **entries}
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "units": {"R": "Angstrom", "F": "eV/Angstrom",
                  "E": "eV" if family == "spice" else "zeros (mdCATH publishes no energies)"},
        "molecules": merged}, indent=1))
    ok = [e for e in merged.values() if e.get("split")]
    log(f"{family}: {sum(e['split'] == 'train' for e in ok)} train, "
        f"{sum(e['split'] == 'test' for e in ok)} test, "
        f"{sum(str(e.get('status', '')).startswith('failed') for e in merged.values())} failed "
        f"(details in {path})")


if __name__ == "__main__":
    main()
