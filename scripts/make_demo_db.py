"""Load the real closed-loop runs from Wulver into the simulation database the chat reads.

Each run is one decision rule (always-DFT, always-MACE, the RL agent, the uncertainty rule, the
supervised predictor) simulating one held-out molecule for 200 steps, with CP2K checking every
step. Inputs, all optional except the first:

  results   evaluation*.json files from outputs/spice on Wulver (run summaries)
  --runs    outputs/spice/runs/eval*.sqlite from Wulver; adds step-by-step records
  --cases   molecule_cases.csv from analysis/make_figures.py; labels molecules M1-M19 as in the paper

  python scripts/make_demo_db.py wulver_results/spice --runs wulver_results/spice/runs \
      --cases wulver_results/figures/molecule_cases.csv

Writes PRISM_MACE_CP2K_DQN/PRISM/<output_dir>/simulations.sqlite, the file `prism.py simulate`
also writes to, so new simulations appear next to these runs.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / "PRISM_MACE_CP2K_DQN" / "PRISM"
POLICY_ORDER = ("always-dft", "always-mlff", "dqn", "uncertainty", "regressor")


def load_storage():
    spec = importlib.util.spec_from_file_location("prism_rl_storage", RL / "storage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summaries(folder: Path) -> dict[tuple[str, str], dict]:
    """(policy, molecule) -> summary; each batch re-ran always-DFT, so the first copy is kept."""
    out = {}
    for f in sorted(folder.glob("evaluation*.json")):
        for r in json.loads(f.read_text()):
            out.setdefault((r["policy"], r["molecule"]), r)
    return out


def step_records(folder: Path | None) -> dict[tuple[str, str], tuple[dict, list[dict]]]:
    """(policy, molecule) -> (summary, steps) from the per-shard run databases, if given."""
    out = {}
    for f in sorted(folder.glob("eval*.sqlite")) if folder else []:
        with closing(sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)) as db:
            for rid, raw in db.execute("SELECT id, summary_json FROM runs ORDER BY id"):
                summary = json.loads(raw)
                steps = [json.loads(s) for (s,) in db.execute(
                    "SELECT details_json FROM steps WHERE run_id=? ORDER BY step", (rid,))]
                out.setdefault((summary["policy"], summary["molecule"]), (summary, steps))
    return out


def case_ids(path: Path | None) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        return {f"spice/{r['spice_molecule']}": r["id"] for r in csv.DictReader(fh)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--replace", action="store_true", help="overwrite an existing database")
    args = ap.parse_args()

    out = args.out or RL / json.loads((RL / "config.json").read_text())["output_dir"] / "simulations.sqlite"
    if out.exists():
        if not args.replace:
            raise SystemExit(f"{out} exists; pass --replace to rebuild it")
        out.unlink()

    summ, steps, labels = summaries(args.results), step_records(args.runs), case_ids(args.cases)
    keys = set(summ) | set(steps)
    if not keys:
        raise SystemExit(f"No closed-loop results found in {args.results}")

    def order(key):
        policy, molecule = key
        family = policy.split(":")[0]
        number = int(labels[molecule][1:]) if molecule in labels else 999
        return number, molecule, POLICY_ORDER.index(family) if family in POLICY_ORDER else 9, policy

    record = load_storage().record
    with_steps = 0
    for key in sorted(keys, key=order):
        base, rows = steps.get(key, (None, []))
        summary = {**(base or {}), **summ.get(key, {})}   # the JSON adds positions_rmse_vs_dft_A
        if key[1] in labels:
            summary["case_id"] = labels[key[1]]
        record(out, {"summary": summary, "steps": rows})
        with_steps += bool(rows)
    print(f"Wrote {len(keys)} runs ({with_steps} with step-by-step records, "
          f"{len({k[1] for k in keys})} molecules) to {out}")


if __name__ == "__main__":
    main()
