"""Read-only access to the simulation database written by the RL simulation agent.

The database is the SQLite file from PRISM_slim/storage.py (`store_run`):
  runs(id, metadata JSON)          metadata: molecule, frame, source, high_method
  steps(run_id, step, value JSON)  value: step, method, proxy_force_rmse_eV_per_A,
                                          assumed_cost_units, unsafe, coordinates_A, reward

`storage.export_run()` always writes a JSON file, so this module reads SQLite directly and
reproduces its summary (a test checks they match). Coordinates are never returned: they
are large and the LLM has no use for raw positions.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from statistics import mean
from typing import Any

# The same caveats storage.export_run attaches; every answer that uses run data repeats them.
SIMULATION_WARNINGS = [
    "High method is a learned proxy, NOT ab initio/DFT.",
    "Costs are arbitrary assumed units, not benchmarked computation time.",
    "Force errors compare to proxy, NOT to independent DFT reference.",
]
#STEP_FIELDS = ("step", "method", "proxy_force_rmse_eV_per_A", "assumed_cost_units", "unsafe", "reward")
STEP_FIELDS = (
    "step",
    "action",
    "force_mse_eV2_A2",
    "force_rmse_eV_A",
    "reward",
    "unsafe",
    "mlff_seconds",
    "selected_dft_seconds",
    "audit_dft_seconds",
    "uncertainty_max_eV_A"
)
MAX_STEPS_PER_CALL = 50  # keeps tool output within the local model's context window


class RunNotFound(LookupError):
    pass


def molecule_matches(stored: str, query: str) -> bool:
    """'md17/ethanol' matches 'ethanol', 'Ethanol' and 'md17/ethanol'."""
    stored, query = stored.lower(), query.strip().lower()
    return stored == query or stored.split("/", 1)[-1] == query


class SimulationStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        '''
        if not self.path.exists():
            raise FileNotFoundError(f"Simulation database not found: {self.path}")
        '''

    def _connect(self) -> sqlite3.Connection:
        # Read-only, so the frontend can never change simulation results.
        return sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)

    def _runs(self) -> list[tuple[int, dict]]:
        if not self.path.exists():
            return []
        with self._connect() as db:
            if not db.execute("SELECT name FROM sqlite_master WHERE name='runs'").fetchone():
                return []
            return [(rid, json.loads(meta)) for rid, meta in db.execute("SELECT id, summary_json FROM runs ORDER BY id")]


    def _steps(self, run_id: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT details_json FROM steps WHERE run_id=? ORDER BY step", (run_id,)).fetchall()
        return [{k: v for k, v in json.loads(r[0]).items() if k != "coordinates_A"} for r in rows]

    def _metadata(self, run_id: int) -> dict:
        for rid, meta in self._runs():
            if rid == run_id:
                return meta
        raise RunNotFound(f"No simulation run with id {run_id}")

    def molecules(self) -> list[str]:
        return sorted({meta.get("molecule", "?") for _, meta in self._runs()})

    def list_runs(self, molecule: str | None = None) -> list[dict[str, Any]]:
        """One line per run, newest first, optionally filtered by molecule."""
        out = []
        for rid, meta in reversed(self._runs()):
            if molecule and not molecule_matches(meta.get("molecule", ""), molecule):
                continue
            out.append({"run_id": rid, **{k: meta.get(k) for k in ("molecule", "frame")},
                        **self.summary(rid, _meta=meta)})
        return out
    
    '''
    def summary(self, run_id: int, _meta: dict | None = None) -> dict[str, Any]:
        """storage.export_run's summary, plus a few extra statistics for explanations."""
        if _meta is None:
            self._metadata(run_id)  # raises RunNotFound
        steps = self._steps(run_id)
        if not steps:
            return {"steps": 0}
        errors = [s["proxy_force_rmse_eV_per_A"] for s in steps]
        methods = [s["method"] for s in steps]
        unsafe_steps = [s["step"] for s in steps if s["unsafe"]]
        return {
            # Same fields and formulas as storage.export_run:
            "steps": len(steps),
            "high_proxy_fraction": round(sum(m == "high_proxy" for m in methods) / len(steps), 6),
            "total_assumed_cost_units": sum(s["assumed_cost_units"] for s in steps),
            "mean_proxy_force_rmse_eV_per_A": round(mean(errors), 6),
            "unsafe": bool(unsafe_steps),
            # Extra, for explaining a run:
            "max_proxy_force_rmse_eV_per_A": round(max(errors), 6),
            "first_unsafe_step": unsafe_steps[0] if unsafe_steps else None,
            "method_switches": sum(a != b for a, b in zip(methods, methods[1:])),
            "mean_reward": round(mean(s.get("reward", 0.0) for s in steps), 4) if "reward" in steps[0] else None,
        }
    '''
    
    def summary(self, run_id, _meta=None):
        return self._metadata(run_id) if _meta is None else _meta

    def run_details(self, run_id: int) -> dict[str, Any]:
        meta = self._metadata(run_id)
        return {"run_id": run_id, "metadata": meta, "summary": self.summary(run_id, _meta=meta),
                "warnings": SIMULATION_WARNINGS}

    def steps(self, run_id: int, start: int = 1, end: int | None = None) -> dict[str, Any]:
        """Per-step records (no coordinates), at most MAX_STEPS_PER_CALL at a time."""
        self._metadata(run_id)
        rows = [s for s in self._steps(run_id) if s["step"] >= start and (end is None or s["step"] <= end)]
        truncated = len(rows) > MAX_STEPS_PER_CALL
        rows = rows[:MAX_STEPS_PER_CALL]
        result: dict[str, Any] = {"run_id": run_id, "steps": [{k: s.get(k) for k in STEP_FIELDS} for s in rows]}
        if truncated:
            result["note"] = f"Only the first {MAX_STEPS_PER_CALL} steps shown; ask for a later range for more."
        return result

    def compare(self, run_ids: list[int]) -> list[dict[str, Any]]:
        rows = []
        for rid in run_ids:
            meta = self._metadata(rid)
            rows.append({"run_id": rid, "molecule": meta.get("molecule"), **self.summary(rid, _meta=meta)})
        return rows
