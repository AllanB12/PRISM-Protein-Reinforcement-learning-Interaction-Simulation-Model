"""Read-only access to the simulation database written by the RL simulation agent.

The database is the SQLite file from PRISM_MACE_CP2K_DQN/PRISM/storage.py (`record`):
  runs(id, summary_json)             summary: molecule, policy, atoms, steps, dft_selected,
                                       force_rmse_eV_A, unstable, selected/audit_wall_seconds, ...
  steps(run_id, step, details_json)  details: step, action ("mlff"/"dft"), force_rmse_eV_A,
                                       uncertainty_max_eV_A, reward, unsafe, timings

A missing database simply has no runs, so the front end can start before any simulation.
Coordinates are never returned: they are large and the LLM has no use for raw positions.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

# Every answer that uses run data repeats these.
SIMULATION_WARNINGS = [
    "Force errors compare MACE with CP2K (PBE) DFT at the same configuration; MACE was trained on "
    "SPICE (wB97M) data, so part of the error is a difference in level of theory.",
    "Times are wall-clock seconds measured on the Wulver cluster and vary with node load.",
    "Runs are 100 fs simulations of small molecules; longer runs or proteins may behave differently.",
]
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
MAX_RUNS_PER_CALL = 25   # more runs than this are summarised instead of listed
# Kept out of run lists to save context; get_simulation_run still shows everything.
DETAIL_ONLY = ("seed", "audited", "reference", "temperature_K", "timestep_fs", "dft_audits",
               "trajectory_compared_steps")


class RunNotFound(LookupError):
    pass


def molecule_matches(stored: str, query: str, case_id: str = "") -> bool:
    """'spice/spice-0452d27cef9d' matches itself and 'spice-0452d27cef9d'; a run labelled
    case_id 'M7' (the paper's numbering) also matches 'M7'."""
    stored, query = stored.lower(), query.strip().lower()
    return stored == query or stored.split("/", 1)[-1] == query or (bool(case_id) and case_id.lower() == query)


# Plain-English names the chat model uses for each decision-rule family.
POLICY_ALIASES = {
    "dqn": ("dqn", "rl", "rl agent", "reinforcement learning", "reinforcement-learning agent", "agent"),
    "uncertainty": ("uncertainty", "uncertainty threshold", "on-the-fly", "flare", "committee"),
    "regressor": ("regressor", "supervised", "supervised predictor", "supervised error predictor", "predictor"),
    "always-mlff": ("always-mlff", "always-mace", "mace", "mlff"),
    "always-dft": ("always-dft", "dft", "reference"),
}


def policy_matches(stored: str, query: str) -> bool:
    """'dqn:0.3' matches 'dqn:0.3', its family 'dqn', a plain name such as 'RL agent', and any
    item of a list such as 'dqn, uncertainty and regressor'."""
    stored = stored.lower()
    family = stored.split(":", 1)[0]
    for item in re.split(r"\s*(?:,|;|\band\b|\bor\b)\s*", query.strip().lower()):
        if item and (item == stored or item == family or item in POLICY_ALIASES.get(family, ())):
            return True
    return False


class SimulationStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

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
        """Molecule names, with the paper's label first when there is one ("M2 = spice/...")."""
        names = {(meta.get("case_id", ""), meta.get("molecule", "?")) for _, meta in self._runs()}
        return [f"{c} = {m}" if c else m for c, m in sorted(names, key=lambda x: (len(x[0]) == 0, len(x[0]), x))]

    def policies(self) -> list[str]:
        return sorted({meta.get("policy", "?") for _, meta in self._runs()})

    def overview(self, molecule: str | None = None, policy: str | None = None) -> dict[str, Any]:
        """The runs matching the filters, or a short overview if there are too many to list."""
        runs = self.list_runs(molecule, policy)
        if len(runs) <= MAX_RUNS_PER_CALL:
            return {"runs": runs, "available_molecules": self.molecules()}
        return {"total_runs": len(runs), "molecules": self.molecules(), "policies": self.policies(),
                "note": f"{len(runs)} runs is too many to list. Filter by molecule (e.g. 'M2') "
                        "and/or policy (e.g. 'dqn')."}

    def list_runs(self, molecule: str | None = None, policy: str | None = None) -> list[dict[str, Any]]:
        """One line per run, newest first, optionally filtered by molecule and/or policy."""
        out = []
        for rid, meta in reversed(self._runs()):
            if molecule and not molecule_matches(meta.get("molecule", ""), molecule, meta.get("case_id", "")):
                continue
            if policy and not policy_matches(meta.get("policy", ""), policy):
                continue
            out.append({"run_id": rid, **self.summary(rid, _meta=meta)})
        return out

    def summary(self, run_id: int, _meta: dict | None = None) -> dict[str, Any]:
        """The summary the simulation wrote, plus the share of steps that used DFT."""
        meta = self._metadata(run_id) if _meta is None else _meta  # raises RunNotFound
        out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta.items() if k not in DETAIL_ONLY}
        if meta.get("steps"):
            out["dft_fraction"] = round(meta.get("dft_selected", 0) / meta["steps"], 4)
        return out

    def run_details(self, run_id: int) -> dict[str, Any]:
        meta = self._metadata(run_id)
        return {"run_id": run_id, "summary": {**meta, **self.summary(run_id, _meta=meta)},
                "warnings": SIMULATION_WARNINGS}

    def steps(self, run_id: int, start: int = 0, end: int | None = None) -> dict[str, Any]:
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
            rows.append({"run_id": rid, **self.summary(rid, _meta=meta)})
        return rows

    def operating_points(self) -> list[tuple[list[str], float]]:
        """Groups of policies with a similar overall DFT budget: each RL agent with the uncertainty
        and predictor settings whose DFT share over all molecules is closest to the agent's.
        Returns (policies, the agent's DFT share over all molecules)."""
        totals: dict[str, list[int]] = {}
        for _, meta in self._runs():
            t = totals.setdefault(meta.get("policy", "?"), [0, 0])
            t[0] += meta.get("dft_selected", 0)
            t[1] += meta.get("steps", 0)
        rate = {p: s / n for p, (s, n) in totals.items() if n}
        family = lambda p: p.split(":", 1)[0]
        groups = []
        for agent in sorted((p for p in rate if family(p) == "dqn"), key=rate.get):
            group = [agent]
            for fam in ("uncertainty", "regressor"):
                options = [p for p in rate if family(p) == fam]
                if options:
                    group.append(min(options, key=lambda p: abs(rate[p] - rate[agent])))
            groups.append((group, rate[agent]))
        return groups

    def compare_rules(self, molecule: str) -> dict[str, Any]:
        """The decision rules on one molecule, grouped by similar DFT budget, with the most accurate
        rule in each group worked out here rather than left to the language model."""
        runs = {r["policy"]: r for r in self.list_runs(molecule)}
        if not runs:
            raise RunNotFound(f"No simulation runs for molecule {molecule}")
        names = {"dqn": "RL agent", "uncertainty": "uncertainty threshold", "regressor": "supervised predictor"}
        keep = ("dft_fraction", "force_rmse_eV_A", "positions_rmse_vs_dft_A")
        first = next(iter(runs.values()))
        out: dict[str, Any] = {"molecule": first.get("molecule"), "case_id": first.get("case_id"),
                               "atoms": first.get("atoms")}
        if "always-mlff" in runs:
            out["mace_only"] = {k: runs["always-mlff"].get(k) for k in keep}
        points = []
        for group, overall in self.operating_points():
            rows = [{"rule": names[p.split(":", 1)[0]], "policy": p, **{k: runs[p].get(k) for k in keep}}
                    for p in group if p in runs]
            if len(rows) < 2:
                continue
            best = min(r["force_rmse_eV_A"] for r in rows)
            least = min(r["dft_fraction"] for r in rows)
            winners = [r for r in rows if r["force_rmse_eV_A"] == best]
            others = [r for r in rows if r["force_rmse_eV_A"] != best]
            describe = lambda r: (f"{r['rule']} {r['force_rmse_eV_A']:.3g} eV/Å "
                                  f"with DFT on {100 * r['dft_fraction']:.0f}% of this molecule's steps")
            if not others:
                sentence = f"At about {100 * overall:.0f}% DFT, all rules tied: " + "; ".join(map(describe, rows)) + "."
            else:
                sentence = (f"At about {100 * overall:.0f}% DFT, the most accurate was "
                            + " and ".join(map(describe, winners)) + "; worse: " + "; ".join(map(describe, others)) + ".")
            lam = group[0].split(":", 1)[-1]
            points.append({"budget": f"about {100 * overall:.0f}% DFT over all molecules "
                                     f"(RL agent with lambda {lam}, and the other rules' closest settings)",
                           "in_words": sentence,
                           "rules": rows,
                           "most_accurate": [r["rule"] for r in rows if r["force_rmse_eV_A"] == best],
                           "fewest_dft_calls": [r["rule"] for r in rows if r["dft_fraction"] == least]})
        out["operating_points"] = points
        wins = {name: sum(name in p["most_accurate"] and len(p["most_accurate"]) < len(p["rules"]) for p in points)
                for name in names.values()}
        out["overall"] = (f"Over {len(points)} operating points, most accurate (ties with every rule not counted): "
                          + ", ".join(f"{n} {w}" for n, w in wins.items()) + ".")
        out["how_to_read"] = ("Each operating point compares rules tuned to use about the same share of DFT over all "
                              "molecules; on this one molecule their DFT use (dft_fraction) can differ. Lower "
                              "force_rmse_eV_A is better; a rule that is more accurate but used more DFT here paid "
                              "for it. lambda is the RL agent's cost setting, not a budget. most_accurate and "
                              "fewest_dft_calls are computed from the numbers.")
        return out
