"""Minimal simulation result store. JSON export is intended for the LLM."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def record(path: str | Path, result: dict) -> int:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(file)) as con, con:
        con.execute('CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, summary_json TEXT NOT NULL)')
        con.execute('CREATE TABLE IF NOT EXISTS steps (run_id INTEGER, step INTEGER, details_json TEXT NOT NULL, '
                    'PRIMARY KEY (run_id, step))')
        cursor = con.execute('INSERT INTO runs(summary_json) VALUES (?)', (json.dumps(result["summary"]),))
        run_id = int(cursor.lastrowid)
        con.executemany('INSERT INTO steps(run_id, step, details_json) VALUES (?, ?, ?)',
                        ((run_id, s["step"], json.dumps(s)) for s in result["steps"]))
    return run_id


def export_json(database: str | Path, destination: str | Path, limit: int = 30):
    """Includes source status, uncertainty about un-audited errors, and cost accounting."""
    with closing(sqlite3.connect(database)) as con:
        row = con.execute("SELECT id, summary_json FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            raise ValueError("No simulations in database")
        run_id, raw = row
        steps = [json.loads(r[0]) for r in con.execute(
            "SELECT details_json FROM steps WHERE run_id = ? ORDER BY step LIMIT ?", (run_id, limit))]
    payload = {
        "run_id": run_id, "summary": json.loads(raw), "steps": steps,
        "definitions": {
            "precision": "Force RMSE in eV/angstrom compared with CP2K at the visited state; null without an audit",
            "selected_wall_seconds": "Measured MLFF and selected DFT time; excludes DFT validation audits",
            "audit_wall_seconds": "Additional DFT calculation time for evaluation/training, excluded from selected cost",
            "warning": "CP2K PBE and SPICE dataset DFT labels may use different electronic structure methods",
        },
    }
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return dest
