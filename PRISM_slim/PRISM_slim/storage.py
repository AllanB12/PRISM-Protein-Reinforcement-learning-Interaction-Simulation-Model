"""SQLite output and LLM-safe JSON serialization. No scientific modeling here."""
import json
import sqlite3
from pathlib import Path


def store_run(db_path, metadata, steps):
    with sqlite3.connect(db_path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, metadata TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS steps (run_id INTEGER, step INTEGER, value TEXT, PRIMARY KEY(run_id, step))')
        cursor = db.execute('INSERT INTO runs(metadata) VALUES (?)', (json.dumps(metadata),))
        run_id = cursor.lastrowid
        db.executemany('INSERT INTO steps VALUES (?, ?, ?)', [
            (run_id, i, json.dumps(row)) for i, row in enumerate(steps)])
    return run_id


def export_run(db_path, run_id=None, destination='llm_export.json', include_coordinates=False):
    with sqlite3.connect(db_path) as db:
        if run_id is None:
            row = db.execute('SELECT id, metadata FROM runs ORDER BY id DESC LIMIT 1').fetchone()
        else:
            row = db.execute('SELECT id, metadata FROM runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            raise ValueError('No matching simulation run')
        run_id, metadata = row
        steps = [json.loads(r[0]) for r in db.execute(
            'SELECT value FROM steps WHERE run_id=? ORDER BY step', (run_id,))]
    summary = {
        'steps': len(steps),
        'high_proxy_fraction': sum(s['method'] == 'high_proxy' for s in steps) / len(steps),
        'total_assumed_cost_units': sum(s['assumed_cost_units'] for s in steps),
        'mean_proxy_force_rmse_eV_per_A': sum(s['proxy_force_rmse_eV_per_A'] for s in steps) / len(steps),
        'unsafe': any(s['unsafe'] for s in steps)}
    if not include_coordinates:
        steps = [{k: v for k, v in step.items() if k != 'coordinates_A'} for step in steps]
    report = {'run_id': run_id, 'metadata': json.loads(metadata), 'summary': summary,
              'steps': steps, 'warnings': [
                'High method is a learned proxy, NOT ab initio/DFT.',
                'Costs are arbitrary assumed units, not benchmarked computation time.',
                'Force errors compare to proxy, NOT to independent DFT reference.']}
    Path(destination).write_text(json.dumps(report, indent=2))
    return report
