import importlib.util
import json
from pathlib import Path

import pytest

from prism.llm.data import SimulationStore

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_demo_db", ROOT / "scripts" / "make_demo_db.py")
make_demo_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_demo_db)


def summary(policy, molecule, **extra):
    return {"molecule": molecule, "policy": policy, "steps": 4, "dft_selected": 1, "force_rmse_eV_A": 0.1,
            "unstable": False, **extra}


def test_builds_labelled_database_with_steps(tmp_path, monkeypatch):
    results, runs = tmp_path / "spice", tmp_path / "spice" / "runs"
    runs.mkdir(parents=True)
    a, b = "spice/spice-aaa", "spice/spice-bbb"
    # Two batches, each with its own always-DFT reference: the first copy is kept.
    (results / "evaluation_s000of002.json").write_text(json.dumps(
        [summary("always-dft", a, positions_rmse_vs_dft_A=0.0), summary("dqn:0.3", a, positions_rmse_vs_dft_A=0.05)]))
    (results / "evaluation_regressor_s001of002.json").write_text(json.dumps(
        [summary("always-dft", a, positions_rmse_vs_dft_A=0.0), summary("regressor:0.5", b)]))
    steps = [{"step": t, "action": "dft" if t == 0 else "mlff", "force_rmse_eV_A": 0.1} for t in range(4)]
    make_demo_db.load_storage().record(runs / "eval_s000of002.sqlite", {"summary": summary("dqn:0.3", a), "steps": steps})
    cases = tmp_path / "molecule_cases.csv"
    cases.write_text("id,spice_molecule\nM1,spice-bbb\nM2,spice-aaa\n", encoding="utf-8")

    out = tmp_path / "simulations.sqlite"
    argv = ["make_demo_db.py", str(results), "--runs", str(runs), "--cases", str(cases), "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    make_demo_db.main()

    store = SimulationStore(out)
    assert [r["policy"] for r in store.list_runs()] == ["dqn:0.3", "always-dft", "regressor:0.5"]  # newest first
    rl = store.list_runs("M2", "dqn")[0]
    assert rl["positions_rmse_vs_dft_A"] == 0.05 and rl["case_id"] == "M2"   # JSON summary merged in
    assert [s["action"] for s in store.steps(rl["run_id"])["steps"]] == ["dft", "mlff", "mlff", "mlff"]

    with pytest.raises(SystemExit):   # never overwrites without --replace
        make_demo_db.main()
