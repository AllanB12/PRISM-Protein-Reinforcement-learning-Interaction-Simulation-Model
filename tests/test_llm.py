import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from prism.llm import agent as agent_module
from prism.llm.agent import CAVEAT, SimulationChat, finalize, make_tools
from prism.llm.data import RunNotFound, SimulationStore, molecule_matches
from prism.llm.grounding import ungrounded_numbers

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


storage = load("prism_rl_storage", ROOT / "PRISM_MACE_CP2K_DQN" / "PRISM" / "storage.py")


def run(molecule, policy, n_steps, dft_steps=(), unsafe_at=None, **extra):
    """A run as engines.simulate returns it: a summary plus per-step records."""
    steps = [{"step": t, "action": "dft" if t in dft_steps else "mlff",
              "force_mse_eV2_A2": 0.0 if t in dft_steps else 0.04, "force_rmse_eV_A": 0.0 if t in dft_steps else 0.2,
              "reward": -0.1, "unsafe": t == unsafe_at, "mlff_seconds": 0.5, "selected_dft_seconds": 9.0 * (t in dft_steps),
              "audit_dft_seconds": 9.0 * (t not in dft_steps), "uncertainty_max_eV_A": 0.3, "coordinates_A": [[0, 0, 0]]}
             for t in range(n_steps)]
    summary = {"molecule": molecule, "policy": policy, "atoms": 9, "seed": 1, "steps": n_steps, "audited": True,
               "dft_selected": len(dft_steps), "force_rmse_eV_A": 0.2, "unstable": unsafe_at is not None,
               "selected_wall_seconds": 100.0, "audit_wall_seconds": 900.0, "reference": "CP2K DFT", **extra}
    return {"summary": summary, "steps": steps}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "runs.sqlite"
    storage.record(path, run("spice/spice-024b61c4fb82", "dqn:0.3", 60, dft_steps=range(15), case_id="M2"))
    storage.record(path, run("spice/spice-0452d27cef9d", "uncertainty:0.45", 22, unsafe_at=21, case_id="M7"))
    return path


def test_summary_adds_dft_fraction_and_hides_detail_fields(db):
    s = SimulationStore(db).summary(1)
    assert s["dft_fraction"] == 0.25 and s["policy"] == "dqn:0.3" and s["case_id"] == "M2"
    assert "seed" not in s and "reference" not in s
    assert SimulationStore(db).run_details(1)["summary"]["seed"] == 1   # details keep everything


def test_unstable_run(db):
    s = SimulationStore(db).summary(2)
    assert s["unstable"] and s["steps"] == 22


def test_molecule_name_matching():
    assert molecule_matches("md17/ethanol", "Ethanol")
    assert molecule_matches("md17/ethanol", "md17/ethanol")
    assert not molecule_matches("md17/ethanol", "methanol")
    assert molecule_matches("spice/spice-024b61c4fb82", "m2", case_id="M2")
    assert not molecule_matches("spice/spice-024b61c4fb82", "M2")


def test_list_runs_filters_by_molecule_and_policy_newest_first(db):
    store = SimulationStore(db)
    assert [r["run_id"] for r in store.list_runs()] == [2, 1]
    assert [r["run_id"] for r in store.list_runs("M2")] == [1]
    assert [r["run_id"] for r in store.list_runs("spice-0452d27cef9d")] == [2]
    assert [r["run_id"] for r in store.list_runs(policy="dqn")] == [1]
    assert [r["run_id"] for r in store.list_runs("M2", "uncertainty")] == []
    assert [r["run_id"] for r in store.list_runs(policy="dqn,uncertainty,regressor")] == [2, 1]
    assert [r["run_id"] for r in store.list_runs(policy="RL agent and supervised predictor")] == [1]
    assert store.molecules() == ["M2 = spice/spice-024b61c4fb82", "M7 = spice/spice-0452d27cef9d"]


def test_overview_summarises_when_too_many_runs(db, monkeypatch):
    store = SimulationStore(db)
    assert len(store.overview()["runs"]) == 2
    monkeypatch.setattr("prism.llm.data.MAX_RUNS_PER_CALL", 1)
    big = store.overview()
    assert big["total_runs"] == 2 and "runs" not in big and big["policies"] == ["dqn:0.3", "uncertainty:0.45"]


def test_steps_never_include_coordinates_and_are_capped(db, monkeypatch):
    store = SimulationStore(db)
    rows = store.steps(1)["steps"]
    assert rows and all("coordinates_A" not in r for r in rows)
    assert rows[0]["step"] == 0 and rows[0]["action"] == "dft" and rows[20]["action"] == "mlff"
    monkeypatch.setattr("prism.llm.data.MAX_STEPS_PER_CALL", 5)
    result = store.steps(1)
    assert len(result["steps"]) == 5 and "note" in result


def test_unknown_run(db):
    with pytest.raises(RunNotFound):
        SimulationStore(db).run_details(99)
    tool = {t.name: t for t in make_tools(SimulationStore(db))}["get_simulation_run"]
    assert "No simulation run with id 99" in json.loads(tool.invoke({"run_id": 99}))["error"]


def test_store_is_read_only(db):
    store = SimulationStore(db)
    with pytest.raises(sqlite3.OperationalError):
        with store._connect() as conn:
            conn.execute("DELETE FROM runs")


def test_missing_database_has_no_runs():
    store = SimulationStore("does-not-exist.sqlite")   # the front end can start before any simulation
    assert store.list_runs() == [] and store.molecules() == []
    with pytest.raises(RunNotFound):
        store.run_details(1)


@pytest.mark.parametrize("answer, ok", [
    ("The mean force error was 0.0086 eV/Å.", True),        # rounded from 0.00859
    ("60% of steps used the high_proxy model.", True),      # fraction 0.6
    ("It cost 372 units over 30 steps.", True),
    ("The mean force error was 0.05 eV/Å.", False),          # invented
    ("md17/ethanol ran for 30 steps.", True),                # "17" inside a name isn't checked
    ("1. Run 1 is ethanol.\n2. Run 2 is water.", True),      # list markers aren't checked
])
def test_grounding(answer, ok):
    sources = [json.dumps({"steps": 30, "mean_proxy_force_rmse_eV_per_A": 0.00859,
                           "high_proxy_fraction": 0.6, "total_assumed_cost_units": 372, "run_id": 2})]
    assert (ungrounded_numbers(answer, sources) == []) is ok


def test_finalize_adds_caveat_only_when_data_was_used():
    assert CAVEAT in finalize("Answer", True, [])
    assert CAVEAT not in finalize("Hello! Ask me about runs.", False, [])
    assert "Could not verify" in finalize("x", True, ["0.05"])


class FakeAgent:
    """Returns scripted final answers, each after one fake tool call."""

    def __init__(self, answers, tool_output, tool_name="get_simulation_run"):
        self.answers, self.tool_output, self.tool_name, self.calls = list(answers), tool_output, tool_name, []

    def invoke(self, state):
        self.calls.append(state["messages"])
        tool_msg = ToolMessage(self.tool_output, tool_call_id="1", name=self.tool_name)
        return {"messages": state["messages"] + [tool_msg, AIMessage(self.answers.pop(0))]}


def chat_with(db, agent):
    chat = SimulationChat.__new__(SimulationChat)
    chat.agent, chat.history, chat.evidence = agent, [], []
    return chat


def test_ungrounded_answer_is_rewritten_once(db):
    agent = FakeAgent(["Error was 0.05 eV/Å.", "Error was 0.0086 eV/Å."],
                      json.dumps({"mean_proxy_force_rmse_eV_per_A": 0.00859}))
    answer = chat_with(db, agent).ask("What was the error?")
    assert len(agent.calls) == 2 and "0.05" in agent.calls[1][-1].content
    assert answer.ungrounded == [] and answer.text.startswith("Error was 0.0086") and CAVEAT in answer.text


def test_still_ungrounded_answer_is_flagged(db):
    agent = FakeAgent(["Error was 0.05 eV/Å.", "Error was 0.07 eV/Å."], json.dumps({"x": 0.00859}))
    answer = chat_with(db, agent).ask("What was the error?")
    assert answer.ungrounded == ["0.07"] and "Could not verify" in answer.text


def test_history_keeps_only_questions_and_answers(db):
    agent = FakeAgent(["Run 1 had 30 steps.", "Yes."], json.dumps({"steps": 30, "run_id": 1}))
    chat = chat_with(db, agent)
    chat.ask("How long was run 1?")
    chat.ask("Was it safe?")
    assert [type(m).__name__ for m in agent.calls[1]] == ["HumanMessage", "AIMessage", "HumanMessage"]


def test_molecule_lookup_gets_no_simulation_caveat(db):
    agent = FakeAgent(["Ethanol boils at 78.24 °C."], json.dumps({"boiling_point": {"value": 78.24, "unit": "C"}}),
                      tool_name="get_molecule_properties")
    answer = chat_with(db, agent).ask("When does ethanol boil?")
    assert answer.ungrounded == [] and CAVEAT not in answer.text and not answer.used_simulation_data


class FakeMolecules:
    def __init__(self):
        self.records = {"ethanol": {"molecule": {"name": "ethanol", "smiles": "CCO"},
                                    "properties": {"density": {"value": 0.7893, "unit": "g/cm3"}}}}

    def names(self):
        return sorted(self.records)

    def get(self, name, properties=None):
        record = self.records.get(name.split("/", 1)[-1].lower())
        if record and properties:
            record = {**record, "properties": {p: v for p, v in record["properties"].items() if p in properties},
                      "not_available": [p for p in properties if p not in record["properties"]]}
        return record

    def research(self, name):
        self.records[name] = {"molecule": {"name": name, "smiles": "C"}, "properties": {}}
        return {**self.records[name], "stored": True}


def test_molecule_tools():
    tools = {t.name: t for t in make_tools(None, FakeMolecules())}
    assert set(tools) == {"list_stored_molecules", "get_molecule_properties", "research_molecule_properties"}
    found = json.loads(tools["get_molecule_properties"].invoke({"molecule": "md17/ethanol",
                                                                "properties": ["density", "viscosity"]}))
    assert found["found"] and found["properties"]["density"]["value"] == 0.7893
    assert found["not_available"] == ["viscosity"]
    missing = json.loads(tools["get_molecule_properties"].invoke({"molecule": "methane"}))
    assert not missing["found"] and "research_molecule_properties" in missing["hint"]
    assert json.loads(tools["research_molecule_properties"].invoke({"molecule": "methane"}))["stored"]


def test_tools_depend_on_available_data(db):
    assert {t.name for t in make_tools(SimulationStore(db))} == {
        "list_simulation_runs", "get_simulation_run", "get_simulation_steps", "compare_simulation_runs",
        "compare_rules_on_molecule"}
    with pytest.raises(ValueError):
        SimulationChat(None, None, llm=object())


def test_compare_rules_groups_by_budget_and_picks_the_winner(tmp_path):
    path = tmp_path / "runs.sqlite"
    mol = "spice/spice-0452d27cef9d"
    for policy, dft, err in (("always-mlff", (), 0.46), ("dqn:0.3", range(12), 0.25), ("uncertainty:0.45", range(10), 0.3),
                             ("regressor:0.49", (), 0.46), ("dqn:0.2", range(40), 0.2), ("uncertainty:0.31", range(40), 0.1)):
        r = run(mol, policy, 50, dft_steps=dft, case_id="M7")
        r["summary"]["force_rmse_eV_A"] = err
        storage.record(path, r)
    result = SimulationStore(path).compare_rules("m7")
    assert result["mace_only"]["force_rmse_eV_A"] == 0.46
    first, second = result["operating_points"]
    assert [r["policy"] for r in first["rules"]] == ["dqn:0.3", "uncertainty:0.45", "regressor:0.49"]
    assert first["most_accurate"] == ["RL agent"] and first["fewest_dft_calls"] == ["supervised predictor"]
    assert second["most_accurate"] == ["uncertainty threshold"]
    with pytest.raises(RunNotFound):
        SimulationStore(path).compare_rules("M99")
