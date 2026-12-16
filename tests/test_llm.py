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


storage = load("prism_slim_storage", ROOT / "PRISM_MD17_MD22_Water_CUDA" / "PRISM_slim" / "storage.py")
samples = load("make_sample_runs", ROOT / "scripts" / "make_sample_runs.py")


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "runs.sqlite"
    storage.store_run(path, {"molecule": "md17/ethanol", "frame": 0}, samples.synthetic_steps(seed=1, n_atoms=9))
    storage.store_run(path, {"molecule": "water/water", "frame": 0},
                      samples.synthetic_steps(seed=4, n_atoms=3, unsafe_at=22))
    return path


def test_summary_matches_storage_export_run(db, tmp_path):
    store = SimulationStore(db)
    for run_id in (1, 2):
        reference = storage.export_run(db, run_id, tmp_path / "export.json")["summary"]
        ours = store.summary(run_id)
        for key, value in reference.items():
            assert ours[key] == pytest.approx(value, abs=1e-6), key


def test_extra_statistics(db):
    s = SimulationStore(db).summary(2)
    assert s["unsafe"] and s["first_unsafe_step"] == 22 and s["steps"] == 22


def test_molecule_name_matching():
    assert molecule_matches("md17/ethanol", "Ethanol")
    assert molecule_matches("md17/ethanol", "md17/ethanol")
    assert not molecule_matches("md17/ethanol", "methanol")


def test_list_runs_filters_by_molecule_newest_first(db):
    store = SimulationStore(db)
    assert [r["run_id"] for r in store.list_runs()] == [2, 1]
    assert [r["run_id"] for r in store.list_runs("ethanol")] == [1]


def test_steps_never_include_coordinates_and_are_capped(db, monkeypatch):
    store = SimulationStore(db)
    rows = store.steps(1)["steps"]
    assert rows and all("coordinates_A" not in r for r in rows)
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


def test_missing_database():
    with pytest.raises(FileNotFoundError):
        SimulationStore("does-not-exist.sqlite")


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
        "list_simulation_runs", "get_simulation_run", "get_simulation_steps", "compare_simulation_runs"}
    with pytest.raises(ValueError):
        SimulationChat(None, None, llm=object())
