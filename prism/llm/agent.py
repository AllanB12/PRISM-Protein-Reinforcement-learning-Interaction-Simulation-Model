"""The LLM front end: a chat agent that answers questions about simulation runs and molecules.

It reads the Simulation Database and the molecule property database (Vector DB) through
read-only tools, can ask the Literature Review Agent about molecules that aren't stored yet,
and explains results in plain language. Two safeguards are enforced by code rather than
trusted to the model:
  * every number in an answer must come from the data (one rewrite is requested if not)
  * whenever simulation data is used, the simulation caveats are attached to the answer
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from prism.literature.llm import DEFAULT_MODEL, make_llm
from prism.literature.schema import ALL_PROPERTIES

from .data import SIMULATION_WARNINGS, RunNotFound, SimulationStore
from .grounding import ungrounded_numbers

SIMULATION_PROMPT = """\
Simulation runs: molecular dynamics of small molecules. At every step a decision rule (the \
"policy") chooses which forces to use: MACE, a fast machine-learned force field, or CP2K DFT, \
which is accurate but about 13-16 times slower per step. Every step was also checked against \
CP2K, so the error of the forces used is known.
Policies:
- "always-dft": DFT at every step (the reference). "always-mlff": MACE only.
- "dqn:<lambda>": the reinforcement-learning agent. Larger lambda makes DFT count as more \
expensive, so the agent uses it less.
- "uncertainty:<t>": calls DFT when the disagreement of the three MACE models exceeds t eV/Å. \
This is the rule used by on-the-fly learning methods such as FLARE.
- "regressor:<t>": a supervised network that predicts MACE's error; calls DFT above t eV/Å.
Run summary fields:
- case_id: M1-M19 label used in the paper (M1 = the molecule where MACE is least accurate).
- dft_selected / dft_fraction: steps that used DFT, and their share (0.25 = 25%).
- force_rmse_eV_A: error of the forces used compared with CP2K, in eV/Å (0 on DFT steps). \
Lower is better.
- positions_rmse_vs_dft_A: how far the atoms drifted from the always-DFT run, in Å (if present).
- selected_wall_seconds: compute time of the forces actually used. audit_wall_seconds: extra \
DFT time spent only to check accuracy; it is not part of the method's cost.
- unstable: whether the simulation broke down.
Step fields: action ("mlff" or "dft"), force_rmse_eV_A, uncertainty_max_eV_A (MACE ensemble \
disagreement), reward, unsafe, timings.
To compare rules on a molecule, use compare_rules_on_molecule. Give its "overall" line, then each operating point's "in_words" sentence as written (you may add a table of the numbers). Do not write your own comparisons of which rule was better or worse: the sentences are computed from the data. To find molecules where one rule beat another, check molecules one at a time with that tool.
If there are no runs for a molecule, say so.
"""

MOLECULE_PROMPT = """\
Molecule properties (boiling point, density, viscosity...) come from the Literature Review \
Agent, which takes measured values from PubChem and research papers. Values are in standard \
units: temperatures in °C, density in g/cm3, pressure in kPa or MPa, viscosity in mPa*s.
Property names: {properties}.
If a molecule isn't stored, call research_molecule_properties to look it up (about 10 seconds), \
then answer. If a property isn't available, say so; never estimate it.
"""

RULES = """\
Always look up the data with the tools before answering. Never answer from memory.
Rules:
- Use only numbers that appear in tool results. Round sensibly and always give units.
- If the data doesn't answer the question, say so.
- Keep answers short and clear for someone who isn't an expert. Use a small table to compare.
- Don't repeat the standard caveats about the simulations; they are added automatically.
"""

CAVEAT = "Note: " + " ".join(SIMULATION_WARNINGS)
SIMULATION_TOOLS = {"list_simulation_runs", "get_simulation_run", "get_simulation_steps", "compare_simulation_runs",
                    "compare_rules_on_molecule"}


@dataclass
class Answer:
    text: str
    used_simulation_data: bool
    ungrounded: list[str] = field(default_factory=list)  # numbers still unverified after one rewrite


def system_prompt(simulations: bool, molecules: bool) -> str:
    parts = ["You are the front end of PRISM, a molecular simulation project. You help users explore "
             "its data in plain language.\n"]
    if simulations:
        parts.append(SIMULATION_PROMPT)
    if molecules:
        parts.append(MOLECULE_PROMPT.format(properties=", ".join(ALL_PROPERTIES)))
    parts.append(RULES)
    return "\n".join(parts)


def make_tools(store: SimulationStore | None, molecules=None) -> list:
    tools = []

    if store is not None:
        def call(fn, *args):
            try:
                return json.dumps(fn(*args), ensure_ascii=False)
            except RunNotFound as e:
                return json.dumps({"error": str(e), "available_molecules": store.molecules()})

        @tool
        def list_simulation_runs(molecule: str = "", policy: str = "") -> str:
            """List simulation runs with their summary statistics, newest first.

            Args:
                molecule: Optional molecule to filter by: a paper label like "M2", or a SPICE id
                    like "spice-024b61c4fb82". Leave empty to list every run.
                policy: Optional decision rule to filter by: a family ("dqn", "uncertainty",
                    "regressor", "always-dft", "always-mlff") or an exact policy like "dqn:0.3".
            """
            return json.dumps(store.overview(molecule or None, policy or None), ensure_ascii=False)

        @tool
        def get_simulation_run(run_id: int) -> str:
            """Get one run's summary: molecule, policy, DFT use, force error, timing and stability."""
            return call(store.run_details, run_id)

        @tool
        def get_simulation_steps(run_id: int, start: int = 0, end: int = 0) -> str:
            """Get step-by-step records of a run: action (mlff or dft), force error, MACE uncertainty, reward.

            Args:
                run_id: The run to inspect.
                start: First step to return (steps are numbered from 0).
                end: Last step to return; 0 means up to the end (at most 50 steps per call).
            """
            return call(store.steps, run_id, start, end or None)

        @tool
        def compare_simulation_runs(run_ids: list[int]) -> str:
            """Compare the summary statistics of several runs side by side."""
            return call(store.compare, run_ids)

        @tool
        def compare_rules_on_molecule(molecule: str) -> str:
            """Compare the decision rules (RL agent, uncertainty threshold, supervised predictor) on one
            molecule, grouped by similar DFT budget, with the most accurate rule already worked out.
            Use this for any question about which rule did better on a molecule.

            Args:
                molecule: A paper label like "M2", or a SPICE id like "spice-024b61c4fb82".
            """
            return call(store.compare_rules, molecule)

        tools += [list_simulation_runs, get_simulation_run, get_simulation_steps, compare_simulation_runs,
                  compare_rules_on_molecule]

    if molecules is not None:
        @tool
        def list_stored_molecules() -> str:
            """List the molecules whose properties are already stored."""
            return json.dumps({"molecules": molecules.names()})

        @tool
        def get_molecule_properties(molecule: str, properties: list[str] | None = None) -> str:
            """Get a molecule's stored physical properties (values with units) and SMILES.

            Args:
                molecule: Molecule name, e.g. "ethanol" (a prefix like "md17/" is ignored).
                properties: Optional list of property names to return, e.g. ["density", "boiling_point"].
                    Leave empty for all stored properties.
            """
            record = molecules.get(molecule, properties or None)
            if record is None:
                return json.dumps({"found": False, "molecule": molecule,
                                   "hint": "Not stored yet. Call research_molecule_properties to look it up."})
            return json.dumps({"found": True, **record}, ensure_ascii=False)

        @tool
        def research_molecule_properties(molecule: str) -> str:
            """Look up a molecule that isn't stored yet (PubChem via the Literature Review Agent, ~10 s) and store it.

            Args:
                molecule: Molecule name, e.g. "toluene".
            """
            return json.dumps(molecules.research(molecule), ensure_ascii=False)

        tools += [list_stored_molecules, get_molecule_properties, research_molecule_properties]

    return tools


class SimulationChat:
    """A multi-turn conversation about simulation runs and molecule properties."""

    def __init__(self, store: SimulationStore | None = None, molecules=None,
                 model: str = DEFAULT_MODEL, llm: BaseChatModel | None = None):
        if store is None and molecules is None:
            raise ValueError("Give a simulation database, a molecule database, or both")
        self.llm = llm or make_llm(model, thinking=False)
        self.agent = create_agent(
            self.llm,
            tools=make_tools(store, molecules),
            system_prompt=system_prompt(store is not None, molecules is not None),
        )
        # Only questions and final answers are kept between turns (not raw tool output),
        # so long conversations stay inside the local model's context window.
        self.history: list = []
        self.evidence: list[str] = []  # every tool result and user message so far, for grounding

    def ask(self, question: str) -> Answer:
        self.evidence.append(question)
        messages = self.history + [HumanMessage(question)]
        result = self.agent.invoke({"messages": messages})
        text, tool_msgs = self._read(result, len(messages))

        problems = ungrounded_numbers(text, self.evidence + [m.content for m in tool_msgs])
        if problems:
            # One rewrite: point out the unverifiable numbers and ask for an answer from the data.
            retry = result["messages"] + [HumanMessage(
                "Some numbers in your answer don't appear in the tool results: "
                f"{', '.join(problems)}. Rewrite the answer using only numbers from the tool results "
                "(look the data up again if needed)."
            )]
            result = self.agent.invoke({"messages": retry})
            text, more = self._read(result, len(retry))
            tool_msgs += more
            problems = ungrounded_numbers(text, self.evidence + [m.content for m in tool_msgs])

        self.evidence += [m.content for m in tool_msgs]
        used_simulation = any(m.name in SIMULATION_TOOLS for m in tool_msgs)
        self.history += [HumanMessage(question), AIMessage(text)]
        return Answer(finalize(text, used_simulation, problems), used_simulation, problems)

    @staticmethod
    def _read(result: dict, n_before: int) -> tuple[str, list[ToolMessage]]:
        new = result["messages"][n_before:]
        return result["messages"][-1].text, [m for m in new if isinstance(m, ToolMessage)]
    
    def receive_result(self, question, result):
        return self.llm.invoke([
            HumanMessage(
                f"Answer the user's question using the "
                f"following component result.\n"
                f"Question: {question}\n"
                f"Result: {result}"
            )
        ]).text


def finalize(text: str, used_simulation_data: bool, ungrounded: list[str]) -> str:
    """Attach the caveats and any grounding warning to the answer shown to the user."""
    parts = [text.strip()]
    if ungrounded:
        parts.append(f"⚠ Could not verify these numbers against the data: {', '.join(ungrounded)}")
    if used_simulation_data:
        parts.append(CAVEAT)
    return "\n\n".join(parts)
