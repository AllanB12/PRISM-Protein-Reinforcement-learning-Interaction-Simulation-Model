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
Simulation runs: a reinforcement-learning agent decides, at each molecular dynamics step, \
whether to use a cheap force model or a more accurate (but 20x more expensive) learned \
"high_proxy" model.
- method: "cheap" or "high_proxy" (the model chosen at that step).
- proxy_force_rmse_eV_per_A: error of the forces used at that step compared to the high_proxy \
model, in eV/Å. It is 0 when high_proxy was used. Lower is better.
- assumed_cost_units: 1 for a cheap step, 20 for a high_proxy step. Arbitrary units, not time.
- unsafe: the simulation broke down (atoms closer than 0.45 Å, coordinates beyond 100 Å, or \
non-finite values). A run stops at its first unsafe step.
- reward: what the RL agent optimises: lower error and lower cost are rewarded, unsafe steps \
are heavily penalised.
- high_proxy_fraction: share of steps that used the expensive model (0.25 = 25%).
If there are no runs for a molecule, say so and suggest running the RL simulation agent for it.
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
- Don't repeat the standard caveats about the proxy model; they are added automatically.
"""

CAVEAT = "Note: " + " ".join(SIMULATION_WARNINGS)
SIMULATION_TOOLS = {"list_simulation_runs", "get_simulation_run", "get_simulation_steps", "compare_simulation_runs"}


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
        def list_simulation_runs(molecule: str = "") -> str:
            """List simulation runs with their summary statistics, newest first.

            Args:
                molecule: Optional molecule name to filter by, e.g. "ethanol" or "md17/aspirin".
                    Leave empty to list every run.
            """
            runs = store.list_runs(molecule or None)
            return json.dumps({"runs": runs, "available_molecules": store.molecules()}, ensure_ascii=False)

        @tool
        def get_simulation_run(run_id: int) -> str:
            """Get one run's metadata (molecule, starting frame, source) and summary statistics."""
            return call(store.run_details, run_id)

        @tool
        def get_simulation_steps(run_id: int, start: int = 1, end: int = 0) -> str:
            """Get step-by-step records of a run: method, force error, cost, unsafe flag, reward.

            Args:
                run_id: The run to inspect.
                start: First step to return (steps are numbered from 1).
                end: Last step to return; 0 means up to the end (at most 50 steps per call).
            """
            return call(store.steps, run_id, start, end or None)

        @tool
        def compare_simulation_runs(run_ids: list[int]) -> str:
            """Compare the summary statistics of several runs side by side."""
            return call(store.compare, run_ids)

        tools += [list_simulation_runs, get_simulation_run, get_simulation_steps, compare_simulation_runs]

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
            #llm or make_llm(model, thinking=False),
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
