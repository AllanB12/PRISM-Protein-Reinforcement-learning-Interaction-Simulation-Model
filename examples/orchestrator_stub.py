"""PRISM Orchestrator: routes a user's question to the right PRISM component.

Mirrors the architecture diagram. The orchestrator model picks exactly one component, the
component does the work, and the answer comes back in plain language:
  ask_llm                  stored molecule properties and existing simulation runs (LLM front end)
  get_molecule_properties  literature-based property lookup (Literature Review Agent)
  literature_review        find and grade research papers (Literature Review Agent)
  run_simulation           start a new MACE/CP2K simulation driven by the RL agent

  .venv\\Scripts\\python examples\\orchestrator_stub.py "What are the boiling point and density of ethanol?"
  .venv\\Scripts\\python examples\\orchestrator_stub.py --chat        (ask several questions in a row)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from prism.literature import ORCHESTRATOR_TOOLS  # noqa: E402
from prism.literature.agent import research_molecule  # noqa: E402
from prism.literature.llm import DEFAULT_MODEL, make_llm  # noqa: E402
from prism.llm.agent import SimulationChat  # noqa: E402
from prism.llm.data import SimulationStore  # noqa: E402
from prism.molecule_store import MoleculeStore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RL_PATH = ROOT / "PRISM_MACE_CP2K_DQN" / "PRISM"
SIMULATION_POLICY = "dqn:0.4"
RL_PACKAGES = ("torch", "mace", "ase")

SYSTEM_PROMPT = """
You are the PRISM orchestrator.

Select exactly one tool based on the user's request.

- ask_llm: Answer questions about molecules (including their physical properties: it looks up
  stored values and researches missing molecules quickly), list stored molecules, and retrieve,
  compare or explain existing simulation runs (molecules M1-M19, decision rules such as the RL
  agent, the uncertainty threshold and the supervised predictor).

- get_molecule_properties: Research molecular properties from the published literature, only
  when the user explicitly asks for a literature-based lookup.

- literature_review: Find and evaluate research papers.

- run_simulation: Create a new molecular simulation.

Requests about stored data must use ask_llm. Follow-up questions about an earlier answer go to
the same tool as before. Do not perform new research unless requested.

Pass the user's question to the selected component.
Only select a tool. Do not answer the question yourself.
Do not invent molecule identifiers or simulation parameters.
"""


@dataclass
class Routed:
    tool: str
    args: dict
    answer: str
    seconds: float


def rl_stack_missing() -> list[str]:
    return [p for p in RL_PACKAGES if importlib.util.find_spec(p) is None]


class Orchestrator:
    def __init__(self, model: str = DEFAULT_MODEL):
        config = json.loads((RL_PATH / "config.json").read_text())
        self.molecules = MoleculeStore()
        self.simulations = SimulationStore(RL_PATH / config["output_dir"] / "simulations.sqlite")
        self.llm = make_llm(model)
        self.chat = SimulationChat(store=self.simulations, molecules=self.molecules, llm=self.llm)
        self.history: list = []   # earlier questions and the tool each went to, for follow-ups
        chat = self.chat

        @tool
        def ask_llm(question: str) -> str:
            """Answer questions about molecules and existing simulations."""
            return chat.ask(question).text

        @tool
        def literature_review(molecule: str) -> str:
            """Find and evaluate research papers about a molecule."""
            return research_molecule(molecule)

        @tool
        def run_simulation(family: str, molecule: str, steps: int = 25) -> str:
            """Run a new simulation using a molecule from the spice or mdcath dataset and trained models."""
            missing = rl_stack_missing()
            if missing:
                return ("New simulations can't run on this computer: the simulation stack "
                        f"({', '.join(missing)}) and the trained MACE and RL models are only installed "
                        "on the Wulver cluster. Existing simulation runs can still be explored.")
            try:
                result = subprocess.run(
                    [sys.executable, str(RL_PATH / "prism.py"), "--config", str(RL_PATH / "config.json"),
                     "simulate", "--family", family, "--molecule", molecule,
                     "--policy", SIMULATION_POLICY, "--steps", str(steps)],
                    cwd=RL_PATH, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as exc:
                return "The simulation failed: " + (exc.stderr or exc.stdout or "")[-1500:]
            return result.stdout

        self.tools = {t.name: t for t in (ask_llm, literature_review, run_simulation, *ORCHESTRATOR_TOOLS)}
        self.router = self.llm.bind_tools(list(self.tools.values()))

    def route(self, question: str) -> tuple[str, dict] | None:
        decision = self.router.invoke([SystemMessage(SYSTEM_PROMPT), *self.history[-4:], HumanMessage(question)])
        if not decision.tool_calls:
            return "ask_llm", {"question": question}   # no pick: the front end answers general questions
        if len(decision.tool_calls) != 1:
            return None
        name, args = decision.tool_calls[0]["name"], decision.tool_calls[0]["args"]
        # A literature lookup takes minutes; a molecule that is already stored is answered from the store.
        if name == "get_molecule_properties" and args.get("molecule") and self.molecules.get(args["molecule"]) is not None:
            name, args = "ask_llm", {"question": question}
        return name, args

    def ask(self, question: str) -> Routed:
        start = time.perf_counter()
        routed = self.route(question)
        if routed is None:
            return Routed("none", {}, "Please clarify your request.", time.perf_counter() - start)
        return self.run(question, *routed, start=start)

    def run(self, question: str, name: str, args: dict, start: float | None = None) -> Routed:
        """Run the component that route() picked (split from ask() so a UI can show the pick first)."""
        start = time.perf_counter() if start is None else start
        result = self.tools[name].invoke(args)
        answer = result if name == "ask_llm" else self.chat.receive_result(question, result)
        self.history += [HumanMessage(question), AIMessage(f"(routed to {name})")]
        return Routed(name, args, answer, time.perf_counter() - start)


def show(routed: Routed) -> None:
    print("Selected tool:", routed.tool)
    print("Arguments:", routed.args)
    print(routed.answer)
    print(f"({routed.seconds:.0f} s)")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--chat", action="store_true", help="keep asking questions until you type 'exit'")
    args = ap.parse_args()
    orchestrator = Orchestrator()
    if not args.chat:
        show(orchestrator.ask(" ".join(args.question) or "What are the boiling point and density of ethanol?"))
        return
    print("PRISM orchestrator. Ask about molecules, papers or simulation runs; type 'exit' to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit"):
            break
        if question:
            show(orchestrator.ask(question))


if __name__ == "__main__":
    main()
