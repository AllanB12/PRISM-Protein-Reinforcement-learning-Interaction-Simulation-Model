"""Stand-in for the PRISM Orchestrator, to test the literature agent as a tool.

Mirrors the architecture diagram: the orchestrator routes a user question to the
Literature Review Agent (via its tool) and answers from the returned properties.
Replace with the real orchestrator once it exists.

  .venv\\Scripts\\python examples\\orchestrator_stub.py "What are the boiling point and density of ethanol?"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402
from langchain.agents import create_agent  # noqa: E402

from prism.literature import ORCHESTRATOR_TOOLS  # noqa: E402
from prism.literature.llm import make_llm  # noqa: E402

import json
import subprocess

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

from prism.llm.agent import SimulationChat
from prism.llm.data import SimulationStore
from prism.molecule_store import MoleculeStore
from prism.literature.agent import research_molecule

SYSTEM_PROMPT = """
You are the PRISM orchestrator.

Select exactly one tool based on the user's request.

- ask_llm: Answer questions about molecules, retrieve
  stored molecular properties, list stored molecules,
  and retrieve or explain existing simulations.

- get_molecule_properties: Research and store new
  molecular properties when explicitly requested.

- literature_review: Find and evaluate research papers.

- run_simulation: Create a new molecular simulation.

Requests about stored data must use ask_llm.
Do not perform new research unless requested or needed
by the selected component.

Pass the user's question to the selected component.
Only select a tool. Do not answer the question yourself.
Do not invent molecule identifiers or simulation parameters.
"""


def main() -> None:
    load_dotenv()
    
    root = Path(__file__).resolve().parents[1]

    rl_path = root / "PRISM_MACE_CP2K_DQN" / "PRISM"

    config = json.loads(
        (rl_path / "config.json").read_text()
    )

    simulation_db = (
        rl_path / config["output_dir"] / "simulations.sqlite"
    )

    molecules = MoleculeStore()
    simulations = SimulationStore(simulation_db)

    llm = make_llm()

    chat = SimulationChat(
        store=simulations,
        molecules=molecules,
        llm=llm
    )

    policy = "dqn:0.4"
    
    @tool
    def ask_llm(question: str) -> str:
        """Answer questions about molecules and existing simulations."""
        return chat.ask(question).text
    
    @tool
    def literature_review(molecule: str) -> str:
        """Find and evaluate research papers about a molecule."""
        return research_molecule(molecule)
      
    @tool
    def run_simulation(
        family: str,
        molecule: str,
        steps: int = 25
    ) -> str:
        """Run a new simulation using a molecule from
        the spice or mdcath dataset and trained models."""

        result = subprocess.run(
            [
                sys.executable,
                str(rl_path / "prism.py"),
                "--config", str(rl_path / "config.json"),
                "simulate",
                "--family", family,
                "--molecule", molecule,
                "--policy", policy,
                "--steps", str(steps)
            ],
            cwd=rl_path,
            capture_output=True,
            text=True,
            check=True
        )

        return result.stdout
    
    question = sys.argv[1] if len(sys.argv) > 1 else "What are the boiling point and density of ethanol?"
    
    tools = [
        ask_llm,
        literature_review,
        run_simulation,
        *ORCHESTRATOR_TOOLS
    ]

    tool_map = {
        t.name: t for t in tools
    }

    orchestrator = llm.bind_tools(tools)

    decision = orchestrator.invoke([
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(question)
    ])

    if len(decision.tool_calls) != 1:
        print("Please clarify your request.")
        return

    call = decision.tool_calls[0]
    
    print("Selected tool:", call["name"])
    print("Arguments:", call["args"])

    result = tool_map[call["name"]].invoke(
        call["args"]
    )

    if call["name"] == "ask_llm":
        print(result)
    else:
        print(chat.receive_result(question, result))


if __name__ == "__main__":
    main()
