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

SYSTEM_PROMPT = """\
You are the PRISM orchestrator. For questions about a molecule's physical properties, call \
get_molecule_properties and answer only from what it returns, giving values with units. If a \
property is missing from the result, say the literature search did not find it."""


def main() -> None:
    load_dotenv()
    question = sys.argv[1] if len(sys.argv) > 1 else "What are the boiling point and density of ethanol?"
    orchestrator = create_agent(make_llm(), tools=ORCHESTRATOR_TOOLS, system_prompt=SYSTEM_PROMPT)
    result = orchestrator.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
