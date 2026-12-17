"""Chat with PRISM's simulation results and molecule properties.

  python -m prism.llm                                         # interactive chat
  python -m prism.llm --ask "Compare the rules on molecule M2"
  python -m prism.llm --db other.sqlite                       # another simulation database
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    from prism.molecule_store import DEFAULT_PATH

    parser = argparse.ArgumentParser(description="Ask questions about PRISM simulation runs and molecules.")
    default_db = Path(__file__).resolve().parents[2] / "PRISM_MACE_CP2K_DQN" / "PRISM" / "outputs" / "simulations.sqlite"
    parser.add_argument("--db", type=Path, default=default_db,
                        help="Simulation database written by the RL agent (default: the one prism.py simulate writes)")
    parser.add_argument("--molecules", type=Path, default=DEFAULT_PATH,
                        help="Molecule property database folder (default: molecule_db)")
    parser.add_argument("--no-molecules", action="store_true", help="Don't use the molecule property database")
    parser.add_argument("--ask", help="Ask one question and exit")
    parser.add_argument("--model", help="Ollama model name (default: PRISM_MODEL or qwen3:14b)")
    args = parser.parse_args()

    from prism.literature.llm import DEFAULT_MODEL

    from .agent import SimulationChat
    from .data import SimulationStore

    store = SimulationStore(args.db)
    if not args.db.exists():
        print(f"No simulation database at {args.db} yet (simulation questions will find no runs). Load the "
              r"Wulver runs with: .venv\Scripts\python scripts\make_demo_db.py wulver_results\spice")
    molecules = None
    if not args.no_molecules:
        from prism.molecule_store import MoleculeStore

        molecules = MoleculeStore(args.molecules)
    if store is None and molecules is None:
        sys.exit("Nothing to chat about: no simulation database and molecules disabled.")
    chat = SimulationChat(store, molecules, model=args.model or DEFAULT_MODEL)

    if args.ask:
        print(chat.ask(args.ask).text)
        return

    print("PRISM chat")
    if store:
        print(f"  Simulation runs: {len(store.list_runs())} in {args.db} ({', '.join(store.molecules()) or 'none'})")
    if molecules:
        names = molecules.names()
        print(f"  Molecule properties: {len(names)} stored ({', '.join(names) or 'none yet; ask about any molecule'})")
    print('Ask e.g. "Summarize the latest run" or "What is the density of ethanol?". Type "exit" to quit.\n')
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in ("exit", "quit", "q"):
            break
        if question:
            print(f"\nprism> {chat.ask(question).text}\n")


if __name__ == "__main__":
    main()
