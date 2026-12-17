"""Scripted PRISM demo for recording a video: asks the orchestrator a fixed list of questions.

Press Enter to show each question (it is typed out on screen), then PRISM routes it to a
component and answers. You control the pace; nothing scrolls past before you're ready.

  .venv\\Scripts\\python examples\\demo.py --warm     once, before recording: loads the model, fills caches
  .venv\\Scripts\\python examples\\demo.py            the recorded demo
  .venv\\Scripts\\python examples\\demo.py --list     show the questions
  .venv\\Scripts\\python examples\\demo.py --auto     no pauses (rehearsal)

Needs Ollama running and the simulation database (scripts/make_demo_db.py). See docs/demo_video.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

QUESTIONS = [
    # (what the scene shows, the question)
    ("Stored molecule properties", "What are the boiling point and density of ethanol?"),
    ("What simulation data PRISM holds", "What simulation runs do you have?"),
    ("RL agent vs on-the-fly rule vs supervised predictor",
     "Compare how the RL agent, the uncertainty threshold and the supervised predictor did on molecule M2."),
    ("Follow-up: explaining a result", "Why might the uncertainty threshold have missed it?"),
    ("An honest counter-example", "Did the uncertainty rule or the RL agent do better on M7?"),
    ("Literature Review Agent", "Find research papers about caffeine."),
    ("Starting a new simulation", "Run a new simulation of the spice molecule spice-024b61c4fb82 for 50 steps."),
]

COMPONENTS = {
    "ask_llm": "LLM front end (molecule + simulation databases)",
    "literature_review": "Literature Review Agent (paper search and grading)",
    "get_molecule_properties": "Literature Review Agent (property extraction)",
    "search_molecule_literature": "Literature Review Agent (paper search)",
    "run_simulation": "RL Simulation Agent (MACE / CP2K)",
    "none": "no component",
}

BOLD, DIM, CYAN, GREEN, RESET = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[0m"


def style(text: str, *codes: str) -> str:
    return text if os.getenv("NO_COLOR") else "".join(codes) + text + RESET


def typed(text: str, delay: float) -> None:
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()


def banner() -> None:
    line = "=" * 72
    print(style(line, CYAN))
    print(style("  PRISM - Protein Reinforcement-learning Interaction Simulation Model", BOLD))
    print("  One question in; the orchestrator routes it to the right component:")
    print("    LLM front end | Literature Review Agent | RL Simulation Agent")
    print(style(line, CYAN))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", action="store_true", help="don't wait for Enter between questions")
    ap.add_argument("--warm", action="store_true", help="run every question once without display, before recording")
    ap.add_argument("--list", action="store_true", help="print the questions and exit")
    ap.add_argument("--only", type=int, nargs="+", metavar="N", help="ask only these questions (1-based)")
    ap.add_argument("--typing", type=float, default=0.03, help="seconds per typed character (0 = instant)")
    ap.add_argument("--then-chat", action="store_true", help="after the script, take live questions")
    args = ap.parse_args()

    chosen = [QUESTIONS[i - 1] for i in args.only] if args.only else QUESTIONS
    if args.list:
        for i, (scene, q) in enumerate(QUESTIONS, 1):
            print(f"{i}. [{scene}] {q}")
        return

    from dotenv import load_dotenv
    from orchestrator_stub import Orchestrator

    load_dotenv()
    print(style("Loading PRISM...", DIM), flush=True)
    orchestrator = Orchestrator()

    if args.warm:
        for i, (_, q) in enumerate(chosen, 1):
            start = time.perf_counter()
            routed = orchestrator.ask(q)
            print(f"{i}/{len(chosen)} {routed.tool:<26} {time.perf_counter() - start:5.0f} s  {q}")
        print("Warm-up done. Start recording and run the demo without --warm.")
        return

    os.system("cls" if os.name == "nt" else "clear")
    banner()
    for i, (scene, question) in enumerate(chosen, 1):
        if not args.auto:
            input(style(f"\n[{i}/{len(chosen)} {scene}]  press Enter...", DIM))
        print(style("\nYou: ", BOLD, GREEN), end="")
        typed(question, args.typing)
        print(style("  PRISM is choosing a component...", DIM), flush=True)
        routed = orchestrator.ask(question)
        print(style(f"  -> {COMPONENTS.get(routed.tool, routed.tool)}", CYAN))
        print(style("\nPRISM: ", BOLD, CYAN) + routed.answer)
        print(style(f"  ({routed.seconds:.0f} s)", DIM))

    if args.then_chat:
        while True:
            try:
                question = input(style("\nYou: ", BOLD, GREEN)).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("exit", "quit", ""):
                break
            routed = orchestrator.ask(question)
            print(style(f"  -> {COMPONENTS.get(routed.tool, routed.tool)}", CYAN))
            print(style("\nPRISM: ", BOLD, CYAN) + routed.answer)
    print(style("\nEnd of demo.", DIM))


if __name__ == "__main__":
    main()
