"""Draws docs/demo_architecture.png: how a question flows through PRISM (for slides and the demo video).

  .venv\\Scripts\\python docs\\make_architecture_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

TEXT, TEXT_2, EDGE = "#1f1f1f", "#5c5c5c", "#8a8a8a"
BLUE, ORANGE, GREEN, GRAY = "#e8f1fc", "#fdeee6", "#e5f7f2", "#f2f2f2"


def box(ax, x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fill, edgecolor=EDGE, linewidth=1.2))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=12, fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.72, "\n".join(lines), ha="center", va="top", fontsize=9.5, color=TEXT_2,
            linespacing=1.45)


def arrow(ax, a, b, label="", both=False, at=None):
    """Arrow from a to b; the label sits at `at` (default: the middle)."""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>", mutation_scale=14,
                                 color=EDGE, linewidth=1.4, shrinkA=2, shrinkB=2))
    if label:
        x, y = at or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color=TEXT_2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def main():
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.text(0.2, 7.35, "PRISM: one question in, routed to the right component", fontsize=13, color=TEXT,
            fontweight="bold", va="top")

    box(ax, 4.4, 5.9, 3.2, 0.95, "User", ["asks a question in plain English"], GRAY)
    box(ax, 3.6, 4.2, 4.8, 1.25, "Orchestrator", ["local LLM (Qwen3 14B via Ollama)",
                                                  "picks one component per question"], GRAY)
    box(ax, 0.2, 1.95, 3.6, 1.7, "LLM front end", ["answers from the databases", "comparisons computed in code",
                                                    "every number checked against data"], BLUE)
    box(ax, 4.2, 1.95, 3.6, 1.7, "Literature Review Agent", ["PubChem, Europe PMC,", "Semantic Scholar, Google Scholar",
                                                             "grades paper quality"], GREEN)
    box(ax, 8.2, 1.95, 3.6, 1.7, "RL Simulation Agent", ["DQN picks MACE or CP2K DFT", "at every MD step",
                                                         "runs on the Wulver cluster"], ORANGE)
    box(ax, 0.6, 0.1, 4.2, 0.95, "Molecule property database", ["Chroma vector store"], GRAY)
    box(ax, 7.2, 0.1, 4.2, 0.95, "Simulation database", ["SQLite: runs and steps"], GRAY)

    arrow(ax, (6.0, 5.9), (6.0, 5.45), both=True)
    arrow(ax, (4.6, 4.2), (2.0, 3.65), "stored data, runs", at=(2.9, 4.05))
    arrow(ax, (6.0, 4.2), (6.0, 3.65), "papers, properties", at=(7.0, 3.93))
    arrow(ax, (7.4, 4.2), (10.0, 3.65), "new simulation", at=(9.1, 4.05))
    arrow(ax, (1.6, 1.95), (2.2, 1.05), "reads", both=True, at=(1.45, 1.5))
    arrow(ax, (3.4, 1.95), (8.4, 1.05), "reads", at=(7.3, 1.35))
    arrow(ax, (5.4, 1.95), (4.2, 1.05), "stores properties", at=(4.15, 1.45))
    arrow(ax, (10.0, 1.95), (9.8, 1.05), "writes runs", at=(10.6, 1.5))

    out = Path(__file__).with_name("demo_architecture.png")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("Wrote", out)


if __name__ == "__main__":
    main()
