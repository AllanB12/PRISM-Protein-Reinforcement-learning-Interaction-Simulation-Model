"""Benchmark figures and tables for the paper and the presentation.

Reads what the Wulver jobs write under outputs/spice/ (replay_eval.json, evaluation*.json,
mace_benchmark_m*.json, cp2k_benchmark.json); every input is optional, so it can run as soon
as the first results exist. Writes PNGs (white background, for slides and the paper) plus
CSV and Markdown tables with the same numbers.

  python analysis/make_figures.py outputs/spice --out figures
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette, fixed slot order (validated: CVD and normal-vision separation
# pass; three slots are below 3:1 on white, so every line is also direct-labelled, has its own
# marker shape, and the numbers ship as tables).
LABEL_AT = {"uncertainty": 0.62, "regressor": 0.12, "random": 0.75, "oracle": 0.88}  # stagger direct labels
METHODS = {   # family -> (label, color, marker); color None = tables only (keeps plots to 4 series)
    "dqn": ("RL agent (DQN)", "#257de0", "o"),
    "uncertainty": ("Uncertainty threshold (on-the-fly)", "#f47230", "s"),
    "regressor": ("Supervised error predictor", "#00b894", "^"),
    "random": ("Random", "#f2a600", "D"),
    "threshold": ("Force threshold", None, None),
}
REFERENCE_GRAY = "#8a8a8a"
TEXT, TEXT_2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def curve(rows, family, key, ends=True):
    """Points of one decision-rule family sorted by DFT fraction; with ends, it starts at the
    always-MACE point and finishes at always-DFT, which every threshold rule reaches."""
    pts = [(r["dft_fraction"], r[key]) for r in rows if r["family"] == family]
    if pts and ends:
        pts += [(r["dft_fraction"], r[key]) for r in rows if r["policy"] in ("always-mlff", "always-dft")]
    return np.array(sorted(pts)) if pts else np.empty((0, 2))


def label_point(pts, target):
    return pts[np.argmin(np.abs(pts[:, 0] - target))]


def best_within(rows, family, key, budget):
    """Lowest error any setting of this rule reaches while using at most `budget` DFT.
    A step function, not interpolation: only operating points that were actually run."""
    vals = [r[key] for r in rows if r["family"] in (family, "always-mlff") and r["dft_fraction"] <= budget + 1e-9]
    return min(vals) if vals else None


def pareto_figure(rows, key, ylabel, title, out: Path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    mlff = next((r for r in rows if r["policy"] == "always-mlff"), None)
    oracle = curve(rows, "oracle", key)
    if len(oracle):
        ax.plot(oracle[:, 0] * 100, oracle[:, 1], color=REFERENCE_GRAY, lw=1.5, ls="--", zorder=1,
                label="Oracle (knows true error)")
        x, y = label_point(oracle, LABEL_AT["oracle"])
        ax.annotate("Oracle", (x * 100, y), xytext=(-8, -14), textcoords="offset points",
                    color=TEXT_2, fontsize=9, ha="right")
    for family, (label, color, marker) in METHODS.items():
        pts = curve(rows, family, key)
        if not len(pts) or color is None:
            continue
        style = dict(color=color, marker=marker, ms=6, mec="white", mew=1.2, zorder=3, label=label)
        if family == "dqn":   # separate agents (one per cost weight): points, not a fitted line
            pts = curve(rows, family, key, ends=False)
            style["ms"] = 8
            ax.plot(pts[:, 0] * 100, pts[:, 1], lw=0, **style)
            ci_key = {"force_rmse_used_eV_A": "force_rmse_ci95", "bad_step_fraction": "bad_step_ci95"}[key]
            for r in rows:   # 95% bootstrap interval over held-out trajectories
                if r["family"] == "dqn" and ci_key in r and 0.0 < r["dft_fraction"] < 1.0:
                    lo, hi = r[ci_key]
                    ax.plot([r["dft_fraction"] * 100] * 2, [lo, hi], color=color, lw=1.5, zorder=2)
            ymax = max(r[key] for r in rows) or 1.0
            last = None
            for r in sorted((r for r in rows if r["family"] == "dqn"), key=lambda r: r["dft_fraction"]):
                x, y = r["dft_fraction"] * 100, r[key]
                if r["dft_fraction"] in (0.0, 1.0):
                    continue   # same point as always-MACE / always-DFT; the table names them
                if last and abs(x - last[0]) < 5 and abs(y - last[1]) < 0.05 * ymax:
                    continue   # would overlap the previous label; the table has every value
                w = r["policy"].split(":", 1)[1] if ":" in r["policy"] else ""
                ax.annotate(f"λ={w}", (x, y), xytext=(6, 5), textcoords="offset points", fontsize=8, color=TEXT)
                last = (x, y)
        else:
            ax.plot(pts[:, 0] * 100, pts[:, 1], lw=2, **style)
            x, y = label_point(pts, LABEL_AT[family])
            below = family in ("uncertainty", "regressor")   # above them sit the RL agents' labels
            ax.annotate(label.split(" (")[0], (x * 100, y), xytext=(8, -16) if below else (6, 6),
                        textcoords="offset points", fontsize=9, color=TEXT)
    if mlff:
        ax.plot([0], [mlff[key]], marker="o", ms=8, color=REFERENCE_GRAY, mec="white", mew=1.2, zorder=4)
        ax.annotate("always MACE", (0, mlff[key]), xytext=(8, -14), textcoords="offset points",
                    fontsize=8, color=TEXT_2)
    ax.set_xlabel("DFT calls (% of MD steps)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-2, 102)
    ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def budget_table(rows, key):
    table = []
    for b in BUDGETS:
        row = {"dft_budget_percent": int(round(b * 100))}
        for family, (label, *_rest) in METHODS.items():
            v = best_within(rows, family, key, b)
            row[label] = None if v is None else round(v, 4)
        v = best_within(rows, "oracle", key, b)
        row["Oracle (upper bound)"] = None if v is None else round(v, 4)
        table.append(row)
    return table


def pretty(policy: str) -> str:
    kind, _, value = policy.partition(":")
    names = {"always-dft": "always DFT", "always-mlff": "always MACE", "random": "Random",
             "threshold": "Force threshold", "uncertainty": "Uncertainty threshold", "dqn": "RL agent"}
    if kind == "dqn":
        return f"RL agent (λ={value})" if value else "RL agent"
    return f"{names.get(kind, kind)} ({value})" if value else names.get(kind, kind)


def closed_loop(folder: Path, figs: Path):
    files = sorted(folder.glob("evaluation*.json"))
    rows, seen = [], set()
    for r in (r for f in files for r in json.loads(f.read_text())):
        if (r["policy"], r["molecule"]) not in seen:   # each batch re-runs the always-DFT reference
            seen.add((r["policy"], r["molecule"]))
            rows.append(r)
    if not rows:
        return None
    by = {}
    for r in rows:
        by.setdefault(r["policy"], []).append(r)
    summary = []
    for policy, rs in by.items():
        steps = sum(r["steps"] for r in rs)
        summary.append({
            "policy": policy, "molecules": len(rs),
            "dft_fraction": round(sum(r["dft_selected"] for r in rs) / max(steps, 1), 4),
            "positions_rmse_vs_dft_A": round(float(np.mean([r["positions_rmse_vs_dft_A"] for r in rs])), 4),
            "force_rmse_eV_A": round(float(np.mean([r["force_rmse_eV_A"] for r in rs if r["force_rmse_eV_A"] is not None] or [np.nan])), 4),
            "unstable_runs": sum(bool(r["unstable"]) for r in rs),
        })
    summary.sort(key=lambda r: r["dft_fraction"])
    for key, xlabel, name in (("positions_rmse_vs_dft_A", "Position RMSE vs. all-DFT trajectory (Å)", "closed_loop_positions.png"),
                              ("dft_fraction", "DFT calls (fraction of steps)", "closed_loop_dft.png")):
        fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(summary) + 1.2))
        names = [pretty(r["policy"]) for r in summary]
        colors = [METHODS.get(r["policy"].split(":")[0], (None, REFERENCE_GRAY))[1] for r in summary]
        ax.set_axisbelow(True)
        ax.barh(names, [r[key] for r in summary], color=colors, height=0.6, edgecolor="white", linewidth=2)
        for i, r in enumerate(summary):
            ax.annotate(f"{r[key]:.3g}", (r[key], i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Closed-loop runs on {summary[0]['molecules']} held-out molecules", loc="left", fontsize=12)
        fig.savefig(figs / name)
        plt.close(fig)
    return summary


def write_table(rows, stem: Path, title: str):
    if not rows:
        return ""
    keys = list(rows[0])
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "—" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
    md = [f"### {title}", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="outputs/spice (or a copy of it)")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = ["# PRISM pilot benchmark results", ""]

    replay = load(args.results / "replay_eval.json")
    if replay:
        rows = replay["rows"]
        n = rows[0]
        report.append(f"Replay on {n['trajectories']} fully audited held-out trajectories ({n['steps']} MD steps).\n")
        pareto_figure(rows, "force_rmse_used_eV_A", "Force error of forces used (RMSE, eV/Å)",
                      "Accuracy vs. DFT budget", args.out / "pareto_force_error.png")
        pareto_figure(rows, "bad_step_fraction", f"Steps with error > {replay['bad_step_rmse_eV_A']} eV/Å (fraction)",
                      "Large-error steps vs. DFT budget", args.out / "pareto_bad_steps.png")
        report.append(write_table(budget_table(rows, "force_rmse_used_eV_A"), args.out / "budget_force_error",
                                  "Best force RMSE (eV/Å) reachable within a DFT budget"))
        report.append(write_table(budget_table(rows, "bad_step_fraction"), args.out / "budget_bad_steps",
                                  "Lowest large-error-step fraction within a DFT budget"))
        report.append(write_table(rows, args.out / "replay_all", "Every operating point"))
        heads = [{"agent": pretty(c["dqn"]), "DFT %": round(100 * c["dqn_dft_fraction"], 1),
                  "RL force RMSE": round(c["dqn_force_rmse"], 4),
                  "uncertainty rule RMSE": round(c["uncertainty_force_rmse"], 4),
                  "oracle RMSE": round(c["oracle_force_rmse"], 4),
                  "RL minus uncertainty (95% CI)": "{:+.4f} [{:+.4f}, {:+.4f}]".format(
                      c["rmse_difference"], *c["rmse_difference_ci95"]),
                  "gap to oracle closed": None if c["gap_to_oracle_closed"] is None else round(c["gap_to_oracle_closed"], 3),
                  "supervised predictor RMSE": round(c["regressor_force_rmse"], 4) if "regressor_force_rmse" in c else None,
                  "RL minus predictor (95% CI)": "{:+.4f} [{:+.4f}, {:+.4f}]".format(
                      c["rl_minus_regressor"], *c["rl_minus_regressor_ci95"]) if "rl_minus_regressor" in c else None,
                  "RL bad steps": round(c["dqn_bad_steps"], 4), "uncertainty bad steps": round(c["uncertainty_bad_steps"], 4)}
                 for c in replay.get("comparisons", [])]
        report.append(write_table(heads, args.out / "head_to_head",
                                  "RL agent vs. baselines at the same DFT budget (negative = RL better)"))
        pooled = [{"RL agent vs.": METHODS[name][0], "budgets": pc["budgets"],
                   "mean RMSE difference, 95% CI": "[{:+.4f}, {:+.4f}]".format(*pc["mean_rmse_difference_ci95"]),
                   "p (RL not better)": round(pc["p_dqn_not_better"], 4)}
                  for name, pc in replay.get("pooled_comparison", {}).items()]
        report.append(write_table(pooled, args.out / "pooled_comparison",
                                  "Mean difference over all matched budgets (paired trajectory bootstrap)"))

    summary = closed_loop(args.results, args.out)
    if summary:
        report.append(write_table(summary, args.out / "closed_loop", "Closed-loop runs"))

    members = sorted(args.results.glob("mace_benchmark_m*.json"))
    if members:
        mace = [{"model": f.stem.replace("mace_benchmark_", ""), "test_molecules": len(d["molecules"]),
                 "force_rmse_eV_A": round(d["force_rmse_eV_A"], 4)} for f in members for d in [load(f)]]
        report.append(write_table(mace, args.out / "mace_ensemble", "MACE ensemble vs. SPICE reference forces (held-out)"))

    bench = load(args.results / "cp2k_benchmark.json")
    if bench:
        cp2k = [{k: r.get(k) for k in ("atoms", "cutoff_Ry", "vacuum_margin_A", "warm_seconds", "force_rmse_vs_ref_eV_A")}
                for r in bench["results"]]
        report.append(write_table(cp2k, args.out / "cp2k_settings", f"CP2K cost per MD step ({bench['ranks']} MPI ranks)"))

    (args.out / "results.md").write_text("\n".join(report), encoding="utf-8")
    print("Wrote", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
