"""Benchmark figures and tables for the paper and the presentation.

Reads what the Wulver jobs write under outputs/spice/ (replay_eval.json, evaluation*.json,
mace_benchmark_m*.json, cp2k_benchmark.json); every input is optional, so it can run as soon
as the first results exist. Writes PNGs (for slides) and PDFs (vector, for the paper) plus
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
# pass; three slots are below 3:1 on white, so every series has its own marker shape and a legend
# entry, and the numbers ship as tables). Inline curve names collided with the RL agents' labels.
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


def best_within(rows, family, key, budget):
    """Lowest error any setting of this rule reaches while using at most `budget` DFT.
    A step function, not interpolation: only operating points that were actually run."""
    vals = [r[key] for r in rows if r["family"] in (family, "always-mlff") and r["dft_fraction"] <= budget + 1e-9]
    return min(vals) if vals else None


def pareto_figure(rows, key, ylabel, title, out: Path, label_below=100.0):
    """label_below: λ labels only for agents under this DFT %, where the curves are apart."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    mlff = next((r for r in rows if r["policy"] == "always-mlff"), None)
    oracle = curve(rows, "oracle", key)
    if len(oracle):
        ax.plot(oracle[:, 0] * 100, oracle[:, 1], color=REFERENCE_GRAY, lw=1.5, ls="--", zorder=1,
                label="Oracle (knows true error)")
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
                if r["dft_fraction"] in (0.0, 1.0) or x > label_below:
                    continue   # same point as always-MACE / always-DFT, or crowded; the table names them
                if last and abs(x - last[0]) < 5 and abs(y - last[1]) < 0.05 * ymax:
                    continue   # would overlap the previous label; the table has every value
                w = r["policy"].split(":", 1)[1] if ":" in r["policy"] else ""
                ax.annotate(f"λ={w}", (x, y), xytext=(6, 5), textcoords="offset points", fontsize=8, color=TEXT)
                last = (x, y)
        else:
            ax.plot(pts[:, 0] * 100, pts[:, 1], lw=2, **style)
    if mlff:
        ax.plot([0], [mlff[key]], marker="o", ms=8, color=REFERENCE_GRAY, mec="white", mew=1.2, zorder=4)
        ax.annotate("always MACE", (0, mlff[key]), xytext=(4, 8), textcoords="offset points",
                    fontsize=8, color=TEXT_2)
    ax.set_xlabel("DFT calls (% of MD steps)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-2, 102)
    ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))   # vector copy for the paper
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


CLOSED_METRICS = (("force_rmse_eV_A", "Force error of forces used (RMSE, eV/Å)", "closed_loop_force.png"),
                  ("positions_rmse_vs_dft_A", "Position RMSE vs. all-DFT trajectory (Å)", "closed_loop_positions.png"))


def closed_loop(folder: Path, figs: Path, resamples: int = 5000):
    """Closed-loop runs: each policy drove its own trajectory. Molecules missing any policy are
    dropped so every point averages the same molecules; intervals resample whole molecules,
    with the same resamples for every policy (paired)."""
    files = sorted(folder.glob("evaluation*.json"))
    runs = {}
    for r in (r for f in files for r in json.loads(f.read_text())):
        runs.setdefault((r["policy"], r["molecule"]), r)   # each batch re-runs the always-DFT reference
    if not runs:
        return None, None
    policies = sorted({p for p, _ in runs})
    mols = sorted({m for p, m in runs if all((q, m) in runs for q in policies)})
    if not mols:
        return None, None
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(mols), (resamples, len(mols)))

    def per_mol(policy, key):
        return np.array([runs[(policy, m)][key] for m in mols], float)

    def point(policy, key, idx=None):
        """(DFT fraction, mean metric) on molecules idx (all if None); per-resample arrays if idx is 2-D."""
        sel, steps, val = per_mol(policy, "dft_selected"), per_mol(policy, "steps"), per_mol(policy, key)
        if idx is None:
            return sel.sum() / steps.sum(), val.mean()
        return sel[idx].sum(-1) / steps[idx].sum(-1), val[idx].mean(-1)

    summary = []
    for p in policies:
        f, _ = point(p, "force_rmse_eV_A")
        row = {"policy": p, "molecules": len(mols), "dft_fraction": round(float(f), 4)}
        for key, *_ in CLOSED_METRICS:
            _, v = point(p, key)
            _, b = point(p, key, boot)
            row[key] = round(float(v), 4)
            row[key + "_ci95"] = "[{:.4f}, {:.4f}]".format(*np.percentile(b, [2.5, 97.5]))
        row["unstable_runs"] = int(per_mol(p, "unstable").sum())
        summary.append(row)
    summary.sort(key=lambda r: (r["dft_fraction"], r["policy"]))

    family = lambda p: p.split(":")[0]
    ends = [p for p in ("always-mlff", "always-dft") if p in policies]

    def family_curve(fam, key, idx=None):
        """Operating points of one rule, ends included, sorted by DFT fraction (per resample if idx)."""
        pts = [point(p, key, idx) for p in policies if family(p) == fam] + [point(p, key, idx) for p in ends]
        xs, ys = np.array([x for x, _ in pts]), np.array([y for _, y in pts])
        order = np.argsort(xs, axis=0, kind="stable")
        return np.take_along_axis(xs, order, 0), np.take_along_axis(ys, order, 0)

    # RL minus each baseline at the RL agents' own DFT fractions, reading the baseline's error off
    # its piecewise-linear cost-error curve (closed-loop budgets cannot be matched exactly).
    agents = [p for p in policies if family(p) == "dqn"]
    comparison = []
    for base in ("uncertainty", "regressor"):
        if not agents or not any(family(p) == base for p in policies):
            continue
        for key, *_ in CLOSED_METRICS:
            def gap(idx):
                xb, yb = family_curve(base, key, idx)
                diffs = []
                for a in agents:
                    xa, ya = point(a, key, idx)
                    if idx is None:
                        diffs.append(ya - np.interp(xa, xb, yb) if 0 < xa < 1 else np.nan)
                    else:
                        diffs.append(np.array([ya[i] - np.interp(xa[i], xb[:, i], yb[:, i]) for i in range(len(idx))]))
                return diffs
            point_diffs, boot_diffs = gap(None), gap(boot)
            used = [i for i, d in enumerate(point_diffs) if not np.isnan(d)]
            mean_boot = np.mean([boot_diffs[i] for i in used], axis=0)
            comparison.append({
                "RL agent vs.": METHODS[base][0], "metric": key, "agents": len(used),
                "mean difference": round(float(np.mean([point_diffs[i] for i in used])), 4),
                "95% CI": "[{:+.4f}, {:+.4f}]".format(*np.percentile(mean_boot, [2.5, 97.5])),
                "p (RL not better)": round(float(np.mean(mean_boot >= 0)), 4),
            })

    for key, ylabel, name in CLOSED_METRICS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for fam, (label, color, marker) in METHODS.items():
            if color is None or not any(family(p) == fam for p in policies):
                continue
            style = dict(color=color, marker=marker, mec="white", mew=1.2, zorder=3, label=label)
            if fam == "dqn":
                for a in agents:
                    x, y = point(a, key)
                    lo, hi = np.percentile(point(a, key, boot)[1], [2.5, 97.5])
                    ax.plot([x * 100] * 2, [lo, hi], color=color, lw=1.5, zorder=2)
                    ax.annotate(f"λ={a.split(':', 1)[1]}", (x * 100, lo), xytext=(0, -4), ha="center", va="top",
                                textcoords="offset points", fontsize=8, color=TEXT)   # under the bar: clear of the curves
                xs = [point(a, key)[0] * 100 for a in agents]
                ys = [point(a, key)[1] for a in agents]
                ax.plot(xs, ys, lw=0, ms=8, **style)
            else:
                xs, ys = family_curve(fam, key)
                ax.plot(xs * 100, ys, lw=2, ms=6, **style)
        if "always-mlff" in policies:
            _, y = point("always-mlff", key)
            ax.plot([0], [y], marker="o", ms=8, color=REFERENCE_GRAY, mec="white", mew=1.2, zorder=4)
            ax.annotate("always MACE", (0, y), xytext=(4, 8), textcoords="offset points", fontsize=8, color=TEXT_2)
        ax.set_xlabel("DFT calls (% of MD steps)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-2, 102)
        ax.set_ylim(bottom=0)
        ax.set_title(f"Closed loop: each rule drives its own trajectory ({len(mols)} held-out molecules)",
                     loc="left", fontsize=12, color=TEXT)
        ax.legend(loc="upper right", fontsize=9)
        fig.savefig(figs / name)
        fig.savefig((figs / name).with_suffix(".pdf"))
        plt.close(fig)
    return summary, comparison


def ranks(x):
    """Average ranks (ties share their mean rank), for a Spearman correlation without scipy."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else float("nan")


def molecule_allocation(folder: Path, figs: Path, min_fraction: float = 0.05):
    """Qualitative view of the closed-loop runs: on which molecules each rule spent its DFT calls.
    Each RL agent using at least min_fraction DFT is paired with the uncertainty and predictor
    settings whose closed-loop DFT rate is nearest. Molecules are numbered M1, M2, ... from the
    largest MACE error (always-MACE trajectory vs CP2K) to the smallest."""
    runs = {}
    for r in (r for f in sorted(folder.glob("evaluation*.json")) for r in json.loads(f.read_text())):
        runs.setdefault((r["policy"], r["molecule"]), r)
    policies = sorted({p for p, _ in runs})
    if "always-mlff" not in policies:
        return None, None
    mols = sorted({m for p, m in runs if all((q, m) in runs for q in policies)},
                  key=lambda m: -runs[("always-mlff", m)]["force_rmse_eV_A"])
    rate = lambda p: sum(runs[(p, m)]["dft_selected"] for m in mols) / sum(runs[(p, m)]["steps"] for m in mols)
    family = lambda p: p.split(":")[0]
    groups = []
    for a in sorted((p for p in policies if family(p) == "dqn" and rate(p) >= min_fraction), key=rate, reverse=True):
        group = [a] + [min((p for p in policies if family(p) == fam), key=lambda p: abs(rate(p) - rate(a)))
                       for fam in ("uncertainty", "regressor") if any(family(p) == fam for p in policies)]
        groups.append(group)
    if not groups:
        return None, None

    mace_err = [runs[("always-mlff", m)]["force_rmse_eV_A"] for m in mols]
    cases = []
    for i, m in enumerate(mols):
        base = runs[("always-mlff", m)]
        row = {"id": f"M{i + 1}", "spice_molecule": m.split("/")[-1], "atoms": base["atoms"],
               "mace_force_rmse_eV_A": round(base["force_rmse_eV_A"], 3),
               "mace_drift_A": round(base["positions_rmse_vs_dft_A"], 3)}
        for p in (p for g in groups for p in g):
            row[f"{p} DFT calls"] = runs[(p, m)]["dft_selected"]
            row[f"{p} force RMSE"] = round(runs[(p, m)]["force_rmse_eV_A"], 3)
        cases.append(row)
    pattern = []
    for p in sorted({p for g in groups for p in g} | {p for p in policies if family(p) in ("dqn", "uncertainty", "regressor")},
                    key=lambda p: (family(p), rate(p))):
        calls = [runs[(p, m)]["dft_selected"] for m in mols]
        steps = [runs[(p, m)]["steps"] for m in mols]
        pattern.append({"policy": p, "dft_percent": round(100 * rate(p), 1),
                        "spearman(MACE error, DFT calls)": round(spearman(mace_err, calls), 2),
                        "molecules with no DFT": sum(c == 0 for c in calls),
                        "molecules partly DFT": sum(0 < c < s for c, s in zip(calls, steps)),
                        "molecules all DFT": sum(c == s for c, s in zip(calls, steps))})

    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.7 * len(groups) + 0.9), sharex=True, squeeze=False)
    x = np.arange(len(mols))
    width = 0.8 / len(groups[0])
    for ax, group in zip(axes[:, 0], groups):
        for j, p in enumerate(group):
            label, color, _ = METHODS[family(p)]
            pct = [100 * runs[(p, m)]["dft_selected"] / runs[(p, m)]["steps"] for m in mols]
            ax.bar(x + (j - (len(group) - 1) / 2) * width, pct, width, color=color, edgecolor="white",
                   linewidth=1, label=label)
        ax.set_ylim(0, 102)
        ax.set_ylabel("DFT calls (% of steps)")
        ax.grid(axis="x", visible=False)
        rates = ", ".join(f"{METHODS[family(p)][0].split(' (')[0].lower()} {100 * rate(p):.0f}%" for p in group[1:])
        ax.set_title(f"RL agent {pretty(group[0]).split('(')[1].rstrip(')')}: {100 * rate(group[0]):.0f}% DFT overall "
                     f"(compared with {rates})", loc="left", fontsize=10, color=TEXT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(labels), fontsize=9)
    ax = axes[-1, 0]
    ax.set_xticks(x)
    ax.set_xticklabels([f"M{i + 1}\n{e:.2f}" for i, e in enumerate(mace_err)], fontsize=8)
    ax.set_xlabel("Held-out molecule, sorted by MACE force error along its own trajectory (eV/Å, second line)")
    fig.suptitle("Where each rule spent its DFT calls (closed loop)", x=0.01, y=1.0, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(figs / "molecule_allocation.png")
    fig.savefig(figs / "molecule_allocation.pdf")
    plt.close(fig)
    return cases, pattern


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
                      "Large-error steps vs. DFT budget", args.out / "pareto_bad_steps.png", label_below=50)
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

    summary, comparison = closed_loop(args.results, args.out)
    if summary:
        report.append(write_table(summary, args.out / "closed_loop",
                                  "Closed-loop runs (95% CI: bootstrap over molecules)"))
        report.append(write_table(comparison, args.out / "closed_loop_comparison",
                                  "Closed loop: RL minus baseline at the RL agents' DFT fractions "
                                  "(baseline interpolated along its cost-error curve; negative = RL better)"))
    cases, pattern = molecule_allocation(args.results, args.out)
    if cases:
        report.append(write_table(cases, args.out / "molecule_cases",
                                  "Closed loop per molecule: DFT calls (of 200) and force RMSE for each rule"))
        report.append(write_table(pattern, args.out / "allocation_pattern",
                                  "How each rule spreads DFT over molecules"))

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
