"""PRISM web UI: chat with the orchestrator and browse the closed-loop results in a browser.

  .venv\\Scripts\\streamlit run examples\\app.py
  .venv\\Scripts\\python examples\\app.py            (same thing)

Opens http://localhost:8501. Needs Ollama running and the simulation database
(scripts/make_demo_db.py). The Results page reads the paper figures from wulver_results/figures
(or the folder in PRISM_RESULTS). See docs/demo_video.md.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():   # started with plain `python app.py`
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(cli.main())

import pandas as pd  # noqa: E402  (installed with streamlit)
import requests  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo import COMPONENTS, QUESTIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.getenv("PRISM_RESULTS", ROOT / "wulver_results" / "figures"))
ARCHITECTURE = ROOT / "docs" / "demo_architecture.png"
CHAT, RESULTS_VIEW = "Ask PRISM", "Results"
METRICS = {"force_rmse_eV_A": "Force error (eV/Å)", "positions_rmse_vs_dft_A": "Position drift vs DFT (Å)"}

st.set_page_config(page_title="PRISM", page_icon="⚛", layout="wide")


# ---------------------------------------------------------------- loading

@st.cache_resource(show_spinner="Loading PRISM (models and databases)...")
def load_orchestrator():
    from dotenv import load_dotenv
    from orchestrator_stub import Orchestrator
    load_dotenv(ROOT / ".env")
    return Orchestrator()


def ollama_running() -> bool:
    try:
        return requests.get(os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def policy_label(policy: str) -> str:
    kind, _, value = policy.partition(":")
    return {"dqn": f"RL agent (λ = {value})",
            "uncertainty": f"Uncertainty threshold ({float(value):.2f} eV/Å)",
            "regressor": f"Supervised predictor ({float(value):.2f} eV/Å)",
            "always-mlff": "Always MACE (no DFT)"}.get(kind, policy)


def read_csv(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def md(text: str) -> str:
    return text.replace("$", r"\$")   # Streamlit would read $...$ as LaTeX


# ---------------------------------------------------------------- state

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.view = CHAT
orchestrator = load_orchestrator()
if not st.session_state.messages:
    orchestrator.history = []   # a fresh browser session starts a fresh conversation


def queue(question: str) -> None:
    st.session_state.pending = question
    st.session_state.view = CHAT


def clear() -> None:
    st.session_state.messages = []
    orchestrator.history = []


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("⚛ PRISM")
    st.caption("Reinforcement learning decides when a molecular simulation needs expensive DFT (CP2K) "
               "instead of a fast machine-learned force field (MACE).")
    st.radio("View", [CHAT, RESULTS_VIEW], key="view", horizontal=True, label_visibility="collapsed")

    st.subheader("Demo questions")
    for i, (scene, question) in enumerate(QUESTIONS, 1):
        st.button(f"{i}. {scene}", help=question, on_click=queue, args=(question,), width="stretch")
    st.button("Clear conversation", on_click=clear, type="tertiary")

    with st.expander("System status"):
        ok = ollama_running()
        st.markdown(f"{'🟢' if ok else '🔴'} Ollama model `{orchestrator.llm.model}`"
                    + ("" if ok else " (not reachable: run `ollama list` to start it)"))
        molecules, policies = orchestrator.simulations.molecules(), orchestrator.simulations.policies()
        st.markdown(f"{'🟢' if molecules else '🔴'} Simulation runs: {len(molecules)} molecules, "
                    f"{len(policies)} decision rules"
                    + ("" if molecules else " (build it with `scripts/make_demo_db.py`)"))
        from orchestrator_stub import rl_stack_missing
        missing = rl_stack_missing()
        st.markdown("🟢 New simulations can run here" if not missing else
                    f"⚪ New simulations run on Wulver only (missing here: {', '.join(missing)})")
        st.markdown(f"{'🟢' if RESULTS.exists() else '⚪'} Results folder: `{RESULTS.name}`")

    if ARCHITECTURE.exists():
        with st.expander("How PRISM routes a question"):
            st.image(str(ARCHITECTURE), width="stretch")


# ---------------------------------------------------------------- chat

def chat_view() -> None:
    st.header("Ask PRISM")
    st.caption("Ask about molecules, research papers or the simulation runs (molecules M1–M19). "
               "PRISM picks the component that can answer and shows which one it used.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(md(m["content"]))
            if m.get("component"):
                st.caption(f"→ {m['component']} · {m['seconds']:.1f} s")

    question = st.chat_input("Ask a question...") or st.session_state.pop("pending", None)
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant"):
        with st.status("Choosing a component...") as status:
            start = time.perf_counter()
            try:
                picked = orchestrator.route(question)
                if picked is None:
                    answer, component = "Please clarify your request.", COMPONENTS["none"]
                else:
                    component = COMPONENTS.get(picked[0], picked[0])
                    status.update(label=f"→ {component}: working...")
                    st.write(f"Tool `{picked[0]}` with arguments `{picked[1]}`")
                    answer = orchestrator.run(question, *picked, start=start).answer
            except Exception as exc:  # noqa: BLE001  (shown to the user instead of a stack trace)
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(exc).__name__}: {exc}\n\nIs Ollama running? Try `ollama list` in a terminal.")
                st.session_state.messages.pop()
                return
            seconds = time.perf_counter() - start
            status.update(label=f"→ {component} · {seconds:.1f} s", state="complete", expanded=False)
        st.markdown(md(answer))
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "component": component, "seconds": seconds})
    st.rerun()   # redraw from history so the answer keeps its "component · time" tag


# ---------------------------------------------------------------- results

def molecule_table(cases: pd.DataFrame, case_id: str) -> pd.DataFrame:
    row = cases.set_index("id").loc[case_id]
    rows = [{"Decision rule": "Always MACE (no DFT)", "DFT calls": 0,
             "Force error (eV/Å)": row["mace_force_rmse_eV_A"]}]
    for col in cases.columns:
        if col.endswith(" DFT calls"):
            policy = col.removesuffix(" DFT calls")
            rows.append({"Decision rule": policy_label(policy), "DFT calls": int(row[col]),
                         "Force error (eV/Å)": row[f"{policy} force RMSE"]})
    return pd.DataFrame(rows)


def results_view() -> None:
    st.header("Closed-loop results")
    if not RESULTS.exists():
        st.info(f"No results folder at `{RESULTS}`. Unzip the results archive so that "
                "`wulver_results/figures` exists, or set PRISM_RESULTS to the figures folder.")
        return
    st.caption("Each decision rule drove its own 100 fs simulation of 19 SPICE molecules; "
               "every step was checked against CP2K DFT.")

    comparison = read_csv("closed_loop_comparison.csv")
    if comparison is not None:
        st.subheader("RL agent vs. the baselines")
        comparison["metric"] = comparison["metric"].map(METRICS).fillna(comparison["metric"])
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption("Mean difference = RL agent minus the baseline at the same share of DFT steps "
                   "(negative = RL agent better). Paired bootstrap over molecules.")

    left, right = st.columns(2)
    for column, (name, caption) in zip((left, right), [
            ("closed_loop_force.png", "Force error vs. share of steps computed with DFT."),
            ("molecule_allocation.png", "Where each rule spends its DFT calls, molecule by molecule.")]):
        if (RESULTS / name).exists():
            column.image(str(RESULTS / name), caption=caption, width="stretch")

    cases = read_csv("molecule_cases.csv")
    if cases is not None:
        st.subheader("Molecule explorer")
        st.caption("Molecules are numbered M1–M19 from hardest to easiest for MACE alone.")
        ids = list(cases["id"])
        case_id = st.selectbox("Molecule", ids, index=ids.index("M2") if "M2" in ids else 0,
                               format_func=lambda c: f"{c}  ({cases.set_index('id').loc[c, 'spice_molecule']}, "
                                                     f"{cases.set_index('id').loc[c, 'atoms']} atoms)")
        st.dataframe(molecule_table(cases, case_id), hide_index=True, width="stretch")
        st.button(f"Ask PRISM to compare the rules on {case_id}", on_click=queue,
                  args=(f"Compare how the RL agent, the uncertainty threshold and the supervised "
                        f"predictor did on molecule {case_id}.",))

    with st.expander("Replay results (offline evaluation on recorded trajectories)"):
        pooled = read_csv("pooled_comparison.csv")
        if pooled is not None:
            st.dataframe(pooled, hide_index=True, width="stretch")
        for name in ("pareto_force_error.png", "pareto_bad_steps.png"):
            if (RESULTS / name).exists():
                st.image(str(RESULTS / name), width="stretch")


if st.session_state.view == CHAT:
    chat_view()
else:
    results_view()
