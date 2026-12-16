"""Create a SAMPLE simulation database for trying the LLM front end before real runs exist.

The runs are synthetic, not simulated: they are written with the RL agent's own
storage.store_run(), so the format matches real runs exactly, and every run's metadata
says it is sample data. Replace with the real runs.sqlite from `prism.py run` when available.

  .venv\\Scripts\\python scripts\\make_sample_runs.py            # writes sample_runs.sqlite
  .venv\\Scripts\\python -m prism.llm --db sample_runs.sqlite
"""

import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORAGE = ROOT / "PRISM_MD17_MD22_Water_CUDA" / "PRISM_slim" / "storage.py"


def load_storage():
    spec = importlib.util.spec_from_file_location("prism_slim_storage", STORAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_steps(seed: int, n_atoms: int, steps: int = 30, high_bias: float = 0.0, unsafe_at: int | None = None):
    """Steps shaped like Simulation.step()'s info dicts, with reward computed the same way."""
    rng = random.Random(seed)
    x = [[rng.gauss(0, 1.2) for _ in range(3)] for _ in range(n_atoms)]
    rows = []
    for t in range(1, steps + 1):
        cheap_error = abs(rng.gauss(0.018 + 0.0008 * t, 0.006))
        high = cheap_error > 0.03 - high_bias  # a policy that pays for accuracy when error grows
        error = 0.0 if high else cheap_error
        cost = 20.0 if high else 1.0
        unsafe = unsafe_at is not None and t == unsafe_at
        x = [[c + rng.gauss(0, 0.02) for c in atom] for atom in x]
        rows.append({
            "step": t, "method": "high_proxy" if high else "cheap",
            "proxy_force_rmse_eV_per_A": round(float(error), 6), "assumed_cost_units": cost,
            "unsafe": bool(unsafe), "coordinates_A": [[round(c, 4) for c in atom] for atom in x],
            "reward": round(float(-error / .02 - .3 * cost / 20 - (5. if unsafe else 0.)), 4),
        })
        if unsafe:
            break  # a real run stops at its first unsafe step
    return rows


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sample_runs.sqlite"
    if out.exists():
        out.unlink()
    storage = load_storage()
    runs = [
        ("md17/ethanol", 0, dict(seed=1, n_atoms=9)),
        ("md17/aspirin", 0, dict(seed=2, n_atoms=21)),
        ("md17/aspirin", 500, dict(seed=3, n_atoms=21, high_bias=0.008)),
        ("water/water", 0, dict(seed=4, n_atoms=3, unsafe_at=22)),
    ]
    for molecule, frame, kwargs in runs:
        run_id = storage.store_run(out, {
            "molecule": molecule, "frame": frame,
            "source": "SAMPLE DATA - synthetic, not from a simulation",
            "high_method": "ML_PROXY_NOT_DFT",
        }, synthetic_steps(**kwargs))
        print(f"run {run_id}: {molecule} (frame {frame})")
    print(f"Wrote sample runs to {out}")


if __name__ == "__main__":
    main()
