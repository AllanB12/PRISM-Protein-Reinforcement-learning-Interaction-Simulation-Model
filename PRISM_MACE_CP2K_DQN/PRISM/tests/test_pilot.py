"""Tests for the pilot-study additions: ensemble uncertainty, sparse audits, offline reward
recomputation, swept policies, cost-weight DQN training and replay evaluation.

Like test_simulation.py these use stand-ins for ASE/MACE/CP2K: they check bookkeeping,
not physics.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
# simulate() imports scipy.spatial lazily. Load it here, outside the tests' patch.dict(sys.modules):
# patch.dict drops modules first imported inside it, and numpy's C extensions cannot load twice.
import scipy.spatial  # noqa: F401

import engines
from engines import IDX_FORCE_MAX, IDX_UNC_MAX, OBS_SIZE, reward, simulate
from test_simulation import FakeCalc   # reuse the stand-ins
import test_simulation as ts


REWARD = {"precision_weight": 1.0, "cost_weight": 0.1, "instability_weight": 2.0,
          "mse_scale": 1.0, "mse_clip": 20.0, "mlff_cost": 0.02, "dft_cost": 1.0}


def sim_config():
    return {
        "seed": 1, "output_dir": "/tmp/unused", "systems_file": "/nonexistent",
        "chemistry": {"explicit_assumption": {"charge": 0, "multiplicity": 1, "pbc": [False] * 3},
                      "vacuum_margin_A": 8.0},
        "cp2k": {"max_atoms": 80},
        "simulation": {"use_source_temperature": False, "temperature_K": 300, "timestep_fs": 0.1,
                       "max_step_displacement_A": 0.4, "max_force_eV_A": 250.0, "min_pair_distance_A": 0.45},
        "rl": {"force_scale_eV_A": 10.0},
        "reward": dict(REWARD),
    }


class SpreadCalc(FakeCalc):
    """Cheap stand-in that also reports a committee force variance, like MACECalculator."""
    def __init__(self, factor, var):
        super().__init__(factor)
        self.results = {"forces_var": var}


def ase_modules():
    import types
    ase = types.ModuleType("ase")
    ase.Atoms = ts.TinyAtoms
    ase.units = types.SimpleNamespace(fs=1.0, kB=1.0)
    md = types.ModuleType("ase.md")
    dist = types.ModuleType("ase.md.velocitydistribution")
    dist.MaxwellBoltzmannDistribution = ts.initialize
    return {"ase": ase, "ase.md": md, "ase.md.velocitydistribution": dist}


FRAME = {"z": np.array([1, 1]), "R": np.array([[0, 0, 0], [2, 0, 0]], dtype=float),
         "molecule": "spice/h2", "temperature_K": None}


class PilotSimulationTests(unittest.TestCase):
    def run_sim(self, cheap, policy, **kwargs):
        with patch.dict(sys.modules, ase_modules()), \
             patch("engines.make_cp2k", return_value=FakeCalc(0.2)), \
             patch("engines.get_system", return_value={"charge": 0, "multiplicity": 1, "pbc": [False] * 3}):
            return simulate(sim_config(), FRAME, cheap, policy, seed=10, **kwargs)

    def test_sparse_audits_and_records(self):
        seen = []
        def mlff(obs, _f):
            seen.append(obs.copy())
            return 0
        mlff.name = "always-mlff"
        var = np.array([[0.04, 0.0, 0.0], [0.0, 0.09, 0.0]])
        out = self.run_sim(SpreadCalc(0.1, var), mlff, audit=True, steps=5, audit_every=2)
        self.assertEqual(out["summary"]["dft_audits"], 3)           # steps 0, 2, 4
        self.assertEqual(len(out["transitions"]), 3)
        self.assertEqual([r["step"] for r in out["records"]], [0, 2, 4])
        self.assertTrue(all(r["mse"] > 0 for r in out["records"]))
        self.assertIsNotNone(out["summary"]["force_rmse_eV_A"])
        self.assertIsNone(out["steps"][1]["force_mse_eV2_A2"])     # unaudited step stays unknown
        self.assertEqual(len(seen[0]), OBS_SIZE)
        self.assertAlmostEqual(float(seen[0][IDX_UNC_MAX]), 0.3, places=5)    # max(0.2, 0.3)
        self.assertAlmostEqual(float(seen[0][IDX_UNC_MAX - 1]), 0.25, places=5)

    def test_single_model_has_zero_uncertainty(self):
        seen = []
        def mlff(obs, _f):
            seen.append(obs.copy())
            return 0
        mlff.name = "always-mlff"
        self.run_sim(FakeCalc(0.1), mlff, audit=False, steps=2)
        self.assertEqual(float(seen[0][IDX_UNC_MAX]), 0.0)


class RewardTests(unittest.TestCase):
    def test_recomputed_rewards_match_engine_reward(self):
        from dqn import recompute_rewards
        rng = np.random.default_rng(0)
        mse = rng.uniform(0, 30, 50)
        a = rng.integers(0, 2, 50)
        unsafe = rng.integers(0, 2, 50).astype(bool)
        got = recompute_rewards({"mse": mse, "a": a, "unsafe": unsafe}, {"reward": REWARD})
        want = [reward(0.0 if ai else m, int(ai), bool(u), {"reward": REWARD}) for m, ai, u in zip(mse, a, unsafe)]
        np.testing.assert_allclose(got, want, rtol=1e-5)


def synthetic_transitions(path, n_traj, steps, seed):
    """Trajectories where the ensemble spread (obs[IDX_UNC_MAX]) predicts the true error."""
    from dqn import save_transitions
    rng = np.random.default_rng(seed)
    trans, extras = [], {"mse": [], "unsafe": [], "step": [], "traj": []}
    for t in range(n_traj):
        for k in range(steps):
            unc = rng.uniform(0.0, 1.0)
            s = rng.normal(scale=0.1, size=OBS_SIZE).astype(np.float32)
            s[IDX_UNC_MAX] = unc
            s[IDX_FORCE_MAX] = rng.uniform(0, 1)            # unrelated to the error
            mse = (2.0 * unc) ** 2
            a = int(rng.random() < 0.3)
            r = reward(0.0 if a else mse, a, False, {"reward": REWARD})
            trans.append((s, a, r, s, k + 1 == steps))
            for key, val in (("mse", mse), ("unsafe", False), ("step", k), ("traj", t)):
                extras[key].append(val)
    save_transitions(path, trans, **extras)


class ReplayTests(unittest.TestCase):
    def test_sweep_and_replay(self):
        import prism
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "spice" / "transitions"
            folder.mkdir(parents=True)
            synthetic_transitions(folder / "train_s000of002.npz", 20, 10, 1)
            synthetic_transitions(folder / "train_s001of002.npz", 20, 10, 2)
            synthetic_transitions(folder / "valid_s000of001.npz", 10, 10, 3)
            synthetic_transitions(folder / "test_s000of001.npz", 30, 10, 4)
            cfg = {"output_dir": tmp, "seed": 3, "device": "cpu", "reward": dict(REWARD),
                   "rl": {"hidden_width": 32, "learning_rate": 0.001, "gamma": 0.9,
                          "gradient_updates": 300, "batch_size": 64, "target_update_every": 50,
                          "validate_every": 25, "early_stop_updates": 300, "minimum_improvement": 1e-6,
                          "force_scale_eV_A": 10.0, "threshold_force_eV_A": 5.0,
                          "uncertainty_threshold_eV_A": 0.5, "bad_step_rmse_eV_A": 1.0}}
            prism.train_dqn(cfg, "spice", cost_weight=0.5)
            self.assertTrue((Path(tmp) / "spice" / "dqn_cw0.5.pt").is_file())
            report = json.loads((Path(tmp) / "spice" / "dqn_training_cw0.5.json").read_text())
            self.assertEqual(report["cost_weight"], 0.5)
            self.assertEqual(report["train_samples"], 400)               # both shards loaded
            prism.replay_eval(cfg, "spice")
            rows = json.loads((Path(tmp) / "spice" / "replay_eval.json").read_text())["rows"]
            by = {r["policy"]: r for r in rows}
            self.assertEqual(by["always-mlff"]["dft_fraction"], 0.0)
            self.assertEqual(by["always-dft"]["force_rmse_used_eV_A"], 0.0)
            self.assertIn("dqn:0.5", by)
            # Uncertainty predicts error here, so at a similar DFT budget it must beat random.
            unc = [r for r in rows if r["family"] == "uncertainty"]
            best = min(unc, key=lambda r: abs(r["dft_fraction"] - 0.5))
            self.assertLess(best["force_rmse_used_eV_A"], by["random:0.5"]["force_rmse_used_eV_A"])
            oracle = [r for r in rows if r["family"] == "oracle"]
            self.assertTrue(oracle)
            for r in rows:                                               # bootstrap intervals
                lo, hi = r["force_rmse_ci95"]
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(r["dft_fraction_ci95"][0], r["dft_fraction"] + 1e-9)
            report = json.loads((Path(tmp) / "spice" / "replay_eval.json").read_text())
            for c in report["comparisons"]:                             # matched-budget head-to-head
                self.assertAlmostEqual(c["dqn_dft_fraction"], c["uncertainty_dft_fraction"], delta=0.02)
                self.assertLessEqual(c["oracle_force_rmse"], c["uncertainty_force_rmse"] + 1e-9)

            # Supervised baseline: same data, predicts the error; then joins the replay.
            prism.train_regressor(cfg, "spice")
            fit = json.loads((Path(tmp) / "spice" / "error_model_training.json").read_text())
            self.assertLess(fit["best_valid_mse"], fit["valid_mse_predicting_train_mean"])
            prism.replay_eval(cfg, "spice")
            report = json.loads((Path(tmp) / "spice" / "replay_eval.json").read_text())
            reg = [r for r in report["rows"] if r["family"] == "regressor"]
            self.assertTrue(reg)
            best = min(reg, key=lambda r: abs(r["dft_fraction"] - 0.5))   # learns what uncertainty shows
            self.assertLess(best["force_rmse_used_eV_A"], by["random:0.5"]["force_rmse_used_eV_A"])
            for c in report["comparisons"]:
                self.assertAlmostEqual(c["dqn_dft_fraction"], c["regressor_dft_fraction"], delta=0.03)
            if report["comparisons"]:
                self.assertEqual(set(report["pooled_comparison"]), {"uncertainty", "regressor"})

    def test_fixed_length_training_keeps_last_network(self):
        import prism
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "spice" / "transitions"
            folder.mkdir(parents=True)
            synthetic_transitions(folder / "train_s000of001.npz", 10, 10, 1)
            synthetic_transitions(folder / "valid_s000of001.npz", 5, 10, 3)
            cfg = {"output_dir": tmp, "seed": 3, "device": "cpu", "reward": dict(REWARD),
                   "rl": {"hidden_width": 16, "learning_rate": 0.001, "gamma": 0.9,
                          "gradient_updates": 120, "batch_size": 32, "target_update_every": 50,
                          "validate_every": 25, "early_stop_updates": 25, "minimum_improvement": 10.0,
                          "checkpoint": "last", "force_scale_eV_A": 10.0}}
            prism.train_dqn(cfg, "spice", cost_weight=0.2)
            report = json.loads((Path(tmp) / "spice" / "dqn_training_cw0.2.json").read_text())
            self.assertEqual(report["last_update"], 120)                 # no early stop
            self.assertEqual(report["checkpoint"], "last")
            self.assertTrue((Path(tmp) / "spice" / "dqn_cw0.2.pt").is_file())

    def test_policy_specs(self):
        import prism
        cfg = {"output_dir": "/nonexistent", "rl": {"force_scale_eV_A": 10.0, "threshold_force_eV_A": 5.0,
                                                     "uncertainty_threshold_eV_A": 0.3}}
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        obs[IDX_UNC_MAX] = 0.4
        obs[IDX_FORCE_MAX] = 0.4                                         # 4 eV/A
        self.assertEqual(prism.policy_by_name("uncertainty", cfg, "spice", seed=0)(obs, None), 1)
        self.assertEqual(prism.policy_by_name("uncertainty:0.5", cfg, "spice", seed=0)(obs, None), 0)
        self.assertEqual(prism.policy_by_name("threshold", cfg, "spice", seed=0)(obs, None), 0)
        self.assertEqual(prism.policy_by_name("threshold:3", cfg, "spice", seed=0)(obs, None), 1)
        rnd = prism.policy_by_name("random:0.2", cfg, "spice", seed=0)
        frac = np.mean([rnd(obs, None) for _ in range(2000)])
        self.assertAlmostEqual(frac, 0.2, delta=0.04)
        with self.assertRaises(FileNotFoundError):
            prism.policy_by_name("dqn:0.1", cfg, "spice", seed=0)
        with self.assertRaises(FileNotFoundError):
            prism.policy_by_name("regressor:0.3", cfg, "spice", seed=0)


if __name__ == "__main__":
    unittest.main()
