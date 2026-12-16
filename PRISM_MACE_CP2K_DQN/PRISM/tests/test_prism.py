import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset import discover, export_xyz, frame_one, frames, partition
from engines import get_system, reward, OBS_SIZE
from storage import record, export_json


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for fam in ("spice", "mdcath"):
            for mol, split in (("mol-A", "train"), ("mol-B", "train"),
                               ("mol-C", "train"), ("mol-D", "test")):
                path = self.root / fam / mol / "full" / split
                path.mkdir(parents=True)
                energy = [10.0, 11.0] if fam == "spice" else [0, 0]
                np.savez(path / "nequip_npz.npz", z=np.array([1, 8]),
                         R=np.ones((2, 2, 3), dtype=np.float32),
                         F=np.zeros((2, 2, 3), dtype=np.float32),
                         E=np.asarray(energy, dtype=np.float32))

    def tearDown(self):
        self.temp.cleanup()

    def test_partition_and_shapes(self):
        for family in ("spice", "mdcath"):
            splits = partition(discover(self.root, family))
            ids = {k: {m.key for m in v} for k, v in splits.items()}
            self.assertEqual(set.intersection(*ids.values()), set())
            self.assertEqual(sum(map(len, splits.values())), 4)
            self.assertIn(f"{family}/mol-D", ids["test"])
            source = splits["train"][0]
            sample = list(frames(source, max_frames=2))
            self.assertEqual(sample[0]["R"].shape, (2, 3))
            self.assertEqual(sample[0]["E"] is None, family == "mdcath")
            self.assertEqual(frame_one(source)["z"].tolist(), [1, 8])

    def test_export(self):
        for family in ("spice", "mdcath"):
            splits = partition(discover(self.root, family))
            output = self.root / ("export_" + family)
            stats = export_xyz(splits, output, family, None, 2, 100)
            self.assertEqual(stats, {"train": 4, "valid": 2, "test": 2})
            txt = (output / "train.xyz").read_text()
            # mace_run_train looks for these key names; plain energy/forces fail to load.
            self.assertIn("REF_forces:R:3", txt)
            self.assertIn("REF_energy=", txt)
            if family == "mdcath":
                self.assertIn("config_energy_weight=0", txt)
            else:
                self.assertIn("config_energy_weight=1", txt)

    def test_duplicate_ids_fail(self):
        mol = self.root / "spice" / "mol-A" / "full" / "test"
        mol.mkdir()
        (mol / "nequip_npz.npz").write_bytes(b"fake")
        with self.assertRaises(ValueError):
            partition(discover(self.root, "spice"))


class ControlTests(unittest.TestCase):
    def test_reward_and_molecular_metadata(self):
        config = {"reward": {"precision_weight": 1.0, "cost_weight": 0.1,
                              "instability_weight": 2.0, "mse_scale": 1.0,
                              "mse_clip": 20.0, "mlff_cost": 0.02, "dft_cost": 1.0}}
        self.assertAlmostEqual(reward(0.2, 0, False, config), -0.202)
        self.assertAlmostEqual(reward(0, 1, False, config), -0.1)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"systems_file": str(Path(tmp) / "systems.json"),
                   "chemistry": {"explicit_assumption": None}}
            with self.assertRaises(ValueError):
                get_system(cfg, "spice/id", np.array([1, 1]))
            Path(cfg["systems_file"]).write_text(json.dumps({
                "spice/id": {"charge": 0, "multiplicity": 1, "pbc": [False] * 3}}))
            self.assertEqual(get_system(cfg, "spice/id", np.array([1, 1]))["multiplicity"], 1)
            with self.assertRaises(ValueError):
                get_system(cfg, "spice/id", np.array([1]))

    def test_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, dest = Path(tmp) / "sim.sqlite", Path(tmp) / "export.json"
            rid = record(db, {"summary": {"force_rmse_eV_A": None, "audited": False},
                              "steps": [{"step": 0, "action": "mlff", "force_mse_eV2_A2": None}]})
            self.assertEqual(rid, 1)
            export_json(db, dest)
            content = json.loads(dest.read_text())
            self.assertIsNone(content["steps"][0]["force_mse_eV2_A2"])
            self.assertEqual(content["steps"][0]["action"], "mlff")

    def test_offline_dqn_training(self):
        from dqn import save_transitions, train, policy_from_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            transitions = []
            rng = np.random.default_rng(10)
            for i in range(80):
                s = rng.normal(size=OBS_SIZE).astype(np.float32)
                a = i % 2
                r = float(-1 if a == 0 else -0.1)
                transitions.append((s, a, r, s * 0.9, i % 5 == 0))
            train_path = tmp / "train.npz"
            valid_path = tmp / "valid.npz"
            save_transitions(train_path, transitions[:60])
            save_transitions(valid_path, transitions[60:])
            cfg = {"device": "cpu", "seed": 10, "rl": {
                "hidden_width": 16, "learning_rate": 0.0003, "gamma": 0.95,
                "gradient_updates": 30, "batch_size": 8,
                "target_update_every": 10, "validate_every": 5,
                "early_stop_updates": 20, "minimum_improvement": 1e-5}}
            path = tmp / "q.pt"
            info = train(cfg, train_path, valid_path, path)
            self.assertTrue(path.is_file())
            self.assertGreater(len(info["history"]), 0)
            policy = policy_from_checkpoint(path, cfg)
            self.assertIn(policy(np.zeros(OBS_SIZE, dtype=np.float32), None), (0, 1))


if __name__ == "__main__":
    unittest.main()
