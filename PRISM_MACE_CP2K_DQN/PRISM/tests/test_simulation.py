"""Simulator control-flow tests with a tiny stand-in for unavailable ASE/CP2K.

These do NOT validate real CP2K or MACE; they validate step updates, audit
isolation, known/unknown force errors, and counterfactual reward provenance.
"""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from engines import simulate


class TinyAtoms:
    def __init__(self, numbers, positions, pbc):
        self.numbers = np.asarray(numbers)
        self.positions = np.asarray(positions, dtype=float)
        self.momenta = np.zeros_like(self.positions)
        self.calc = None
        self.cell = None

    def __len__(self): return len(self.numbers)
    def copy(self):
        other = TinyAtoms(self.numbers.copy(), self.positions.copy(), [False] * 3)
        other.momenta = self.momenta.copy()
        other.cell = self.cell
        return other
    def set_cell(self, cell): self.cell = cell
    def set_positions(self, xyz): self.positions = np.asarray(xyz).copy()
    def get_positions(self): return self.positions.copy()
    def get_masses(self): return np.ones(len(self))
    def get_atomic_numbers(self): return self.numbers.copy()
    def get_velocities(self): return self.momenta.copy()
    def get_momenta(self): return self.momenta.copy()
    def set_momenta(self, momentum): self.momenta = np.asarray(momentum).copy()
    def get_kinetic_energy(self): return float((self.momenta ** 2).sum() / 2)
    def get_forces(self): return self.calc.factor * -self.positions
    def get_potential_energy(self): return float(self.calc.factor * (self.positions ** 2).sum() / 2)


class FakeCalc:
    def __init__(self, factor): self.factor = factor
    def __enter__(self): return self
    def __exit__(self, *args): pass


def initialize(atoms, temperature_K, rng):
    # Deterministic, nonzero initial momenta without depending on external ASE.
    atoms.set_momenta(np.full_like(atoms.positions, 0.1))


class SimulationTests(unittest.TestCase):
    def test_audit_does_not_leak_and_positions_change(self):
        ase = types.ModuleType('ase')
        ase.Atoms = TinyAtoms
        ase.units = types.SimpleNamespace(fs=1.0, kB=1.0)
        asemd = types.ModuleType('ase.md')
        distribution = types.ModuleType('ase.md.velocitydistribution')
        distribution.MaxwellBoltzmannDistribution = initialize
        registry = {'ase': ase, 'ase.md': asemd, 'ase.md.velocitydistribution': distribution}
        cfg = {
            'seed': 1, 'output_dir': '/tmp/unused',
            'systems_file': '/nonexistent',
            'chemistry': {'explicit_assumption': {'charge': 0, 'multiplicity': 1,
                                                  'pbc': [False, False, False]}, 'vacuum_margin_A': 8.0},
            'cp2k': {'max_atoms': 80},
            'simulation': {'use_source_temperature': False, 'temperature_K': 300,
                           'timestep_fs': 0.1, 'max_step_displacement_A': 0.4,
                           'max_force_eV_A': 250.0, 'min_pair_distance_A': 0.45},
            'rl': {'force_scale_eV_A': 10.0},
            'reward': {'precision_weight': 1.0, 'cost_weight': 0.1, 'instability_weight': 2.0,
                       'mse_scale': 1.0, 'mse_clip': 20.0, 'mlff_cost': 0.02, 'dft_cost': 1.0}
        }
        frame = {'z': np.array([1, 1]), 'R': np.array([[0, 0, 0], [2, 0, 0]], dtype=float),
                 'molecule': 'spice/h2', 'temperature_K': None}
        observed = []
        def cheap_choice(obs, _forces):
            observed.append(obs.copy())
            return 0
        cheap_choice.name = 'always-mlff'
        def expensive_choice(obs, _forces):
            return 1
        expensive_choice.name = 'always-dft'
        with patch.dict(sys.modules, registry), patch('engines.make_cp2k', return_value=FakeCalc(0.2)), \
             patch('engines.get_system', return_value={'charge': 0, 'multiplicity': 1,
                                                      'pbc': [False, False, False]}):
            cheap = simulate(cfg, frame, FakeCalc(0.1), cheap_choice, audit=True,
                             seed=10, steps=3)
            self.assertEqual(cheap['summary']['dft_selected'], 0)
            self.assertEqual(cheap['summary']['dft_audits'], 3)
            self.assertEqual(len(cheap['transitions']), 3)
            self.assertGreater(cheap['summary']['force_rmse_eV_A'], 0)
            self.assertTrue(all(o[10] == 0.0 for o in observed))  # no hidden DFT gap
            self.assertFalse(np.array_equal(cheap['positions'][0], cheap['positions'][-1]))
            high = simulate(cfg, frame, FakeCalc(0.1), expensive_choice, audit=False,
                            seed=10, steps=3)
            self.assertEqual(high['summary']['dft_selected'], 3)
            self.assertIsNone(high['summary']['force_rmse_eV_A'])  # no audit aggregate
            bare = simulate(cfg, frame, FakeCalc(0.1), cheap_choice, audit=False,
                            seed=10, steps=2)
            self.assertIsNone(bare['steps'][0]['force_mse_eV2_A2'])
            self.assertIsNone(bare['steps'][0]['reward'])


if __name__ == '__main__':
    unittest.main()
