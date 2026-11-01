"""PRISM minimal research prototype. Requires numpy and torch.

Any molecular composition can be passed to the API (supported Z=1..36), but
accuracy on unseen chemistry is NOT established. 'high' is a learned proxy,
NOT DFT. Train on diverse molecules for any cross-molecule claims.
"""
import argparse
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Angstrom, eV, eV/Angstrom, amu, femtoseconds
ACCEL = 0.00964853322
KB = 8.617333262145e-5
MASS = {1: 1.008, 2: 4.003, 3: 6.94, 4: 9.012, 5: 10.81, 6: 12.011,
        7: 14.007, 8: 15.999, 9: 18.998, 10: 20.180, 11: 22.990,
        12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974, 16: 32.06,
        17: 35.45, 18: 39.948, 19: 39.098, 20: 40.078, 21: 44.956,
        22: 47.867, 23: 50.942, 24: 51.996, 25: 54.938, 26: 55.845,
        27: 58.933, 28: 58.693, 29: 63.546, 30: 65.38, 31: 69.723,
        32: 72.630, 33: 74.922, 34: 78.971, 35: 79.904, 36: 83.798}


def load_data(path, energy_unit='eV'):
    """NPZ must contain z[N], R[M,N,3], F[M,N,3], E[M].

    Also accepts a ZIP containing exactly ONE such NPZ. For multi-molecule
    training pass several NPZ paths to `train`, each with its own atom count.
    No implied units: pass --energy-unit kcal/mol if needed.
    """
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('.npz')]
            if len(names) != 1:
                raise ValueError('ZIP must contain exactly one NPZ. Extract and specify one explicitly.')
            with np.load(io.BytesIO(archive.read(names[0]))) as npz:
                raw = {k: npz[k] for k in ('z', 'R', 'F', 'E')}
    else:
        with np.load(path) as npz:
            raw = {k: npz[k] for k in ('z', 'R', 'F', 'E')}
    z = np.asarray(raw['z'], dtype=np.int64).reshape(-1)
    r = np.asarray(raw['R'], dtype=np.float32)
    f = np.asarray(raw['F'], dtype=np.float32)
    e = np.asarray(raw['E'], dtype=np.float32).reshape(-1)
    if r.ndim != 3 or r.shape[1:] != (len(z), 3) or f.shape != r.shape or len(e) != len(r):
        raise ValueError('Expected z[N], R[M,N,3], F[M,N,3], E[M]')
    if not set(map(int, z)).issubset(MASS):
        raise ValueError('Unsupported atomic number: supported elements Z=1..36')
    if not (np.isfinite(r).all() and np.isfinite(f).all() and np.isfinite(e).all()):
        raise ValueError('Data contain nonfinite values')
    if energy_unit not in ('eV', 'kcal/mol'):
        raise ValueError('energy_unit must be eV or kcal/mol')
    factor = 0.0433641153087705 if energy_unit == 'kcal/mol' else 1.
    return z, r, f * factor, e * factor


class Potential(nn.Module):
    """Small element-pair baseline; general I/O, NOT transferable chemistry.

    Energy is a sum of smooth pair functions. Forces are analytic gradients.
    Angular/bond-order effects are not represented. Do not interpret energy
    or MD output as validated for arbitrary molecules.
    """
    def __init__(self, basis=12, max_z=36):
        super().__init__()
        self.basis, self.max_z = basis, max_z
        self.weights = nn.Parameter(torch.zeros((max_z + 1) ** 2, basis))
        self.register_buffer('centers', torch.linspace(0.7, 5., basis))
        self.width = 1.5 * 4.3 / (basis - 1)

    def forward(self, z, xyz):
        z = torch.as_tensor(z, dtype=torch.long)
        xyz = torch.as_tensor(xyz, dtype=torch.float32)
        if xyz.ndim == 2:
            xyz = xyz[None]
        i, j = torch.triu_indices(len(z), len(z), offset=1)
        delta = xyz[:, j] - xyz[:, i]
        d = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-6)
        k = torch.minimum(z[i], z[j]) * (self.max_z + 1) + torch.maximum(z[i], z[j])
        pair_w = self.weights[k]
        g = torch.exp(-0.5 * ((d[..., None] - self.centers) / self.width) ** 2)
        energy = (g * pair_w).sum(dim=(-1, -2))
        dg = (g * pair_w * (-(d[..., None] - self.centers) / self.width ** 2)).sum(-1)
        pair_force = (dg / d)[..., None] * delta
        forces = torch.zeros_like(xyz)
        forces.index_add_(1, i, pair_force)
        forces.index_add_(1, j, -pair_force)
        return energy, forces

    @torch.no_grad()
    def predict(self, z, xyz):
        e, f = self(z, xyz)
        return float(e[0]), f[0].numpy()


def save_model(model, path):
    torch.save({'basis': model.basis, 'state': model.state_dict()}, path)


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Potential(state['basis'])
    model.load_state_dict(state['state'])
    return model.eval()


def train(paths, out, energy_unit='eV', epochs=20, max_frames=5000):
    """Train across any number of separate molecular NPZ datasets."""
    datasets = [load_data(p, energy_unit) for p in paths]
    rng = np.random.default_rng(12)
    # Frame-wise split is a smoke-test only. Production: split by trajectory / molecule.
    samples = []
    for z, r, f, e in datasets:
        for i in rng.choice(len(r), size=min(len(r), max_frames), replace=False):
            samples.append((z, r[i], f[i], float(e[i])))
    rng.shuffle(samples)
    if len(samples) < 10:
        raise ValueError('Need at least ten frames')
    split = max(1, int(len(samples) * .9))
    train_set, valid_set = samples[:split], samples[split:]
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    scores = {}
    for name, basis in [('cheap', 6), ('high_proxy', 24)]:
        model = Potential(basis)
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        for ep in range(epochs):
            random.Random(ep).shuffle(train_set)
            for z, r, force, energy in train_set:
                pred_e, pred_f = model(z, r)
                # Reference energies may have molecule-dependent zero offsets.
                # Train on forces; energy baseline is NOT calibrated.
                loss = ((pred_f[0] - torch.tensor(force)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            errors = [float(np.mean((model.predict(z, r)[1] - f) ** 2))
                      for z, r, f, _ in valid_set]
        scores[name] = float(np.sqrt(np.mean(errors)))
        save_model(model, out / f'{name}.pt')
    (out / 'training.json').write_text(json.dumps({
        'validation_force_rmse_eV_per_A': scores,
        'train_frames': len(train_set), 'validation_frames': len(valid_set),
        'note': 'High model is a learned proxy, not DFT. Frame split is not an independent chemistry test.'
    }, indent=2))
    print((out / 'training.json').read_text())


class Simulation:
    """Velocity-Verlet molecular simulation with two interchangeable force models.

    The proxy computes every step for training reward, even if cheap selected;
    recorded costs are NOT measured compute savings.
    """
    def __init__(self, cheap, high, z, start, steps=30, dt=.1, seed=0):
        self.cheap, self.high = cheap, high
        self.z = np.asarray(z, dtype=np.int64)
        self.start = np.asarray(start, dtype=np.float64)
        self.mass = np.asarray([MASS[int(k)] for k in z])[:, None]
        self.steps, self.dt = steps, dt
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.x = self.start.copy()
        # Thermally sampled velocities with center-of-mass translation removed.
        self.v = self.rng.normal(size=self.x.shape) * np.sqrt(
            KB * 80 / (self.mass * 103.642691))
        self.v -= np.average(self.v, axis=0, weights=self.mass[:, 0])
        self.force = self.cheap.predict(self.z, self.x)[1]
        self.previous_cheap = self.force.copy()
        self.t, self.last_action = 0, 0
        return self.observe()

    def observe(self):
        cheap = self.cheap.predict(self.z, self.x)[1]
        distance = np.linalg.norm(self.x[:, None] - self.x[None], axis=-1)
        np.fill_diagonal(distance, np.inf)
        return np.array([np.sqrt(np.mean(cheap ** 2)),
                         np.max(np.linalg.norm(cheap, axis=1)),
                         np.sqrt(np.mean((cheap - self.previous_cheap) ** 2)),
                         np.min(distance), np.sqrt(np.mean(self.v ** 2)),
                         self.last_action], dtype=np.float32)

    def step(self, action):
        if action not in (0, 1):
            raise ValueError('action must be 0 or 1')
        a0 = ACCEL * self.force / self.mass
        self.x += self.v * self.dt + .5 * a0 * self.dt ** 2
        _, cheap_f = self.cheap.predict(self.z, self.x)
        _, high_f = self.high.predict(self.z, self.x)
        selected = high_f if action else cheap_f
        force_error = float(np.sqrt(np.mean((selected - high_f) ** 2)))
        a1 = ACCEL * selected / self.mass
        self.v += .5 * (a0 + a1) * self.dt
        self.force = selected
        self.previous_cheap = cheap_f
        self.t += 1
        self.last_action = action
        obs = self.observe()
        unsafe = bool((not np.isfinite(self.x).all()) or obs[3] < .45 or
                      np.max(np.abs(self.x)) > 100.)
        cost = 20. if action else 1.  # assumed relative cost, NOT actual time
        reward = -force_error / .02 - .3 * cost / 20 - (5. if unsafe else 0.)
        return obs, reward, bool(unsafe or self.t >= self.steps), {
            'step': self.t, 'method': 'high_proxy' if action else 'cheap',
            'proxy_force_rmse_eV_per_A': force_error,
            'assumed_cost_units': cost, 'unsafe': unsafe,
            'coordinates_A': self.x.tolist()}


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(),
                                 nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def learn(env, out, episodes=100):
    """Minimal online DQN with target network, replay, and epsilon-greedy."""
    rng = np.random.default_rng(17)
    torch.manual_seed(17)
    q, target = QNet(), QNet()
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=0.0006)
    replay = []
    for ep in range(episodes):
        s = env.reset()
        done = False
        while not done:
            epsilon = max(.05, .9 * (1 - ep / max(episodes, 1)))
            with torch.no_grad():
                action = int(rng.integers(2)) if rng.random() < epsilon else int(
                    q(torch.tensor(s)[None]).argmax())
            ns, r, done, _ = env.step(action)
            replay.append((s, action, r, ns, float(done)))
            replay = replay[-5000:]
            s = ns
            if len(replay) < 32:
                continue
            batch = [replay[i] for i in rng.choice(len(replay), 32, replace=False)]
            states = torch.tensor(np.stack([x[0] for x in batch]))
            acts = torch.tensor([x[1] for x in batch]).long()
            rewards = torch.tensor([x[2] for x in batch], dtype=torch.float32)
            next_states = torch.tensor(np.stack([x[3] for x in batch]))
            dones = torch.tensor([x[4] for x in batch], dtype=torch.float32)
            pred = q(states).gather(1, acts[:, None]).flatten()
            with torch.no_grad():
                y = rewards + .98 * (1 - dones) * target(next_states).max(1).values
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 2.)
            opt.step()
        if ep % 5 == 0:
            target.load_state_dict(q.state_dict())
    torch.save(q.state_dict(), Path(out) / 'policy.pt')
    print('Saved policy.pt')


def run(env, policy_path):
    q = QNet()
    q.load_state_dict(torch.load(policy_path, map_location='cpu', weights_only=True))
    q.eval()
    s = env.reset()
    results = []
    done = False
    while not done:
        with torch.no_grad():
            action = int(q(torch.tensor(s)[None]).argmax())
        s, reward, done, info = env.step(action)
        info['reward'] = reward
        results.append(info)
    return results


def main():
    parser = argparse.ArgumentParser(description='Molecule-independent PRISM interface')
    parser.add_argument('command', choices=['train', 'train-rl', 'run', 'export'])
    parser.add_argument('--data', nargs='+', help='One or more NPZ datasets')
    parser.add_argument('--out', default='models')
    parser.add_argument('--unit', choices=['eV', 'kcal/mol'], default='eV')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--db', default='runs.sqlite')
    parser.add_argument('--run-id', type=int)
    parser.add_argument('--json', default='llm_export.json')
    args = parser.parse_args()
    if args.command == 'export':
        from storage import export_run
        print(json.dumps(export_run(args.db, args.run_id, args.json), indent=2))
        return
    if not args.data:
        parser.error('--data is required')
    if args.command == 'train':
        train(args.data, args.out, energy_unit=args.unit, epochs=args.epochs)
        return
    z, xyz, _, _ = load_data(args.data[0], args.unit)
    if not 0 <= args.frame < len(xyz):
        parser.error('--frame out of range')
    out = Path(args.out)
    env = Simulation(load_model(out / 'cheap.pt'), load_model(out / 'high_proxy.pt'),
                     z, xyz[args.frame], steps=args.steps)
    if args.command == 'train-rl':
        learn(env, out, args.episodes)
    else:
        from storage import store_run, export_run
        result = run(env, out / 'policy.pt')
        run_id = store_run(args.db, {'frame': args.frame,
                         'data': str(args.data[0]), 'high_method': 'ML_PROXY_NOT_DFT'}, result)
        print(json.dumps(export_run(args.db, run_id, args.json)['summary'], indent=2))


if __name__ == '__main__':
    main()
