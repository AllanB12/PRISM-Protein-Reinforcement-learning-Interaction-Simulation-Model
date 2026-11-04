"""PRISM compact ML-force / RL molecular-dynamics prototype.

Input: --root points at an extracted dataset directory or its ZIP archive.
The higher-accuracy action is a LEARNED PROXY, never an actual DFT calculation.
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

# Units: Angstrom, eV, eV/Angstrom, amu, fs
ACCEL = 0.00964853322
KB = 8.617333262145e-5
MASS = {1: 1.008, 2: 4.003, 3: 6.94, 4: 9.012, 5: 10.81, 6: 12.011,
        7: 14.007, 8: 15.999, 9: 18.998, 10: 20.180, 11: 22.990,
        12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974, 16: 32.06,
        17: 35.45, 18: 39.948, 19: 39.098, 20: 40.078, 21: 44.956,
        22: 47.867, 23: 50.942, 24: 51.996, 25: 54.938, 26: 55.845,
        27: 58.933, 28: 58.693, 29: 63.546, 30: 65.38, 31: 69.723,
        32: 72.630, 33: 74.922, 34: 78.971, 35: 79.904, 36: 83.798}


def device_for(requested):
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Install a CUDA-enabled PyTorch build.')
    return torch.device('cuda' if requested == 'auto' and torch.cuda.is_available() else
                        'cpu' if requested == 'auto' else requested)


def discover(root, variant='auto', size='10k'):
    """Find training NPZ files for MD17, MD22, and water, including contiguous variants.

    Each unique (dataset family, molecule) contributes one training file.
    `auto` prefers contiguous variants and the requested dataset size.
    """
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f'Dataset root does not exist: {root}')
    if root.is_file() and root.suffix.lower() == '.zip':
        with zipfile.ZipFile(root) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith('.npz')]
        locator = lambda name: (root, name)
    elif root.is_dir():
        names = [str(p.relative_to(root)).replace('\\', '/') for p in root.rglob('*.npz')]
        locator = lambda name: (root / name, None)
    elif root.is_file() and root.suffix.lower() == '.npz':
        return [(root.stem, (root, None))]
    else:
        raise ValueError('Use a dataset directory, ZIP file, or NPZ file.')

    families = ('md17', 'md22', 'water')
    variants = tuple(f'contiguous-{f}' for f in families) + families
    if variant != 'auto' and variant not in variants:
        raise ValueError(f'Unknown variant: {variant}')

    selected = {}
    for name in names:
        parts = name.replace('\\', '/').split('/')
        low = [part.lower() for part in parts]
        matches = [(i, part) for i, part in enumerate(low) if part in variants and i + 4 < len(parts) and low[i + 3] == 'train']
        if not matches:
            continue
        i, directory = matches[0]
        if i + 1 >= len(parts) or low[-2:] != ['train', 'nequip_npz.npz']:
            continue  # Never train using validation or test splits.
        if variant != 'auto' and directory != variant:
            continue
        family = directory.removeprefix('contiguous-')
        molecule = parts[i + 1]
        if len(parts) < i + 5:
            continue
        dataset_size = low[i + 2]
        key = f'{family}/{molecule}'
        priority = (0 if directory.startswith('contiguous-') else 1,
                    0 if dataset_size == size.lower() else 1, name)
        if key not in selected or priority < selected[key][0]:
            selected[key] = (priority, locator(name))
    if not selected:
        raise ValueError(f'No matching train/nequip_npz.npz files found under {root}')
    return [(key, selected[key][1]) for key in sorted(selected)]


def load_data(source, energy_unit='eV'):
    """Load z[N], R[M,N,3], F[M,N,3], E[M] from a file or (ZIP, member) pair."""
    path, member = source if isinstance(source, tuple) else (Path(source), None)
    if member:
        with zipfile.ZipFile(path) as archive:
            with np.load(io.BytesIO(archive.read(member))) as f:
                raw = {k: f[k] for k in ('z', 'R', 'F', 'E')}
    else:
        with np.load(path) as f:
            raw = {k: f[k] for k in ('z', 'R', 'F', 'E')}
    z = np.asarray(raw['z'], np.int64).reshape(-1)
    x = np.asarray(raw['R'], np.float32)
    force = np.asarray(raw['F'], np.float32)
    energy = np.asarray(raw['E'], np.float32).reshape(-1)
    if x.ndim != 3 or x.shape[1:] != (len(z), 3) or force.shape != x.shape or len(energy) != len(x):
        raise ValueError('Expected z[N], R[M,N,3], F[M,N,3], E[M]')
    if not set(map(int, z)).issubset(MASS):
        raise ValueError('Elements must be atomic numbers Z=1..36')
    if not all(np.isfinite(a).all() for a in (x, force, energy)):
        raise ValueError('Dataset contains nonfinite values')
    if energy_unit not in ('eV', 'kcal/mol'):
        raise ValueError('Unsupported unit')
    factor = 0.0433641153087705 if energy_unit == 'kcal/mol' else 1.0
    return z, x, force * factor, energy * factor


class Potential(nn.Module):
    """Simple radial pair potential. Fast code prototype, NOT reliable molecular chemistry."""
    def __init__(self, basis=12, max_z=36):
        super().__init__()
        self.basis, self.max_z = basis, max_z
        self.weights = nn.Parameter(torch.zeros((max_z + 1) ** 2, basis))
        self.register_buffer('centers', torch.linspace(.7, 5., basis))
        self.width = 1.5 * 4.3 / (basis - 1)

    def forward(self, z, xyz):
        z = torch.as_tensor(z, dtype=torch.long, device=self.weights.device)
        xyz = torch.as_tensor(xyz, dtype=torch.float32, device=self.weights.device)
        if xyz.ndim == 2:
            xyz = xyz[None]
        i, j = torch.triu_indices(len(z), len(z), offset=1, device=xyz.device)
        delta = xyz[:, j] - xyz[:, i]
        d = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-6)
        k = torch.minimum(z[i], z[j]) * (self.max_z + 1) + torch.maximum(z[i], z[j])
        g = torch.exp(-.5 * ((d[..., None] - self.centers) / self.width) ** 2)
        pair_w = self.weights[k]
        energy = (g * pair_w).sum((-1, -2))
        dg = (g * pair_w * (-(d[..., None] - self.centers) / self.width ** 2)).sum(-1)
        pair_force = (dg / d)[..., None] * delta
        forces = torch.zeros_like(xyz)
        forces.index_add_(1, i, pair_force)
        forces.index_add_(1, j, -pair_force)
        return energy, forces

    @torch.no_grad()
    def predict(self, z, xyz):
        e, f = self(z, xyz)
        return float(e[0].item()), f[0].detach().cpu().numpy()


def save_model(model, path):
    torch.save({'basis': model.basis, 'state': model.state_dict()}, path)


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Potential(state['basis'])
    model.load_state_dict(state['state'])
    return model.to(device).eval()


def train(datasets, out, device, epochs=15, max_frames=2000, batch_size=64, energy_unit="eV"):
    """Train with batches of geometries sharing atom counts, across all discovered molecules."""
    rng = np.random.default_rng(12)
    prepared = []
    for name, source in datasets:
        z, x, f, _ = load_data(source, energy_unit)
        indices = rng.permutation(len(x))[:max_frames]
        cutoff = max(1, int(.9 * len(indices)))
        if cutoff == len(indices):
            raise ValueError('Need at least 2 frames per molecule for validation')
        prepared.append((name, torch.tensor(z, device=device),
                         torch.tensor(x[indices], device=device),
                         torch.tensor(f[indices], device=device), cutoff))
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, basis in [('cheap', 6), ('high_proxy', 24)]:
        model = Potential(basis).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        for epoch in range(epochs):
            for _, z, xyz, forces, cutoff in random.sample(prepared, len(prepared)):
                for ids in torch.randperm(cutoff, device=device).split(batch_size):
                    _, predicted = model(z, xyz[ids])
                    loss = (predicted - forces[ids]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        with torch.no_grad():
            mse = [float((model(z, xyz[cutoff:])[1] - forces[cutoff:]).square().mean())
                   for _, z, xyz, forces, cutoff in prepared]
        scores[name] = float(np.sqrt(np.mean(mse)))
        save_model(model, out / f'{name}.pt')
    report = {'device': str(device), 'molecules': [x[0] for x in prepared],
              'validation_force_rmse_eV_per_A': scores,
              'note': 'Frame-wise validation only. High model is a proxy, NOT DFT.'}
    (out / 'training.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


class Simulation:
    """Velocity-Verlet with two ML forces. Proxy evaluated every step for reward."""
    def __init__(self, cheap, high, z, start, steps=30, dt=.1, seed=0):
        self.cheap, self.high = cheap, high
        self.z = np.asarray(z, np.int64)
        self.start = np.asarray(start, np.float64)
        self.mass = np.asarray([MASS[int(v)] for v in z])[:, None]
        self.steps, self.dt = steps, dt
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.x = self.start.copy()
        self.v = self.rng.normal(size=self.x.shape) * np.sqrt(KB * 80 / (self.mass * 103.642691))
        self.v -= np.average(self.v, axis=0, weights=self.mass[:, 0])
        self.force = self.cheap.predict(self.z, self.x)[1]
        self.previous_cheap = self.force.copy()
        self.t, self.last_action = 0, 0
        return self.observe()

    def observe(self):
        cheap = self.cheap.predict(self.z, self.x)[1]
        d = np.linalg.norm(self.x[:, None] - self.x[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        return np.array([np.sqrt(np.mean(cheap ** 2)),
                         np.max(np.linalg.norm(cheap, axis=1)),
                         np.sqrt(np.mean((cheap - self.previous_cheap) ** 2)),
                         np.min(d), np.sqrt(np.mean(self.v ** 2)),
                         self.last_action], dtype=np.float32)

    def step(self, action):
        if action not in (0, 1):
            raise ValueError('action must be 0 or 1')
        a0 = ACCEL * self.force / self.mass
        self.x += self.v * self.dt + .5 * a0 * self.dt ** 2
        _, cheap_force = self.cheap.predict(self.z, self.x)
        _, proxy_force = self.high.predict(self.z, self.x)
        selected = proxy_force if action else cheap_force
        error = float(np.sqrt(np.mean((selected - proxy_force) ** 2)))
        self.v += .5 * (a0 + ACCEL * selected / self.mass) * self.dt
        self.force, self.previous_cheap = selected, cheap_force
        self.t += 1
        self.last_action = action
        obs = self.observe()
        unsafe = bool(not np.isfinite(self.x).all() or obs[3] < .45 or
                      np.max(np.abs(self.x)) > 100.)
        cost = 20. if action else 1.
        reward = -error / .02 - .3 * cost / 20 - (5. if unsafe else 0.)
        return obs, reward, bool(unsafe or self.t >= self.steps), {
            'step': self.t, 'method': 'high_proxy' if action else 'cheap',
            'proxy_force_rmse_eV_per_A': error, 'assumed_cost_units': cost,
            'unsafe': unsafe, 'coordinates_A': self.x.tolist()}


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(),
                                 nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def learn(envs, out, device, episodes=100):
    """DQN train across randomized initial frames/molecules."""
    rng = np.random.default_rng(17)
    torch.manual_seed(17)
    q, target = QNet().to(device), QNet().to(device)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=.0006)
    replay = []
    for ep in range(episodes):
        env = envs[int(rng.integers(len(envs)))]
        s, done = env.reset(), False
        while not done:
            epsilon = max(.05, .9 * (1 - ep / max(episodes, 1)))
            with torch.no_grad():
                action = int(rng.integers(2)) if rng.random() < epsilon else int(
                    q(torch.as_tensor(s, device=device)[None]).argmax())
            ns, reward, done, _ = env.step(action)
            replay.append((s, action, reward, ns, float(done)))
            replay = replay[-5000:]
            s = ns
            if len(replay) < 32:
                continue
            batch = [replay[i] for i in rng.choice(len(replay), 32, replace=False)]
            states = torch.as_tensor(np.stack([b[0] for b in batch]), device=device)
            acts = torch.tensor([b[1] for b in batch], device=device).long()
            rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
            next_states = torch.as_tensor(np.stack([b[3] for b in batch]), device=device)
            dones = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)
            pred = q(states).gather(1, acts[:, None]).flatten()
            with torch.no_grad():
                target_value = rewards + .98 * (1 - dones) * target(next_states).max(1).values
            loss = nn.functional.smooth_l1_loss(pred, target_value)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 2.)
            opt.step()
        if ep % 5 == 0:
            target.load_state_dict(q.state_dict())
    torch.save(q.cpu().state_dict(), out / 'policy.pt')
    print(f'Saved {out / "policy.pt"}')


def run(env, path, device):
    q = QNet().to(device)
    q.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    q.eval()
    s, done, results = env.reset(), False, []
    while not done:
        with torch.no_grad():
            action = int(q(torch.as_tensor(s, device=device)[None]).argmax())
        s, reward, done, info = env.step(action)
        info['reward'] = reward
        results.append(info)
    return results


def main():
    p = argparse.ArgumentParser(description='PRISM: generic dataset-root molecular RL prototype')
    p.add_argument('command', choices=['list', 'train', 'train-rl', 'run', 'export'])
    p.add_argument('--root', help='Extracted dataset root or original dataset .zip')
    p.add_argument('--variant', default='auto', choices=['auto', 'md17', 'md22', 'water', 'contiguous-md17', 'contiguous-md22', 'contiguous-water'], help='auto discovers all families and prefers contiguous')
    p.add_argument('--size', default='10k', help='Preferred dataset size')
    p.add_argument('--molecule', help='Select a molecule (e.g. md17/aspirin or aspirin)')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--out', default='models')
    p.add_argument('--unit', choices=['eV', 'kcal/mol'], default='eV')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-frames', type=int, default=2000)
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--db', default='runs.sqlite')
    p.add_argument('--run-id', type=int)
    p.add_argument('--json', default='llm_export.json')
    args = p.parse_args()
    if args.command == 'export':
        from storage import export_run
        print(json.dumps(export_run(args.db, args.run_id, args.json)['summary'], indent=2))
        return
    if not args.root:
        p.error('--root is required')
    datasets = discover(args.root, args.variant, args.size)
    print('Discovered:', ', '.join(n for n, _ in datasets))
    if args.command == 'list':
        for name, source in datasets:
            print(f'  {name}: {source[1] or source[0]}')
        return
    device = device_for(args.device)
    print('Device:', device)
    out = Path(args.out)
    if args.command == 'train':
        # Validate and convert units once at load time; for this dataset family units are eV.
        train(datasets, out, device, args.epochs, args.max_frames, args.batch_size, args.unit)
        return
    cheap = load_model(out / 'cheap.pt', device)
    high = load_model(out / 'high_proxy.pt', device)
    if args.command == 'train-rl':
        envs = []
        for _, source in datasets:
            z, coords, _, _ = load_data(source, args.unit)
            for frame in np.linspace(0, len(coords) - 1, num=min(10, len(coords)), dtype=int):
                envs.append(Simulation(cheap, high, z, coords[frame], steps=args.steps, seed=int(frame)))
        learn(envs, out, device, args.episodes)
    else:
        choices = [(name, source) for name, source in datasets
                   if args.molecule is None or name.lower() == args.molecule.lower()
                   or name.split('/', 1)[-1].lower() == args.molecule.lower()]
        if not choices:
            p.error(f'Unknown molecule: {args.molecule}. Run list to see options.')
        if args.molecule and len(choices) > 1:
            p.error(f'Ambiguous molecule: {args.molecule}. Choose one of: {", ".join(name for name, _ in choices)}')
        chosen = choices[0]
        name, source = chosen
        z, coords, _, _ = load_data(source, args.unit)
        if not 0 <= args.frame < len(coords):
            p.error('--frame out of range')
        env = Simulation(cheap, high, z, coords[args.frame], steps=args.steps)
        from storage import store_run, export_run
        results = run(env, out / 'policy.pt', device)
        run_id = store_run(args.db, {'molecule': name, 'frame': args.frame,
                           'source': str(source[1] or source[0]),
                           'high_method': 'ML_PROXY_NOT_DFT'}, results)
        print(json.dumps(export_run(args.db, run_id, args.json)['summary'], indent=2))


if __name__ == '__main__':
    main()
