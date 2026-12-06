"""Compact Double-DQN for a fixed-length, molecule-independent observation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from engines import OBS_SIZE, resolve_device


class QNetwork(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(OBS_SIZE, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))

    def forward(self, x):
        return self.layers(x)


def policy_from_checkpoint(path: str | Path, config: dict):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if int(ckpt.get("obs_size", OBS_SIZE)) != OBS_SIZE:
        raise ValueError(f"{path} was trained on {ckpt['obs_size']} features; this code uses "
                         f"{OBS_SIZE}. Retrain with train-dqn.")
    net = QNetwork(int(ckpt["width"]))
    net.load_state_dict(ckpt["state_dict"])
    device = resolve_device(config["device"])
    net = net.to(device).eval()

    def choose(observation, _cheap_forces):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(observation, dtype=np.float32)).to(device)
            return int(net(x).argmax().item())

    choose.name = Path(path).stem
    return choose


class ErrorModel(nn.Module):
    """Same network as QNetwork with one output: the cheap model's force RMSE at this step."""
    def __init__(self, width: int = 128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(OBS_SIZE, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def train_error_model(config: dict, train_paths, valid_paths, destination: Path):
    """Supervised baseline for the DQN: predict the per-step force error from the same
    observation, on the same audited transitions, then call DFT when the prediction exceeds a
    threshold. If RL only learned a better error predictor, this matches it."""
    c = config["rl"]
    device = resolve_device(config["device"])
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    def xy(paths):
        d = read_arrays(paths)
        if "mse" not in d:
            raise ValueError("Transitions lack raw errors; re-collect with this version")
        x = torch.as_tensor(d["s"], dtype=torch.float32, device=device)
        y = torch.as_tensor(np.sqrt(np.maximum(d["mse"], 0.0)), dtype=torch.float32, device=device)
        return x, y

    (x, y), (vx, vy) = xy(train_paths), xy(valid_paths)
    width = int(c["hidden_width"])
    net = ErrorModel(width).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(c.get("regressor_learning_rate", 1e-3)))
    loss_func = nn.MSELoss()
    best, history = float("inf"), []
    destination.parent.mkdir(parents=True, exist_ok=True)
    for update in range(1, int(c["gradient_updates"]) + 1):
        net.train()
        idx = torch.randint(len(x), (int(c["batch_size"]),), device=device)
        loss = loss_func(net(x[idx]), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % int(c["validate_every"]) == 0:
            net.eval()
            with torch.no_grad():
                score = float(loss_func(net(vx), vy))
            history.append({"update": update, "valid_mse": score})
            if score < best:   # a fixed target, unlike the Bellman loss, so the minimum is meaningful
                best = score
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                            "width": width, "obs_size": OBS_SIZE}, destination)
    with torch.no_grad():
        constant = float(loss_func(torch.full_like(vy, float(y.mean())), vy))
    return {"best_valid_mse": best, "valid_mse_predicting_train_mean": constant,
            "train_samples": len(x), "valid_samples": len(vx), "history": history}


def error_model_from_checkpoint(path: str | Path, config: dict):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if int(ckpt.get("obs_size", OBS_SIZE)) != OBS_SIZE:
        raise ValueError(f"{path} was trained on {ckpt['obs_size']} features; retrain with train-regressor.")
    net = ErrorModel(int(ckpt["width"]))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    def predict(observation):
        with torch.no_grad():
            return float(net(torch.as_tensor(np.asarray(observation, dtype=np.float32))))

    def predict_many(observations):
        with torch.no_grad():
            return net(torch.as_tensor(np.asarray(observations, dtype=np.float32))).numpy()

    predict.many = predict_many
    return predict


def save_transitions(path: str | Path, transitions, **extras):
    """extras: per-transition arrays such as mse, unsafe, step, traj (see prism.collect)."""
    if not transitions:
        raise ValueError("Cannot save empty transition set")
    s, a, r, s2, done = zip(*transitions)
    for key, values in extras.items():
        if len(values) != len(s):
            raise ValueError(f"extra '{key}' has {len(values)} entries for {len(s)} transitions")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, s=np.asarray(s, dtype=np.float32),
                        a=np.asarray(a, dtype=np.int64), r=np.asarray(r, dtype=np.float32),
                        s2=np.asarray(s2, dtype=np.float32), done=np.asarray(done, dtype=np.float32),
                        **{k: np.asarray(v) for k, v in extras.items()})


def read_arrays(paths) -> dict[str, np.ndarray]:
    """Concatenate one or more transition files (e.g. collection shards)."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not paths:
        raise FileNotFoundError("No transition files given")
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            parts.append({k: data[k].copy() for k in data.files})
    keys = set.intersection(*(set(p) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def recompute_rewards(arrays: dict, config: dict) -> np.ndarray:
    """Rewards under config["reward"] from the stored raw ingredients (same formula as
    engines.reward). Lets one set of DFT-audited data serve every cost weight in a sweep."""
    c = config["reward"]
    mse = arrays["mse"] / float(c["mse_scale"])
    if c.get("mse_clip") is not None:
        mse = np.minimum(mse, float(c["mse_clip"]))
    a = arrays["a"]
    error = np.where(a == 1, 0.0, mse)
    cost = np.where(a == 1, float(c["dft_cost"]), float(c["mlff_cost"]))
    return (-float(c["precision_weight"]) * error - float(c["cost_weight"]) * cost
            - float(c["instability_weight"]) * arrays["unsafe"].astype(float)).astype(np.float32)


def load_transitions(paths, device, config: dict | None = None):
    data = read_arrays(paths)
    if config is not None and "mse" in data and "unsafe" in data:
        data["r"] = recompute_rewards(data, config)
    s, a, r, s2, done = (torch.as_tensor(data[k], device=device) for k in ("s", "a", "r", "s2", "done"))
    if s.ndim != 2 or s.shape[1] != OBS_SIZE or s2.shape != s.shape or len(a) != len(s):
        raise ValueError(f"Wrong transition shapes in {path}")
    if not torch.isfinite(s).all() or not torch.isfinite(r).all():
        raise ValueError(f"Nonfinite replay data in {path}")
    return s, a.long(), r.float(), s2, done.float()


def save(q, width: int, destination: Path):
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in q.state_dict().items()},
                "width": width, "obs_size": OBS_SIZE}, destination)


def train(config: dict, train_path, valid_path, destination: Path):
    """Double-DQN fitted to audited transitions; validation molecules are unseen.

    This is OFFLINE DQN. It is not proof that the resulting policy is safe or
    more efficient; out-of-distribution actions remain a risk, hence test rollouts.
    """
    c = config["rl"]
    device = resolve_device(config["device"])
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = load_transitions(train_path, device, config)
    validation = load_transitions(valid_path, device, config)
    if len(dataset[0]) < 2 or len(validation[0]) < 1:
        raise ValueError("Not enough replay transitions")
    width = int(c["hidden_width"])
    q = QNetwork(width).to(device)
    target = QNetwork(width).to(device)
    target.load_state_dict(q.state_dict())
    optimizer = torch.optim.Adam(q.parameters(), lr=float(c["learning_rate"]))
    loss_func = nn.SmoothL1Loss()
    n, best, last_improvement = len(dataset[0]), float("inf"), 0
    # "last": train for exactly gradient_updates and keep the final network. The held-out Bellman
    # loss is measured against a moving target network, so its minimum is a poor stopping signal.
    keep_best = c.get("checkpoint", "best_loss") == "best_loss"
    history = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    for update in range(1, int(c["gradient_updates"]) + 1):
        q.train()
        indices = torch.randint(n, (int(c["batch_size"]),), device=device)
        s, a, r, s2, done = (x[indices] for x in dataset)
        with torch.no_grad():
            best_next_action = q(s2).argmax(dim=1, keepdim=True)
            best_next_q = target(s2).gather(1, best_next_action).squeeze(1)
            y = r + float(c["gamma"]) * (1.0 - done) * best_next_q
        estimated = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = loss_func(estimated, y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 5.0)
        optimizer.step()
        if update % int(c["target_update_every"]) == 0:
            target.load_state_dict(q.state_dict())
        if update % int(c["validate_every"]) == 0:
            q.eval()
            with torch.no_grad():
                vs, va, vr, vs2, vd = validation
                next_actions = q(vs2).argmax(dim=1, keepdim=True)
                vtargets = vr + float(c["gamma"]) * (1-vd) * target(vs2).gather(1, next_actions).squeeze(1)
                score = float(loss_func(q(vs).gather(1, va.unsqueeze(1)).squeeze(1), vtargets))
            history.append({"update": update, "heldout_bellman_loss": score})
            if score + float(c["minimum_improvement"]) < best:
                best, last_improvement = score, update
                if keep_best:
                    save(q, width, destination)
            elif keep_best and update - last_improvement >= int(c["early_stop_updates"]):
                break
    if not keep_best:
        save(q, width, destination)
    if not destination.is_file():
        raise RuntimeError("No DQN checkpoint was saved. Check validate_every and gradient_updates.")
    return {"best_heldout_bellman_loss": best, "last_update": update, "checkpoint": c.get("checkpoint", "best_loss"),
            "train_samples": len(dataset[0]), "valid_samples": len(validation[0]), "history": history}
