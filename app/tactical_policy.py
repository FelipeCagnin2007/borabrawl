"""Compact learned scorer for alternatives that have already passed combat checks."""

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from circuit_episodes import KINDS
from circuit_rules import EVENTS


MODE_ORDER = tuple(EVENTS)
FEATURES = len(MODE_ORDER) + 15 + 6 * 2
LAYERS = ((FEATURES, 32), (32,), (32, 16), (16,), (16, 1), (1,))
MIN_SCORE = .58


def _distance(origin, other, tile):
    return min(math.dist(origin, other) / (tile * 12), 1.0) if other else 1.0


def _describe(view, action, tile, enemy):
    x, y = view.own.position
    move = action.move or (x, y)
    return (max(-1.0, min(1.0, (move[0] - x) / (tile * 8))),
            max(-1.0, min(1.0, (move[1] - y) / (tile * 8))),
            _distance((x, y), action.target, tile),
            _distance(move, enemy.position if enemy else None, tile),
            KINDS.get(action.action, 0) / max(KINDS.values()),
            int(action.objective_priority))


def features(mode, view, baseline, candidate, tile):
    own = view.own
    enemy = min(view.enemies, key=lambda rival: math.dist(own.position, rival.position), default=None)
    ally = min(view.allies, key=lambda friend: math.dist(own.position, friend.position), default=None)
    reaches = [profile.attack.reach for profile in own.profiles if profile.attack is not None]
    inputs = [int(mode == name) for name in MODE_ORDER]
    inputs.extend((
        own.fraction if own.fraction is not None else -1,
        min(1.0, own.ammo[0] / 3) if own.ammo else -1,
        int(own.super == "ready"), min(1.0, own.cubes / 10), int(own.taking_damage),
        min(1.0, len(view.enemies) / 3), min(1.0, len(view.allies) / 2),
        _distance(own.position, enemy.position if enemy else None, tile),
        enemy.fraction if enemy and enemy.fraction is not None else -1,
        int(enemy is not None and enemy.super == "ready"),
        _distance(own.position, ally.position if ally else None, tile),
        ally.fraction if ally and ally.fraction is not None else -1,
        max(-1, min(1, (view.score[0] - view.score[1]) / 10)) if view.score else 0,
        min(view.seconds / 120, 1) if view.seconds is not None else -1,
        min(reaches, default=0) / 12,
    ))
    return np.asarray([*inputs, *_describe(view, baseline, tile, enemy),
                       *_describe(view, candidate, tile, enemy)], dtype=np.float32)


def eligible(mode, view, alternative, baseline, tile, clear, walk, *, escape=None, protected=False):
    own = view.own
    if (alternative is baseline or mode not in EVENTS or protected or escape is not None
            or own.fraction is None or own.fraction < .45 or own.ammo is None
            or own.taking_damage or baseline.retreat):
        return False
    if alternative.move is not None and not walk(own.position, alternative.move):
        return False
    if alternative.action == "hold":
        return alternative.move is not None or baseline.move is not None
    ability, target = alternative.ability, alternative.target
    return bool(ability and target
                and ((alternative.action == "super" and own.super == "ready")
                     or (alternative.action in {"attack", "stream", "charge"} and own.ammo[0] >= 1))
                and math.dist(own.position, target) <= tile * (ability.reach + .15)
                and (ability.pierces or ability.aim in {"lob", "jump", "self"} or clear(own.position, target)))


@dataclass(frozen=True)
class TacticalModel:
    version: str
    weights: tuple

    def score(self, vector):
        first, bias1, second, bias2, last, bias3 = self.weights
        latent = np.maximum(0, np.maximum(0, vector @ first + bias1) @ second + bias2)
        value = float((latent @ last + bias3)[0])
        return 1.0 / (1.0 + math.exp(-max(-30, min(30, value))))


def load_model(path):
    if path is None:
        return None
    try:
        payload = path.read_bytes() if path.stat().st_size <= 64 * 1024 else b""
        if not payload:
            return None
        from io import BytesIO

        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            weights = tuple(archive[f"layer{index}"] for index in range(len(LAYERS)))
        if any(array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all()
               for array, shape in zip(weights, LAYERS)):
            return None
        return TacticalModel(sha256(payload).hexdigest()[:20], weights)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def save_model(directory, weights):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(suffix=".npz", dir=directory, delete=False) as output:
            tmp = Path(output.name)
            np.savez_compressed(output, **{f"layer{index}": array for index, array in enumerate(weights)})
        model = load_model(tmp)
        if model is None:
            raise ValueError("Pesos táticos inválidos.")
        destination = directory / f"{model.version}.npz"
        tmp.replace(destination)
        return destination
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def train_model(examples, directory, *, seed):
    """Fit labels from paired simulations and hold out complete source matches."""
    import torch
    from torch import nn

    groups = {group for group, _, _ in examples}
    validation = set(sorted(groups)[::5])
    training = [(vector, label) for group, vector, label in examples if group not in validation]
    testing = [(vector, label) for group, vector, label in examples if group in validation]
    if len(groups) < 16 or len(training) < 70 or len(testing) < 15 or len({label for _, label in training}) != 2:
        return None
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    network = nn.Sequential(nn.Linear(FEATURES, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002)

    def tensors(rows):
        vectors, labels = zip(*rows)
        return torch.from_numpy(np.asarray(vectors, dtype=np.float32)), torch.tensor(labels, dtype=torch.float32)

    x, y = tensors(training)
    v, truth = tensors(testing)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(18):
        for indices in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss(network(x[indices]).flatten(), y[indices]).backward()
            optimizer.step()
    with torch.no_grad():
        prediction = network(v).flatten()
        held_out = float(loss(prediction, truth))
        prevalence = truth.mean().clamp(.03, .97)
        reference_loss = float(loss(torch.logit(prevalence).expand_as(truth), truth))
    if not math.isfinite(held_out) or held_out >= reference_loss:
        return None
    weights = []
    for layer in network:
        if isinstance(layer, nn.Linear):
            weights.extend((layer.weight.detach().numpy().T.astype(np.float32),
                            layer.bias.detach().numpy().astype(np.float32)))
    path = save_model(directory, weights)
    return {"version": path.stem, "training": len(training), "validation": len(testing),
            "loss": round(held_out, 4), "reference_loss": round(reference_loss, 4)}
