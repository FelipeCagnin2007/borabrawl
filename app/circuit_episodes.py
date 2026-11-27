"""Keep bounded, de-identified state/action/effect trajectories."""

import math

from circuit_policy import save_json


OBSERVATION_SIZE = 14
ACTION_SIZE = 8
KINDS = {name: index for index, name in enumerate(("hold", "attack", "charge", "stream", "super", "kick", "super_kick"))}


def observation(view):
    own = view.own
    x, y = own.position
    near = min(view.enemies, key=lambda enemy: math.dist(own.position, enemy.position), default=None)
    foe_x, foe_y = ((near.position[0] - x) / 960, (near.position[1] - y) / 456) if near else (0, 0)
    score = tuple(float(value) for value in view.score) if view.score else (-1, -1)
    return [x / 960, y / 456, own.fraction if own.fraction is not None else -1,
            own.ammo[0] if own.ammo is not None else -1, int(own.super == "ready"), int(near is not None),
            foe_x, foe_y, near.fraction if near and near.fraction is not None else -1,
            int(near and near.super == "ready" or False), len(view.allies), *score,
            view.seconds if view.seconds is not None else -1]


class EpisodeRecorder:
    def __init__(self, limit=450):
        self.limit = limit
        self.last = float("-inf")
        self.frames = []

    def sample(self, view, decision, timestamp, *, sent, movement, latency):
        if len(self.frames) >= self.limit or timestamp - self.last < .22:
            return
        self.last = timestamp
        x, y = view.own.position
        mx, my = decision.move or (x, y)
        tx, ty = decision.target or (x, y)
        vector = [KINDS.get(decision.action, 0), (mx - x) / 960, (my - y) / 456,
                  (tx - x) / 960, (ty - y) / 456, int(sent), int(movement), int(decision.retreat)]
        self.frames.append((observation(view), vector, max(-1, int(latency))))

    def payload(self, metadata, *, won=False, confirmed=False):
        if len(self.frames) < 2:
            return None
        observations, actions, latencies = (list(part) for part in zip(*self.frames))
        effects = []
        for before, after in zip(observations, observations[1:]):
            hp = round(after[2] - before[2], 4) if min(before[2], after[2]) >= 0 else 0
            score = (after[-3] - after[-2]) - (before[-3] - before[-2]) if min(*before[-3:-1], *after[-3:-1]) >= 0 else 0
            effects.append((hp, score))
        size = len(effects)
        rewards = [round(hp + score, 4) for hp, score in effects]
        rewards[-1] += int(confirmed and won)
        terminations, truncations = [False] * size, [False] * size
        terminations[-1], truncations[-1] = bool(confirmed), not confirmed
        return {"schema": 1, "metadata": metadata, "observations": observations, "actions": actions[:-1],
                "rewards": rewards, "terminations": terminations, "truncations": truncations,
                "infos": {"latency_ms": [-1, *latencies[:-1]], "health_delta": [0, *(p[0] for p in effects)],
                          "score_delta": [0, *(p[1] for p in effects)]}}

    def save(self, path, metadata, *, won=False, confirmed=False):
        payload = self.payload(metadata, won=won, confirmed=confirmed)
        if payload is None:
            return False
        save_json(path, payload)
        previous = sorted(path.parent.glob("*.json"), key=lambda item: item.stat().st_mtime_ns)
        for older in previous[:-128]:
            older.unlink(missing_ok=True)
        return True
