"""Keep bounded, de-identified state/action/effect trajectories."""

import math

from circuit_policy import save_json


OBSERVATION_SIZE = 14
ACTION_SIZE = 8
KINDS = {name: index for index, name in enumerate((
    "hold", "attack", "charge", "stream", "super", "kick", "super_kick", "gadget", "hypercharge", "quick_shot",
))}
INFO_DEFAULTS = {"latency_ms": -1, "health_delta": 0, "score_delta": 0, "ammo_delta": 0,
                 "enemy_health_delta": 0, "executed": -1, "frame_id": -1, "elapsed_ms": 0,
                 "line_blocked": 0, "confidence": 0, "area_dx": 0., "area_dy": 0., "area_radius": 0.,
                 "area_confidence": 0., "area_count": 0, "area_inside": 0, "area_escape": 0}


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


def confidence(state):
    indicators = (state[2] >= 0, state[3] >= 0, not state[5] or state[8] >= 0, state[11] >= 0)
    return sum(indicators) / len(indicators)


class EpisodeRecorder:
    def __init__(self, limit=450):
        self.limit = limit
        self.last = float("-inf")
        self.started = None
        self.frames = []

    def sample(self, view, decision, timestamp, *, sent, movement, latency, executed=None, frame_id=-1,
               line_blocked=False, hazards=(), area_step=False):
        if len(self.frames) >= self.limit or timestamp <= self.last or not sent and timestamp - self.last < .22:
            return
        self.last = timestamp
        if self.started is None:
            self.started = timestamp
        x, y = view.own.position
        mx, my = decision.move or (x, y)
        tx, ty = decision.target or (x, y)
        vector = [KINDS.get(decision.action, 0), (mx - x) / 960, (my - y) / 456,
                  (tx - x) / 960, (ty - y) / 456, int(sent), int(movement), int(decision.retreat)]
        state = observation(view)
        info = {"latency_ms": max(-1, int(latency)), "executed": KINDS.get(executed or decision.action, 0) if sent else -1,
                "frame_id": frame_id, "elapsed_ms": round((timestamp - self.started) * 1000),
                "line_blocked": int(line_blocked), "confidence": confidence(state)}
        area = min(hazards, key=lambda zone: math.dist((x, y), zone.center) - zone.radius, default=None)
        info.update(area_count=len(hazards), area_escape=int(area_step), area_dx=0., area_dy=0., area_radius=0.,
                    area_confidence=0., area_inside=0)
        if area is not None:
            info.update(area_dx=(area.center[0] - x) / 960, area_dy=(area.center[1] - y) / 456,
                        area_radius=area.radius / 960, area_confidence=area.confidence,
                        area_inside=int(math.dist((x, y), area.center) < area.radius))
        self.frames.append((state, vector, info))

    def payload(self, metadata, *, won=False, confirmed=False):
        if len(self.frames) < 2:
            return None
        observations, actions, info = (list(part) for part in zip(*self.frames))
        infos = {key: [default] for key, default in INFO_DEFAULTS.items()}
        rewards = []
        for before, after, step in zip(observations, observations[1:], info):
            effects = {key: round(after[feature] - before[feature], 4) if min(before[feature], after[feature]) >= 0 else 0
                       for key, feature in (("health_delta", 2), ("ammo_delta", 3), ("enemy_health_delta", 8))}
            score = (after[-3] - after[-2]) - (before[-3] - before[-2]) if min(*before[-3:-1], *after[-3:-1]) >= 0 else 0
            effects["score_delta"] = score
            for key, value in {**step, **effects}.items():
                infos[key].append(value)
            rewards.append(round(effects["health_delta"] + score, 4))
        size = len(rewards)
        rewards[-1] += int(confirmed and won)
        terminations, truncations = [False] * size, [False] * size
        terminations[-1], truncations[-1] = bool(confirmed), not confirmed
        return {"schema": 2, "metadata": metadata, "observations": observations, "actions": actions[:-1],
                "rewards": rewards, "terminations": terminations, "truncations": truncations,
                "infos": infos}

    def save(self, path, metadata, *, won=False, confirmed=False):
        payload = self.payload(metadata, won=won, confirmed=confirmed)
        if payload is None:
            return False
        save_json(path, payload)
        previous = sorted(path.parent.glob("*.json"), key=lambda item: item.stat().st_mtime_ns)
        for older in previous[:-128]:
            older.unlink(missing_ok=True)
        return True
