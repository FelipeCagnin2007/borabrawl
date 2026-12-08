"""Keep bounded, de-identified state/action/effect trajectories."""

import math

from circuit_policy import save_json
from combat_adaptation import MotionProgress, world
from combat_geometry import MAX_WALL_AGE


OBSERVATION_SIZE = 14
ACTION_SIZE = 8
KINDS = {name: index for index, name in enumerate((
    "hold", "attack", "charge", "stream", "super", "kick", "super_kick", "gadget", "hypercharge", "quick_shot",
    "secondary_attack",
))}
INFO_DEFAULTS = {"latency_ms": -1, "health_delta": 0, "score_delta": 0, "ammo_delta": 0,
                 "enemy_health_delta": 0, "executed": -1, "frame_id": -1, "elapsed_ms": 0,
                 "line_blocked": 0, "confidence": 0, "area_dx": 0., "area_dy": 0., "area_radius": 0.,
                 "area_confidence": 0., "area_count": 0, "area_inside": 0, "area_escape": 0,
                 "joystick_dx": 0., "joystick_dy": 0., "camera_dx": 0., "camera_dy": 0., "geometry_age_ms": -1,
                 "risk_fraction": -1., "target_track": -1}
MOTION_FIELDS = ("elapsed_ms", "joystick_dx", "joystick_dy", "camera_dx", "camera_dy")


def trajectory_motion(samples):
    """Measure observed motion without letting the decision policy reset the meter."""
    motion = MotionProgress()
    command_ms = 0
    previous = None
    tile = 32
    for (x, y), (elapsed, joy_x, joy_y, camera_x, camera_y) in samples:
        if not all(type(value) in {int, float} and math.isfinite(value) for value in (
                x, y, elapsed, joy_x, joy_y, camera_x, camera_y)):
            return None
        point = world((x * 960, y * 456), (camera_x, camera_y))
        now = elapsed / 1000
        if previous is not None and math.dist(previous, point) > 3.5 * tile:
            motion.clear()
        if motion.last is not None and motion.command is not None and 0 < now - motion.last <= .62:
            command_ms += round((now - motion.last) * 1000)
        motion.observe(point, now, tile)
        motion.sent((joy_x, joy_y), point, now, tile)
        previous = point
    return {"schema": 1, "command_ms": command_ms, "observed_ms": motion.active_ms,
            "stalled_ms": motion.stalled_ms, "reversals": motion.reversals} if motion.active_ms else None


def episode_motion(episode):
    observations, infos = episode.get("observations", ()), episode.get("infos", {})
    if len(observations) < 2 or any(len(infos.get(key, ())) != len(observations) for key in MOTION_FIELDS):
        return None
    # Minari stores the source command at the next observation's info index.
    controls = zip(*(infos[key][1:] for key in MOTION_FIELDS))
    return trajectory_motion((row[:2], values) for row, values in zip(observations[:-1], controls))


def episode_wall_lines(episode):
    """Find ordinary shots with geometry observed through the release time."""
    trace, info = episode.get("combat_trace") or {}, episode.get("infos", {})
    fields = ("elapsed_ms", "executed", "geometry_age_ms", "latency_ms", "target_track")
    sizes = {len(info.get(key, ())) for key in fields}
    if trace.get("schema") != 1 or len(sizes) != 1 or not next(iter(sizes)):
        return None
    casts = {stamp: (kind, age, latency, track) for stamp, kind, age, latency, track in zip(*(info[key] for key in fields))
             if kind >= 0}
    line_kinds = {"attack", "quick_shot", "charge", "stream", "secondary_attack"}
    totals = dict(clear=0, blocked=0, unknown=0)
    for shot in trace.get("shots", ()):
        kind = shot.get("kind")
        if kind not in line_kinds:
            continue
        command, age, latency, track = casts.pop(shot.get("t_ms"), (-1, -1, -1, -1))
        enemy = shot.get("track")
        crossing = shot.get("possible_wall")
        observed = (command == KINDS[kind] and type(crossing) is bool and 0 <= age and 0 <= latency
                    and age + latency <= MAX_WALL_AGE * 1000 and (track < 0 or enemy is None or enemy == track))
        totals[("blocked" if crossing else "clear") if observed else "unknown"] += 1
    return totals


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
    def __init__(self, limit=620):
        self.limit = limit
        self.last = float("-inf")
        self.started = None
        self.frames = []

    def movement_evidence(self):
        return trajectory_motion((state[:2], tuple(info[key] for key in MOTION_FIELDS))
                                 for state, _, info in self.frames[:-1])

    def sample(self, view, decision, timestamp, *, sent, movement, latency, executed=None, frame_id=-1,
               line_blocked=False, hazards=(), area_step=False, command=None, camera=(0, 0), geometry_age_ms=-1, risk=None):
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
                "line_blocked": int(line_blocked), "confidence": confidence(state),
                "geometry_age_ms": geometry_age_ms, "target_track": decision.track_id if decision.track_id is not None else -1,
                "risk_fraction": round(risk, 4) if risk is not None else -1.}
        joy_x, joy_y = command or (0, 0)
        info.update(joystick_dx=round(joy_x, 2), joystick_dy=round(joy_y, 2),
                    camera_dx=round(camera[0], 2), camera_dy=round(camera[1], 2))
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

    def save(self, path, metadata, *, won=False, confirmed=False, combat_trace=None, tactical_samples=()):
        payload = self.payload(metadata, won=won, confirmed=confirmed)
        if payload is None:
            return False
        if combat_trace is not None:
            payload["combat_trace"] = combat_trace
        if tactical_samples:
            payload["tactical_samples"] = list(tactical_samples)
        save_json(path, payload)
        previous = sorted(path.parent.glob("*.json"), key=lambda item: item.stat().st_mtime_ns)
        for older in previous[:-128]:
            older.unlink(missing_ok=True)
        return True
