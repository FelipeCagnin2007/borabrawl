"""Local evidence of what combat commands actually did on the Samsung."""

from collections import Counter, deque
from dataclasses import dataclass
import math

from brawl_ball_combat import HEAL_WITH_ATTACK, _point_distance_to_path
from combat_adaptation import target_for, world


TRACE_SCHEMA = 1
SHOT_KINDS = frozenset(("attack", "quick_shot", "charge", "stream", "secondary_attack", "super"))
SHOT_OUTCOMES = frozenset(("hit", "miss", "wall", "unknown"))


@dataclass
class Pending:
    index: int
    target: int | None
    due: float
    health: float | None
    launch: tuple
    aim: tuple
    ray_end: tuple
    width: float
    speed: tuple
    family: str
    isolated: bool
    crossing: bool
    visible_after: int = 0
    closest: float = math.inf
    loss: float = 0.0


class CombatTrace:
    def __init__(self, controller):
        self.controller = controller
        self.shots, self.pending, self.frames, self.windows = [], [], deque(maxlen=26), []
        self.active_windows = []
        self.opportunities = 0
        self.deaths = 0
        self.repeated_walls = 0
        self.repeated_normal_walls = 0
        self.walls = {}
        self.normal_walls = {}
        self.first_frame = self.last_frame = None
        self.frame_seconds = self.frames_seen = 0
        self.next_capture = 0.0
        self.last_opportunity = -math.inf

    def _window(self, label, now):
        if len(self.windows) >= 5 or any(now - item["time"] < 1.2 for item in self.windows):
            return
        before = [(stamp, raw) for stamp, raw in self.frames if now - stamp >= .08]
        item = {"label": label, "time": now, "before": before[-24::6], "after": []}
        self.windows.append(item)
        self.active_windows.append(item)

    def death(self, frame):
        self.observe_image(frame)
        self.deaths += 1
        self._window(f"respawn-{self.deaths}", frame.timestamp)

    def observe_image(self, frame):
        now = frame.timestamp
        self.active_windows[:] = [item for item in self.active_windows if now - item["time"] <= 1.15]
        if frame.raw is None or now < self.next_capture:
            return
        self.next_capture = now + .16
        raw = frame.raw[::2, ::2].copy() if frame.raw.shape[1] > 1000 else frame.raw
        self.frames.append((now, raw))
        for item in self.active_windows:
            last = item["after"][-1][0] if item["after"] else -math.inf
            if now - last >= .28 and len(item["after"]) < 4:
                item["after"].append((now, raw))

    def observe(self, view, frame, offset, tile, corroborates):
        now = frame.timestamp
        self.observe_image(frame)
        if self.first_frame is None:
            self.first_frame = now
        if self.last_frame:
            stamp, number = self.last_frame
            if .01 <= now - stamp <= .7 and frame.number > number:
                self.frame_seconds += now - stamp
                self.frames_seen += frame.number - number
        self.last_frame = now, frame.number
        tracks = {enemy.track_id: enemy for enemy in view.enemies if enemy.track_id is not None}
        waiting = []
        for shot in self.pending:
            enemy = tracks.get(shot.target)
            if enemy is not None and not enemy.shield and enemy.fraction is not None and (
                    shot.due - .18 <= now <= shot.due + .26):
                position = world(enemy.position, offset)
                ability_error = (_point_distance_to_path(position, shot.launch, shot.ray_end)
                                 if shot.family == "line" else math.dist(position, shot.aim))
                shot.closest = min(shot.closest, ability_error)
                shot.visible_after += now >= shot.due - .05
                shot.loss = max(shot.loss, (shot.health or 0) - enemy.fraction)
                if shot.isolated and shot.loss >= .065 and ability_error <= shot.width and not shot.crossing:
                    self._resolve(shot, "hit", "alvo_rastreado")
                    continue
                if (shot.isolated and now >= shot.due and shot.visible_after >= 2 and shot.closest > shot.width
                        and shot.loss < .025 and not shot.crossing and math.hypot(*shot.speed) >= .50 * tile
                        and (enemy.turn_age is None or enemy.turn_age > .20)):
                    self._resolve(shot, "miss", "distancia_do_alvo")
                    dx, dy = position[0] - shot.aim[0], position[1] - shot.aim[1]
                    vx, vy = shot.speed
                    residual = (dx * vx + dy * vy) / (vx * vx + vy * vy) - (now - shot.due)
                    self.controller.feedback(shot.target, shot.family, residual)
                    self._window(f"shot-{shot.index}", now)
                    continue
            if now > shot.due + .27:
                if shot.crossing and (shot.target is not None or shot.family == "secondary_attack") and (
                        shot.loss < .035 and corroborates(shot.launch, shot.aim)):
                    self._resolve(shot, "wall", "geometria_repetida")
                    self._window(f"shot-{shot.index}", now)
                else:
                    self._resolve(shot, "unknown", "atribuicao_inconclusiva")
                continue
            waiting.append(shot)
        self.pending = waiting

    def _resolve(self, shot, outcome, source):
        self.shots[shot.index - 1].update(outcome=outcome, evidence=source, target_frames=shot.visible_after)

    def opportunity(self, kind, now):
        if kind in SHOT_KINDS and now - self.last_opportunity >= .30:
            self.last_opportunity = now
            self.opportunities += 1

    def record(self, view, action, kind, origin, target, tile, now, released, offset, clear, *, obstacle=None):
        if kind not in SHOT_KINDS or action.target_is_box or action.reason == HEAL_WITH_ATTACK or len(self.shots) >= 300:
            return
        ability = action.ability
        enemy = target_for(view, action, tile)
        family = "secondary_attack" if kind == "secondary_attack" else getattr(ability, "aim", "unknown")
        if ability is None and kind != "secondary_attack" or (kind == "super" and getattr(ability, "utility", False)):
            return
        key = enemy.track_id if enemy is not None else None
        travel = math.dist(origin, target) / max(tile, tile * getattr(ability, "speed", 8))
        due = released + min(.94, travel + getattr(ability, "windup", 0))
        width = max(tile * .50, getattr(ability, "blast", 0) * tile,
                    math.dist(origin, target) * math.tan(math.radians(getattr(ability, "spread", 0) * .5)))
        isolated = enemy is not None and not any(
            math.dist(ally.position, enemy.position) <= tile * 10.5 and clear(ally.position, enemy.position)
            for ally in view.allies)
        if key is not None:
            for prior in self.pending:
                if prior.target == key and abs(prior.due - due) < .30:
                    prior.isolated = isolated = False
        launch, aim = world(origin, offset), world(target, offset)
        scale = tile * getattr(ability, "reach", 0) / max(math.dist(launch, aim), 1)
        ray_end = tuple(start + max(1, scale) * (end - start) for start, end in zip(launch, aim))
        crossing = obstacle is not None
        if crossing:
            since = self.walls.get(obstacle)
            if since is not None and now - since <= 3:
                self.repeated_walls += 1
            self.walls[obstacle] = now
            if kind != "super":
                since = self.normal_walls.get(obstacle)
                if since is not None and now - since <= 3:
                    self.repeated_normal_walls += 1
                self.normal_walls[obstacle] = now
        index = len(self.shots) + 1
        self.shots.append({"id": index, "t_ms": round(1000 * (now - (self.first_frame or now))),
                           "kind": kind, "track": key, "origin": launch, "aim": aim,
                           "window_ms": round(1000 * (due - now)), "possible_wall": crossing, "wall": obstacle,
                           "outcome": "unknown", "evidence": "aguardando_impacto"})
        self.pending.append(Pending(index, key, due, enemy.fraction if enemy else None, launch, aim, ray_end, width,
                                    enemy.velocity if enemy else (0, 0), family, isolated and key is not None, crossing))
        if crossing:
            self._window(f"shot-{index}", now)

    def break_round(self):
        for shot in self.pending:
            self._resolve(shot, "unknown", "mudanca_de_quadro")
        self.pending.clear()

    def metrics(self):
        counts = Counter(shot["outcome"] for shot in self.shots)
        normal = Counter(shot["outcome"] for shot in self.shots if shot["kind"] != "super")
        motion = self.controller.motion
        return {"schema": TRACE_SCHEMA, "shots": dict(counts), "opportunities": self.opportunities,
                "normal_shots": dict(normal),
                "repeated_normal_walls": self.repeated_normal_walls,
                "repeated_walls": self.repeated_walls, "active_ms": motion.active_ms,
                "stalled_ms": motion.stalled_ms, "reversals": motion.reversals,
                "capture_fps": round(self.frames_seen / self.frame_seconds, 2) if self.frame_seconds else None,
                "adaptations": dict(self.controller.changes)}

    def payload(self):
        return {"schema": TRACE_SCHEMA, "shots": self.shots, "summary": self.metrics()}

    def examples(self):
        result = {}
        for window in self.windows:
            start = window["time"]
            for index, (timestamp, frame) in enumerate((*window["before"], *window["after"]), 1):
                result[f"combat-{window['label']}-{index:02d}"] = (frame, {"offset_ms": round((timestamp - start) * 1000)})
        return result
