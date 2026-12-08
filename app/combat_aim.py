"""Resolve an aimed attack from the latest observed target just before release."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Condition
import math
import time

from brawl_ball_combat import forecast
from combat_adaptation import requires_clear, target_for
from combat_geometry import MAX_WALL_AGE


_INPUT = ThreadPoolExecutor(max_workers=1, thread_name_prefix="borabrawl-aim")
FRESH_TARGET_NS = 180_000_000
NEXT_TRACK_WAIT = .034


@dataclass(frozen=True)
class AimSnapshot:
    frame: object
    view: object
    epoch: tuple
    camera: tuple
    wall_seen: float | None
    clear: object
    movement: tuple | None
    tile: float


@dataclass(frozen=True)
class ResolvedAim:
    snapshot: AimSnapshot
    action: object
    origin: tuple
    angle: float
    strength: float


def resolve_aim(action, track, original, current, *, now_ns, now):
    if (current is None or current.epoch != original.epoch or current.frame.number < original.frame.number
            or not 0 <= now_ns - current.frame.ready_ns <= FRESH_TARGET_NS):
        return None
    ability, own = action.ability, current.view.own
    if own.ammo == (0, 0):
        return None
    enemy = next((fighter for fighter in current.view.enemies if fighter.track_id == track), None)
    if enemy is None or enemy.shield:
        return None
    tile = current.tile
    origin = own.position
    if current.movement is not None:
        length = math.hypot(*current.movement)
        if length:
            travel = min(tile * .16, (own.profiles[0].speed if own.profiles else 2.5) * tile * .04)
            origin = tuple(value + speed * travel / length for value, speed in zip(origin, current.movement))
    if requires_clear(action) and (current.wall_seen is None or not 0 <= now - current.wall_seen <= MAX_WALL_AGE):
        return None
    delay = (now_ns - current.frame.ready_ns) / 1_000_000_000 + .018
    if enemy.turn_age is not None and enemy.turn_age < .20:
        enemy = replace(enemy, velocity=tuple(component * .82 for component in enemy.velocity))
    shot = forecast(ability, origin, enemy, own.levels[0], 1, tile, current.clear,
                    damage_multiplier=own.damage_multiplier, input_delay=delay, settling=False)
    if shot.damage <= 0 or (requires_clear(action) and not current.clear(own.position, shot.target)):
        return None
    dx, dy = (point - start for point, start in zip(shot.target, origin))
    strength = min(1.0, math.hypot(dx, dy) / (ability.reach * tile)) if ability.aim == "lob" or ability.variable_distance else 1.0
    return ResolvedAim(current, replace(action, target=shot.target, track_id=track), origin,
                       math.degrees(math.atan2(dy, dx)), strength)


class LatestAim:
    def __init__(self):
        self.snapshot = None
        self._updated = Condition()
        self.pending = None
        self.ticket = None

    def publish(self, snapshot):
        with self._updated:
            self.snapshot = snapshot
            self._updated.notify_all()

    def _resolve(self, action, track, original):
        with self._updated:
            current = self.snapshot
            if (current is not None and current.epoch == original.epoch
                    and time.monotonic_ns() - current.frame.ready_ns > FRESH_TARGET_NS):
                number = current.frame.number
                self._updated.wait_for(lambda: self.snapshot is None or self.snapshot.epoch != original.epoch
                                       or self.snapshot.frame.number > number,
                                       timeout=NEXT_TRACK_WAIT)
                current = self.snapshot
        return resolve_aim(action, track, original, current, now_ns=time.monotonic_ns(), now=time.time())

    def submit(self, controller, action, timing, *, angle, strength, settling, objective):
        snap = self.snapshot
        enemy = target_for(snap.view, action, snap.tile) if snap is not None else None
        if self.pending is not None or enemy is None or enemy.track_id is None or timing is None:
            return False
        ticket = controller.reserve_aim(snap.frame.geometry)
        if ticket is None:
            return False

        def resolve():
            return self._resolve(action, enemy.track_id, snap)

        self.ticket = ticket
        self.pending = _INPUT.submit(controller.revalidated_attack, ticket, angle, strength, settling, resolve), timing, objective
        return True

    def cancel(self, controller):
        self.publish(None)
        if self.ticket is not None:
            controller.cancel_aim(self.ticket)
            self.ticket = None

    def completed(self):
        if self.pending is None or not self.pending[0].done():
            return None
        future, timing, objective = self.pending
        self.pending = self.ticket = None
        return future.result(), timing, objective
