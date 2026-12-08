"""Timing for attacks that accept a second input while the projectile is in flight."""

from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class SecondaryAttackTiming:
    earliest: float
    latest: float
    target_reach: float
    jar_speed: float
    snake_speed: float
    prefer_finish: bool = False


@dataclass(frozen=True)
class PrimaryCast:
    started: float
    angle: float
    origin: tuple[float, float] | None
    camera: tuple[float, float]


# The jar travels at 1700 game units per second. It can be redirected after the initial 125 ms animation.
_NAJIA_TIMING = SecondaryAttackTiming(0.23, 0.65, 6.67, 1700 / 300, 3100 / 300)
_TIMINGS = {("showdown-trio", "najia"): _NAJIA_TIMING, ("brawl-ball", "najia"): _NAJIA_TIMING,
            ("bounty", "najia"): replace(_NAJIA_TIMING, prefer_finish=True)}


def secondary_attack_timing(mode, brawler):
    return _TIMINGS.get((mode, brawler))


def aimed_secondary_target(origin, enemies, timing, tile, clear, *, gesture_time, walk=None):
    """Choose an unobstructed shot from the jar, accounting for the target's movement."""
    targets = []
    reach = timing.target_reach * tile
    for enemy in enemies:
        distance = math.dist(origin, enemy.position)
        if (enemy.shield or timing.prefer_finish and enemy.fraction == 0
                or distance > reach or not clear(origin, enemy.position)):
            continue
        target = enemy.position
        vx, vy = enemy.velocity
        speed = math.hypot(vx, vy)
        if speed >= tile * .65:
            projectile_speed = timing.snake_speed * tile
            travel = distance / projectile_speed + gesture_time
            if timing.prefer_finish:
                first = (target[0] + vx * travel, target[1] + vy * travel)
                travel = math.dist(origin, first) / projectile_speed + gesture_time
                delay = min(.42, travel, tile * 1.65 / speed)
            else:
                delay = min(.32, travel, tile * 1.10 / speed)
            lead = (target[0] + vx * delay, target[1] + vy * delay)
            if timing.prefer_finish and walk is not None and not walk(target, lead):
                lead = target
            if math.dist(origin, lead) <= reach and clear(origin, lead):
                target = lead
            elif timing.prefer_finish and math.dist(target, lead) >= tile * .55:
                continue
        targets.append((math.dist(origin, target) if timing.prefer_finish else distance, enemy, target))
    if not targets:
        return None
    nearest = min(targets, key=lambda item: item[0])
    if timing.prefer_finish:
        wounded = [item for item in targets if item[1].fraction is not None and item[1].fraction <= .34
                   and item[0] <= nearest[0] + tile * 1.25]
        if wounded:
            return min(wounded, key=lambda item: (item[1].fraction, item[0]))[2]
    return nearest[2]
