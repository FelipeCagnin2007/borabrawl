"""Timing for attacks that accept a second input while the projectile is in flight."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SecondaryAttackTiming:
    earliest: float
    latest: float
    target_reach: float
    jar_speed: float
    snake_speed: float


@dataclass(frozen=True)
class PrimaryCast:
    started: float
    angle: float
    origin: tuple[float, float] | None
    camera: tuple[float, float]


# The jar travels at 1700 game units per second. It can be redirected after the initial 125 ms animation.
_NAJIA_TIMING = SecondaryAttackTiming(0.23, 0.65, 6.67, 1700 / 300, 3100 / 300)
_TIMINGS = {("showdown-trio", "najia"): _NAJIA_TIMING, ("brawl-ball", "najia"): _NAJIA_TIMING}


def secondary_attack_timing(mode, brawler):
    return _TIMINGS.get((mode, brawler))
