"""Derive per-brawler decisions from the selected ability and movement profile."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _profile_overrides():
    path = Path(__file__).parent / "cfg" / "brawler_tactics.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Tactics:
    approach_health: float = 0.66
    approach_ammo: int = 2
    disengage_health: float = 0.55
    danger_limit: float = 0.58
    preferred_range: float = 0.0
    support_distance: float = 4.5
    team_spacing: float = 2.5
    ball_ammo: int = 1
    carrier_weight: float = 0.42
    jump_follow_up: float = 0.55
    crossfire_weight: float = 0.32
    cube_radius: float = 4.5
    partial_cube_boxes: bool = False
    light_cube_drops: bool = False
    jump_from_crossfire: bool = False
    keep_covered_advance: bool = False


def is_shotgun(attack):
    return attack.aim == "line" and attack.reach <= 8.5 and attack.impacts >= 4 and attack.spread >= 22


def prefers_close_combat(attack, role):
    return attack.reach <= 3.5 or is_shotgun(attack) or (
        role in {"tank", "assassin"} and (attack.reach <= 5.5 or (attack.spread > 0 and attack.impacts > 1))
    )


@lru_cache(maxsize=512)
def tactics_for(profile, mode):
    if profile is None:
        return Tactics()
    attack = profile.attack
    trio = mode == "showdown-trio"
    short_range = prefers_close_combat(attack, profile.role)
    long_range = attack.reach >= 8
    cover_support = attack.aim == "lob" or profile.super.heal > 0
    fast = profile.speed >= 2.7
    ammo = min(profile.ammo, max(2, round(profile.ammo * 0.25)))
    reserve = max(1, round(profile.ammo * 0.12))
    commit = 0.66 if short_range and fast else 0.70
    preferred_range = attack.reach * (0.63 if short_range else 0.79 if long_range else 0.72)
    if is_shotgun(attack):
        preferred_range = min(preferred_range, 3.85)
    profile_rules = Tactics(
        approach_health=commit, approach_ammo=ammo, preferred_range=round(preferred_range, 2),
        support_distance=4.5 if short_range else min(6.5, max(4.5, attack.reach * 0.60)),
        team_spacing=2.3 if short_range else 3.15 if long_range or cover_support else 2.65,
        ball_ammo=reserve, carrier_weight=0.50 if short_range else 0.42,
        jump_follow_up=0.55 if profile.super.control else 0.70,
        crossfire_weight=0.40 if long_range else 0.32,
    )
    if trio:
        profile_rules = replace(profile_rules, danger_limit=0.54, disengage_health=0.57,
                                cube_radius=(4.7 if fast else 4.1))
    overrides = _profile_overrides().get(str(profile.id), {})
    common = {key: value for key, value in overrides.items() if key != "modes"}
    return replace(profile_rules, **(common | overrides.get("modes", {}).get(mode, {})))


def fighter_tactics(own, mode):
    # When a transformation is unclear, use the most demanding approach.
    return max((tactics_for(profile, mode) for profile in own.profiles),
               key=lambda choice: (choice.approach_health, choice.approach_ammo), default=Tactics())
