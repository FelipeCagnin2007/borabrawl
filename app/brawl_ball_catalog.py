"""Versioned combat values in power-1 HP, seconds and map tiles."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re


CATALOG_PATH = Path(__file__).resolve().parent / "cfg" / "brawl_ball_combat.json"
CATALOG_SCHEMA = 1
MIN_ROSTER_SIZE = 100
POWER_LEVELS = tuple(range(1, 12))


def brawler_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def at_power(base, level):
    return base * (9 + level) / 10


@dataclass(frozen=True)
class Ability:
    aim: str
    reach: float
    damage: float = 0
    impacts: int = 1
    spread: float = 0
    windup: float = 0
    interval: float = 0
    speed: float = 0
    blast: float = 0
    pierces: bool = False
    percent_current: float = 0
    percent_max: float = 0
    near_damage: float = 1
    far_damage: float = 1
    scale_start: float = 0
    scale_end: float = 1
    charge: float = 0
    stream: bool = False
    heal: float = 0
    control: bool = False
    utility: bool = False
    charged_min: float = 1
    hold_time: float = 0
    variable: bool = False
    variable_distance: bool = False
    chain_reach: float = 0

    def per_hit(self, level, distance, target_hp, target_max_hp, charge=1):
        progress = min(1, max(0, (distance / max(0.01, self.reach) - self.scale_start)
                              / max(0.01, self.scale_end - self.scale_start)))
        distance_factor = self.near_damage + (self.far_damage - self.near_damage) * progress
        damage = at_power(self.damage, level) * distance_factor
        damage = max(damage, self.percent_current * target_hp, self.percent_max * target_max_hp)
        return damage * max(self.charged_min, charge)


@dataclass(frozen=True)
class Hypercharge:
    damage: float
    speed: float
    shield: float
    super: Ability | None = None


@dataclass(frozen=True)
class Brawler:
    id: int
    name: str
    form: str
    health: int
    speed: float
    ammo: int
    reload: float | None
    role: str
    attack: Ability
    super: Ability
    gadgets: tuple[tuple[int, str], ...] = ()
    star_powers: tuple[tuple[int, str], ...] = ()
    hypercharge: Hypercharge | None = None
    super_charges: int = 1

    def possible_levels(self, full_hp):
        if full_hp is None:
            return POWER_LEVELS
        matches = tuple(level for level in POWER_LEVELS if abs(full_hp - at_power(self.health, level)) <= 5)
        return matches or POWER_LEVELS


@dataclass(frozen=True)
class Catalog:
    version: str
    source: str
    names: dict
    variants: dict

    def get(self, name):
        return self.names.get(brawler_key(name))

    def forms(self, profile):
        return self.variants.get(profile.id, (profile,)) if profile else ()

    def roster(self):
        return tuple(forms[0] for forms in self.variants.values())

    def legacy_ranges(self, current):
        known = {profile.id for name in current if (profile := self.get(name))}
        additional = {}
        for profile in self.roster():
            if profile.id in known:
                continue
            attack_range = profile.attack.reach * 64
            additional[brawler_key(profile.name)] = {
                "safe_range": round(attack_range * (0.4 if profile.role in {"tank", "assassin"} else 0.68)),
                "attack_range": round(attack_range),
                "super_range": round(profile.super.reach * 64),
                "super_type": "charge" if profile.super.aim in {"dash", "jump"} else "damage" if profile.super.damage else "other",
                "ignore_walls_for_attacks": profile.attack.pierces or profile.attack.aim == "lob",
                "ignore_walls_for_supers": profile.super.pierces or profile.super.aim == "lob",
                "hold_attack": profile.attack.charge,
            }
        return additional


def _ability(raw):
    result = Ability(**raw)
    if result.aim not in {"line", "lob", "area", "dash", "jump", "self", "unknown"}:
        raise ValueError(f"Invalid combat aim: {result.aim}")
    for key, value in raw.items():
        if key != "aim" and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid combat value: {key}")
    if not 1 <= result.impacts <= 64 or max(result.reach, result.chain_reach) > 50:
        raise ValueError("Invalid impact count or range")
    return result


def decode_hypercharge(raw):
    if raw is None:
        return None
    damage, speed, shield = (float(raw.get(key, 0)) for key in ("damage", "speed", "shield"))
    if any(not 0 <= value <= 100 for value in (damage, speed, shield)):
        raise ValueError("Invalid Hypercharge modifier")
    return Hypercharge(damage, speed, shield, _ability(raw["super"]) if raw.get("super") else None)


def decode_catalog(payload):
    if payload["schema"] != CATALOG_SCHEMA or not payload["version"] or not payload["source"]:
        raise ValueError("Unsupported combat catalog metadata")
    names, forms = {}, {}
    for row in payload["brawlers"]:
        roster_id, name = row["id"], row["name"]
        if not isinstance(roster_id, int) or roster_id in forms or not brawler_key(name):
            raise ValueError("Invalid or duplicate brawler ID")
        gadgets, star_powers = (tuple((int(identifier), str(item_name)) for identifier, item_name in row.get(key, ()))
                                for key in ("gadgets", "star_powers"))
        profiles = []
        for data in (row, *row.get("forms", ())):
            profile = Brawler(roster_id, name, data["form"], data["health"], data["speed"], data["ammo"],
                              data.get("reload"), data["role"], _ability(data["attack"]), _ability(data["super"]),
                              gadgets, star_powers, decode_hypercharge(data.get("hypercharge")),
                              super_charges=data.get("super_charges", 1))
            if (not profile.form or not 0 < profile.health <= 25000 or not 0 < profile.speed < 20
                    or not 1 <= profile.ammo <= 100 or (profile.reload is not None and not 0 < profile.reload <= 60)
                    or type(profile.super_charges) is not int or not 1 <= profile.super_charges <= 9):
                raise ValueError(f"Invalid health, speed or ammo for {name} / {profile.form}")
            if any(previous.form == profile.form for previous in profiles):
                raise ValueError(f"Duplicate form for {name}")
            profiles.append(profile)
        forms[roster_id] = tuple(profiles)
        for alias in (name, *row.get("aliases", ())):
            key = brawler_key(alias)
            if key and key in names and names[key].id != roster_id:
                raise ValueError(f"Conflicting brawler alias: {alias}")
            if key:
                names[key] = profiles[0]
    if len(forms) < MIN_ROSTER_SIZE:
        raise ValueError(f"Incomplete combat roster: {len(forms)} brawlers")
    return Catalog(payload["version"], payload["source"], names, forms)


@lru_cache(maxsize=4)
def _load_catalog(path, modified):
    with path.open(encoding="utf-8") as stream:
        return decode_catalog(json.load(stream))


def load_catalog():
    """Use an optional validated runtime snapshot, then the bundled snapshot."""
    state = os.environ.get("BORABRAWL_STATE_DIR")
    candidates = (Path(state) / "cfg" / CATALOG_PATH.name, CATALOG_PATH) if state else (CATALOG_PATH,)
    for path in candidates:
        try:
            return _load_catalog(path, path.stat().st_mtime_ns)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return Catalog("", "", {}, {})
