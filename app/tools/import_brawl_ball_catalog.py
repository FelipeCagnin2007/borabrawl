"""Build the offline combat catalog from BrawlAPI JSON or a versioned CSV archive.

Run from app/: python -m tools.import_brawl_ball_catalog SNAPSHOT --version VERSION --source URL
"""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

from brawl_ball_catalog import CATALOG_PATH, CATALOG_SCHEMA, decode_catalog


TABLES = ("characters", "skills", "projectiles_logic", "area_effects_logic")
RELEASED_AFTER_ROSTER = {
    16000111: ("Thunder Frogs", "FrogWizard"),
    16000112: ("Rey", "Tracker"),
    16000113: ("Ruby", "CardDealer"),
}
EXTRA_FORMS = {"Geisha": ("GeishaTransformed",)}


def read_tables(directory):
    tables = {}
    revisions = set()
    use_csv = (directory / "characters.csv").exists()
    for name in TABLES:
        if use_csv:
            with (directory / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                next(rows)  # column types
                tables[name] = {row["Name"]: row for row in rows}
        else:
            with (directory / f"{name}.json").open(encoding="utf-8") as stream:
                snapshot = json.load(stream)
            revisions.add(snapshot["metadata"]["generatedAt"])
            tables[name] = snapshot["data"]
    if len(revisions) > 1:
        raise ValueError("Combate exige todas as tabelas da mesma versão do jogo")
    return tables


def number(row, key, default=0):
    return int(row.get(key) or default)


def flag(row, key):
    return str(row.get(key)).lower() == "true"


def link(row, key):
    value = row.get(key) or ""
    return value[0] if isinstance(value, list) and value else value


def ability(skill, projectiles, effects):
    projectile = projectiles.get(str(link(skill, "Projectiles")).split(";")[0], {})
    area = effects.get(link(projectile, "SpawnAreaEffectObject") or link(skill, "AreaEffectObject"), {})
    behavior = skill.get("BehaviorType")
    distance = number(skill, "CastingRange") or number(skill, "MaxCastingRange")
    locally_healing = link(projectile, "DamageType") == "Heal" or "Heal" in str(link(projectile, "Name"))
    healing = (skill.get("Name") == "DeadMariachiUlti" or flag(projectile, "HealOwnTeam")
               or locally_healing or str(area.get("Type")).lower() == "heal")
    control = bool(number(projectile, "StunLengthMS") or number(projectile, "PushbackStrength")
                   or flag(projectile, "GrapplesEnemy") or number(skill, "ChargePushback")
                   or number(area, "SlowPercent") or number(area, "StunLengthMS"))
    aim = "line"
    movement = skill.get("ChargeType")
    if behavior == "Charge":
        aim = "jump" if movement in {"Jump", "LeapJump"} and not flag(skill, "AlwaysCastAtMaxRange") else "dash"
    elif flag(projectile, "Indirect"):
        aim = "lob"
    elif not projectile and behavior in {"Attack", "Ww"} and distance:
        aim = "area"
    elif not projectile and not distance:
        aim = "self"
    elif not distance:
        aim = "unknown"

    name = skill["Name"]
    style = str(skill.get("AttackPattern") or "")
    charge = number(skill, "CastingTime") / 1000
    charge_window = number(skill, "ActiveTime") / 1000
    hold = flag(skill, "HoldToShoot")
    impacts = number(skill, "NumBulletsInOneAttack", 1)
    damage = number(skill, "Damage")
    if damage <= 0:
        damage = number(area, "Damage")
    radius = max(number(projectile, "Radius"), number(area, "Radius")) / 300
    percent = number(skill, "PercentDamage") / 100
    casts_for_health = "PercenterWeapon" == name
    charged_min = 1.0
    if style == "HoldToBuildUpDamageAndAoe":
        charge_window, charged_min = 3.0, 0.4
    if style == "HoldToBuildUpDamage":
        charge_window, charged_min = 3.0, 0.25
    if name == "CardDealerUlti":
        percent, control = 0.15, True
    motion = number(projectile, "Speed") or number(skill, "ChargeSpeed")
    pierces = (flag(projectile, "PassesEnvironment") or flag(projectile, "PiercesEnvironmentLikeButter")
               or flag(projectile, "PiercesEnvironment") or flag(skill, "MeleeAttackPiercesEnvironment"))
    between = number(skill, "MsBetweenAttacks")
    if not hold and between > 0 and not flag(projectile, "DamageOnlyWithOneProj"):
        impacts *= max(1, number(skill, "ActiveTime") // between)
    if flag(projectile, "DamageOnlyWithOneProj"):
        impacts = 1
    if not distance and radius and (damage or healing or percent):
        aim = "area"
        distance = round(radius * 3)
    values = {
        "aim": aim, "reach": round(max(0, distance) / 3, 3),
        "damage": 0 if healing else max(0, damage), "impacts": max(1, min(64, impacts)),
        "spread": min(180, abs(number(skill, "Spread"))) / 2,
        "windup": charge, "interval": max(number(skill, "MsBetweenAttacks"), number(skill, "ActiveTime"), 150) / 1000,
        "speed": round(max(0, motion) / 300, 3), "blast": round(radius, 3), "pierces": pierces,
        "percent_current": percent if casts_for_health else 0,
        "percent_max": 0 if casts_for_health else percent,
        "near_damage": number(projectile, "DamagePercentStart", 100) / 100,
        "far_damage": number(projectile, "DamagePercentEnd", 100) / 100,
        "scale_start": max(0, number(projectile, "DamageChangeStartPromille")) / 1000,
        "scale_end": max(1, number(projectile, "DamageChangeEndPromille", 1000)) / 1000,
        "charge": charge_window if charged_min < 1 else 0, "charged_min": charged_min,
        "stream": hold and charged_min == 1,
        "heal": max(0, damage) if healing else 300 if name == "DeadMariachiWeapon" else 0,
        "hold_time": charge_window if behavior == "Ww" else 0,
        "control": control, "utility": bool(link(skill, "SummonedCharacters") or area or behavior not in {"Attack", "Charge"}),
        "variable": bool(link(skill, "SecondarySkill") or flag(projectile, "DamageOnlyWithOneProj") or style in {"92", "123"}),
        "variable_distance": aim == "dash" and movement == "Normal" and flag(skill, "Targeted")
                             and not flag(skill, "AlwaysCastAtMaxRange"),
        "chain_reach": round(number(projectile, "ChainTravelDistance") / 3, 3)
                       if number(projectile, "ChainsToEnemies") and link(projectile, "ChainBullet") else 0,
    }
    defaults = {"impacts": 1, "near_damage": 1, "far_damage": 1, "charged_min": 1, "scale_end": 1}
    return {key: value for key, value in values.items() if key in {"aim", "reach"} or value != defaults.get(key, 0)}


def profile(character, attack, super_skill, projectiles, effects, *, form=None, skills=None):
    result = {
        "form": form or character["Name"], "health": number(character, "Hitpoints"),
        "speed": round(number(character, "Speed") / 300, 3), "ammo": number(attack, "MaxCharge", 1),
        "reload": number(attack, "RechargeTime") / 1000 or None,
        "role": character.get("ClassArchetype") or "damage_dealer",
        "attack": ability(attack, projectiles, effects), "super": ability(super_skill, projectiles, effects),
    }
    if (super_charges := number(character, "UltiUses", 1)) > 1:
        result["super_charges"] = super_charges
    if character["Name"] == "Rock":  # Bolt's normal attack boosts his automatic contact attack.
        result["attack"].update(reach=number(character, "AutoAttackRange") / 3, variable=True)
    modifier_keys = {key: number(character, column) for key, column in
                     (("damage", "OverchargeDamagePercent"), ("speed", "OverchargeSpeedPercent"),
                      ("shield", "OverchargeShieldPercent"))}
    overcharged = (skills or {}).get(link(character, "OverchargedUltimateSkill"))
    if overcharged:
        modifier_keys["super"] = ability(overcharged, projectiles, effects)
    if any(modifier_keys.values()):
        result["hypercharge"] = modifier_keys
    return result


def build(tables, roster, *, version, source):
    characters, skills, projectiles, effects = (tables[name] for name in TABLES)
    if version == "70.648":
        # The November balance notes reduced the center hit to 900 at power 11.
        skills = {**skills, "FrogWizardWeapon1": dict(skills["FrogWizardWeapon1"], Damage=450)}
    definitions = {brawler["id"]: brawler for brawler in roster["list"] if brawler.get("released")}
    names = {identifier: brawler["name"] for identifier, brawler in definitions.items()}
    rows = {int(character.get("id", 16000000 + index)): character
            for index, character in enumerate(characters.values())}
    for roster_id, (name, character_name) in RELEASED_AFTER_ROSTER.items():
        if rows.get(roster_id, {}).get("Name") == character_name:
            names.setdefault(roster_id, name)
    brawlers = []
    for roster_id, name in sorted(names.items()):
        character = rows[roster_id]
        attack, super_skill = (skills[character[key]] for key in ("WeaponSkill", "UltimateSkill"))
        entry = {"id": roster_id, "name": name, "aliases": [character["ItemName"]],
                 **profile(character, attack, super_skill, projectiles, effects, skills=skills)}
        definition = definitions.get(roster_id, {})
        for output, source_field in (("gadgets", "gadgets"), ("star_powers", "starPowers")):
            equipment = [(item["id"], item["name"]) for item in definition.get(source_field, ())
                         if item.get("released", True) and item.get("id") and item.get("name")]
            if equipment:
                entry[output] = equipment
        for other in characters.values():
            if other.get("ItemName") or other.get("Type") != "Hero" or flag(other, "Disabled"):
                continue
            if (other.get("TID") and other["TID"] == character.get("TID")) or other["Name"] in EXTRA_FORMS.get(character["Name"], ()):
                form_attack, form_super = (skills[other[key]] for key in ("WeaponSkill", "UltimateSkill"))
                entry.setdefault("forms", []).append(profile(other, form_attack, form_super, projectiles, effects,
                                                              skills=skills))
        if name in {"Sam", "Chester", "Clancy", "Surge", "Lumi", "R-T", "Draco", "Vince"}:
            for key in ("SecondarySkill", "SecondarySkill2", "SecondarySkill3", "SecondarySkill4"):
                alternate = skills.get(link(attack, key), attack)
                alternate_super = skills.get(link(super_skill, key), super_skill)
                if (alternate["Name"], alternate_super["Name"]) == (attack["Name"], super_skill["Name"]):
                    continue
                form = f'{alternate["Name"]}/{alternate_super["Name"]}'
                if all(item["form"] != form for item in entry.get("forms", ())):
                    entry.setdefault("forms", []).append(profile(character, alternate, alternate_super,
                                                                  projectiles, effects, form=form, skills=skills))
        if character["Name"] == "Splitter" and "SplitterLegsWeapon" in skills:
            entry.setdefault("forms", []).append(profile(character, skills["SplitterLegsWeapon"], super_skill,
                                                          projectiles, effects, form="SplitterLegs", skills=skills))
        brawlers.append(entry)
    payload = {"schema": CATALOG_SCHEMA, "version": version, "source": source, "brawlers": brawlers}
    decode_catalog(payload)
    return payload


def publish(payload, destination):
    decode_catalog(payload)
    if destination.exists():
        previous = decode_catalog(json.loads(destination.read_text(encoding="utf-8")))
        if missing := set(previous.variants) - {row["id"] for row in payload["brawlers"]}:
            raise ValueError(f"O catálogo novo perdeu perfis de combate: {sorted(missing)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            content = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in payload["brawlers"]]
            header = json.dumps({key: value for key, value in payload.items() if key != "brawlers"}, ensure_ascii=False)
            stream.write(header[:-1] + ', "brawlers": [\n  ' + ',\n  '.join(content) + '\n]}\n')
            stream.flush()
            os.replace(pending, destination)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, default=CATALOG_PATH)
    args = parser.parse_args()
    roster = json.loads((args.snapshot / "brawlers.json").read_text(encoding="utf-8"))
    payload = build(read_tables(args.snapshot), roster, version=args.version, source=args.source)
    publish(payload, args.output)
    print(f'{len(payload["brawlers"])} brawlers · {args.version} · {args.output}')


if __name__ == "__main__":
    main()
