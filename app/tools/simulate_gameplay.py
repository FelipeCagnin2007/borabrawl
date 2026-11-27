"""Run repeatable tactical scenarios against the real decision code."""

import argparse
from dataclasses import replace
import json

from brawl_ball import BallPlan
from brawl_ball_catalog import at_power, load_catalog
from brawl_ball_combat import decide
from brawl_ball_vision import CombatFrame, Fighter
from gameplay_review import BALL, TRIO
from showdown_trio import decide_trio


def clear(*_):
    return True


def wall_between(source, target):
    return (source[0] >= 455) == (target[0] >= 455)


def simulate(profile, opponent):
    tile = 32
    health = at_power(profile.health, 9)
    own = Fighter((470, 320), (profile,), (9,), (health, health), 1, (profile.ammo, profile.ammo), "unready")
    rival = Fighter((470, 254), (opponent,), (1,), (1500, 1500), 0.5, (0, 0), "unready")
    ally = Fighter((412, 340), fraction=0.8)
    frame = CombatFrame(own, (rival,), (ally,), (0, 0), 55)
    empty = replace(own, ammo=(0, 0))
    opening = BallPlan("Chute ao gol", (470, 169), holding=True, kick=True, objective="goal")
    defence = BallPlan("Cobrindo o gol", (470, 380), defensive=True, objective="defend",
                       carrier=rival.position)
    pressure = BallPlan("Pressionando o portador com cobertura", (395, 290), objective="support",
                        carrier=rival.position)
    covered = decide(frame, pressure, tile, clear, clear)
    alone = decide(replace(frame, allies=()), defence, tile, clear, clear)

    target_behind_wall = replace(rival, position=(403, 275))
    behind_wall = decide(replace(frame, enemies=(target_behind_wall,)), None, tile, wall_between, wall_between)
    wall_attack_allowed = profile.attack.pierces or profile.attack.aim == "lob"
    trio = replace(frame, score=None, seconds=None)
    gas_exit = (546, 292)
    escape = decide_trio(trio, tile, clear, clear, escape=gas_exit)
    collect = decide_trio(replace(trio, enemies=()), tile, clear, clear, cubes=((490, 320),))
    dry = decide_trio(replace(trio, own=empty), tile, clear, clear)
    walled_trio = decide_trio(replace(trio, enemies=(target_behind_wall,)), tile, wall_between, wall_between)
    attack_actions = {"attack", "charge", "stream"}

    return {
        BALL: {
            "chutar com munição": decide(frame, opening, tile, clear, clear).action == "kick",
            "reservar posse sem munição": decide(replace(frame, own=empty), opening, tile, clear, clear).action == "hold",
            "usar chute de Super com carga": decide(
                replace(frame, own=replace(empty, super="ready")), opening, tile, clear, clear
            ).action == "super_kick",
            "cobrir gol sem aliado": alone.move == defence.target,
            "disputar sem duplicar cobertura": not covered.retreat and (covered.move is None or covered.move[1] <= own.position[1]),
            "respeitar parede no ataque": wall_attack_allowed or behind_wall.action not in attack_actions,
        },
        TRIO: {
            "sair do gás": escape.retreat and escape.move == gas_exit,
            "coletar cubo seguro": collect.move == (490, 320),
            "economizar disparo sem munição": dry.action not in attack_actions,
            "respeitar parede no ataque": wall_attack_allowed or walled_trio.action not in attack_actions,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brawlers", nargs="*", help="Use o elenco completo quando a lista estiver vazia")
    args = parser.parse_args()
    catalog = load_catalog()
    opponent = catalog.get("poco")
    profiles = [catalog.get(name) for name in args.brawlers] if args.brawlers else catalog.roster()
    if not profiles or not opponent or any(profile is None for profile in profiles):
        parser.error("Não foi possível confirmar todos os perfis de combate.")
    rows = []
    for profile in profiles:
        for mode, cases in simulate(profile, opponent).items():
            rows.append({"brawler": profile.name, "mode": mode, "scenarios": len(cases),
                         "failures": [name for name, passed in cases.items() if not passed]})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(row["failures"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
