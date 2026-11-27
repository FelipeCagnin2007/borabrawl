"""Summarize matches or compare policy decisions on a saved game observation."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from brawl_ball import BallPlan
from brawl_ball_catalog import Ability, Brawler, decode_hypercharge
from brawl_ball_combat import decide
from brawl_ball_vision import CombatFrame, Fighter
from circuit_objectives import Objective, team_decision
from circuit_policy import DEFAULT, Tuning, effective, load_policy
from circuit_rules import EVENTS
from gameplay_review import (
    BALL, QUALITY_CAMPAIGN, TRIO, MatchReview, MatchSlot,
    observed_trophy_delta, trophy_adjustments, validation_results,
)
from showdown_trio import decide_trio
from utils import normalize_brawler_name, resolve_project_path
from validation_campaign import strategy_versions


def _fighter(data):
    profiles = []
    for row in data["profiles"]:
        profiles.append(Brawler(**{**row, "attack": Ability(**row["attack"]), "super": Ability(**row["super"]),
                                   "gadgets": tuple(map(tuple, row.get("gadgets", ()))),
                                   "star_powers": tuple(map(tuple, row.get("star_powers", ()))),
                                   "hypercharge": decode_hypercharge(row.get("hypercharge"))}))
    fields = {**data, "profiles": tuple(profiles)}
    for key in ("position", "levels", "health", "ammo", "velocity"):
        if fields.get(key) is not None:
            fields[key] = tuple(fields[key])
    return Fighter(**fields)


def replay(path, *, policy=None):
    from brawl_ball_control import BallControl
    from play import Play

    data = json.loads(path.read_text(encoding="utf-8"))
    mode, brawler = data["match"]["mode"], data["match"]["brawler"]
    for label, scene in data["scenes"].items():
        observed, geometry = scene.get("observation"), scene.get("geometry")
        if not observed or not geometry:
            continue
        frame = CombatFrame(_fighter(observed["own"]), tuple(map(_fighter, observed["enemies"])),
                            tuple(map(_fighter, observed["allies"])), observed["score"], observed["seconds"])

        def clear(origin, target):
            return not BallControl._projectile_blocked(Play, origin, target, geometry["sight"])

        def passable(origin, target):
            return not Play.walls_block_swept_circle(origin, target, 13, geometry["walls"])

        timing = {name: geometry[name] for name in ("time_holding", "can_probe")}
        timing["input_delay"] = geometry.get("input_delay", 0.10)
        ball = BallPlan(**scene["ball"]) if scene["ball"] else None
        if policy is None and "tuning" not in geometry and mode == BALL:
            decisions = {policy: asdict(decide(frame, ball, geometry["tile"], clear, passable,
                                                candidate=policy == "candidate", **timing))
                         for policy in ("reference", "candidate")}
        else:
            reference = Tuning(**geometry["tuning"]) if "tuning" in geometry else DEFAULT
            settings = {"reference": reference}
            if policy is not None:
                settings["candidate"] = effective(policy, mode, brawler)
            decisions = {}
            for label_name, tune in settings.items():
                options = {**timing, "input_delay": min(.29, max(.07, timing["input_delay"] +
                                                                (tune.lead_ms - reference.lead_ms) / 1000))}
                if mode == TRIO:
                    decision = decide_trio(frame, geometry["tile"], clear, passable,
                                           cubes=geometry.get("cubes", ()), escape=geometry.get("escape"),
                                           retreat_percent=tune.retreat_percent, **options)
                elif mode == BALL:
                    decision = decide(frame, ball, geometry["tile"], clear, passable,
                                      retreat_percent=tune.retreat_percent, **options)
                else:
                    decision = team_decision(mode, frame, Objective(**geometry.get("objective", {})), geometry["tile"],
                                             clear, passable, tuning=tune, **options)
                decisions[label_name] = asdict(decision)
        print(json.dumps({"scene": label, "recorded": scene["reason"], "decisions": decisions}, ensure_ascii=False))


def summary(review):
    groups = {}
    adjustments = trophy_adjustments(review.rows)
    for mode in (BALL, TRIO):
        rows = [row for row in review.rows if row["mode"] == mode and not row.get("trophy_adjusts")]
        groups[mode] = {"games": len(rows), "outcomes": dict(Counter(row["result"] for row in rows)),
                        "signed_trophies": sum(observed_trophy_delta(row, adjustments) or 0 for row in rows),
                        "review": review.summary(mode)}
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path(resolve_project_path("logs/gameplay_matches.jsonl")))
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--policy", type=Path, help="Compara uma calibração candidata no replay")
    parser.add_argument("--top3", action="store_true", help="Relata as 21 séries confirmadas pelo Samsung")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--validation", nargs="*", metavar="BRAWLER",
                        help="Relata as sequências da versão atual, incluindo os brawlers informados")
    args = parser.parse_args()
    if args.replay:
        replay(args.replay, policy=load_policy(args.policy) if args.policy else None)
        return
    last = None
    while True:
        review = MatchReview(args.history)
        if args.top3:
            from circuit_campaign import engine_revision, progress_payload, reports

            data = progress_payload(reports(review.rows, engine=engine_revision()))
        elif args.validation is None:
            data = summary(review)
        else:
            state_dir = args.history.resolve().parent.parent
            os.environ.setdefault("BORABRAWL_STATE_DIR", str(state_dir))
            try:
                roster = json.loads((state_dir / "data/validation_roster.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                roster = {}
            names = args.validation or roster.get("brawlers") or sorted(
                {row["brawler"] for row in review.rows if row.get("validation")})
            slots = [MatchSlot(normalize_brawler_name(brawler), mode) for brawler in names for mode in (BALL, TRIO)]
            game_build = roster.get("game_build") or next((row.get("game_build") for row in reversed(review.rows)
                                                          if row.get("validation")), None)
            quality = roster.get("criteria") == QUALITY_CAMPAIGN
            versions = strategy_versions(slots, game_build, quality=quality)
            data = [{"brawler": slot.brawler, "mode": slot.mode, **report}
                    for slot, report in validation_results(review.rows, slots, versions, quality=quality).items()
                    if slot in versions]
        if data != last:
            print(json.dumps(data, ensure_ascii=False), flush=True)
            last = data
        if not args.follow:
            return
        try:
            time.sleep(10)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
