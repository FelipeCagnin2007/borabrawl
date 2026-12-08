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
from circuit_audit import audit_csv, compare_outcomes, load_audit, outcome, receipt_metrics, reconciled_matches
from circuit_hazards import Area
from circuit_objectives import Objective, team_decision
from circuit_policy import DEFAULT, Tuning, effective, load_policy
from circuit_rules import EVENTS
from circuit_tactics import specialize
from combat_adaptation import COMBAT_FEATURES, CombatAdaptation, requires_clear, shot_end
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


def replay(path, *, policy=None, combat_features=()):
    from brawl_ball_control import BallControl
    from play import Play

    data = json.loads(path.read_text(encoding="utf-8"))
    mode, brawler = data["match"]["mode"], data["match"]["brawler"]
    for label, scene in sorted(data["scenes"].items(), key=lambda item: item[1].get("seconds", 0)):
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
        objective = Objective(**geometry.get("objective", {}))
        hazards = tuple(Area(**area) for area in geometry.get("hazards", ()))
        projection = {}
        if policy is None and not combat_features and "tuning" not in geometry and mode == BALL:
            decisions = {policy: asdict(decide(frame, ball, geometry["tile"], clear, passable,
                                                candidate=policy == "candidate", **timing))
                         for policy in ("reference", "candidate")}
        else:
            reference = Tuning(**geometry["tuning"]) if "tuning" in geometry else DEFAULT
            settings = {"reference": reference}
            if policy is not None or combat_features:
                settings["candidate"] = effective(policy, mode, brawler) if policy is not None else reference
            decisions = {}
            for label_name, tune in settings.items():
                options = {**timing, "input_delay": min(.29, max(.07, timing["input_delay"] +
                                                                (tune.lead_ms - reference.lead_ms) / 1000))}
                if mode == TRIO:
                    decision = decide_trio(frame, geometry["tile"], clear, passable,
                                           cubes=geometry.get("cubes", ()), escape=geometry.get("escape"),
                                           retreat_percent=tune.retreat_percent, objective_play=tune.objective_play, **options)
                elif mode == BALL:
                    decision = decide(frame, ball, geometry["tile"], clear, passable,
                                      retreat_percent=tune.retreat_percent, objective_play=tune.objective_play, **options)
                else:
                    decision = team_decision(mode, frame, objective, geometry["tile"],
                                             clear, passable, tuning=tune, **options)
                if tune.role_play:
                    decision = specialize(mode, brawler, frame, decision, geometry["tile"], clear, passable, ball=ball,
                                          objective=objective,
                                          cubes=geometry.get("cubes", ()), escape=geometry.get("escape"))
                if label_name == "candidate" and combat_features:
                    decision = CombatAdaptation(combat_features).choose(
                        frame, decision, mode=mode, tile=geometry["tile"], clear=clear, walk=passable,
                        now=scene.get("seconds", 0), delay=options["input_delay"],
                        protect=bool(decision.objective_priority or ball and (ball.holding or ball.defensive)),
                        emergency=geometry.get("escape") is not None, objective=objective, ball=ball, hazards=hazards)
                origin = frame.own.position
                projection[label_name] = {
                    "blocked_shot": bool(decision.target and requires_clear(decision) and not clear(
                        decision.aim_origin or origin, shot_end(decision.aim_origin or origin, decision.target,
                                                              decision, geometry["tile"]))),
                    "blocked_step": bool(decision.move and not passable(origin, decision.move)),
                }
                decisions[label_name] = asdict(decision)
        print(json.dumps({"scene": label, "recorded": scene["reason"], "decisions": decisions,
                          "projection": projection}, ensure_ascii=False))


def summary(review):
    groups = {}
    adjustments = trophy_adjustments(review.rows)
    for mode in (BALL, TRIO):
        rows = [row for row in review.rows if row["mode"] == mode and not row.get("trophy_adjusts")]
        groups[mode] = {"games": len(rows), "outcomes": dict(Counter(row["result"] for row in rows)),
                        "signed_trophies": sum(observed_trophy_delta(row, adjustments) or 0 for row in rows),
                        "review": review.summary(mode)}
    return groups


def prestige_comparison(raw):
    from statistics import median
    from prestige_mode import PRESTIGE_STRATEGY, _match_seconds

    rows = [row for row in reconciled_matches(raw) if row.get("profile") == "prestige" and row["confirmed"]]
    candidate = [row for row in rows if row.get("prestige_strategy") == PRESTIGE_STRATEGY][:30]
    if not candidate:
        return {"candidate": 0, "status": "Aguardando partidas com o seletor novo"}

    def cohort(row):
        trophies = row.get("verified_start")
        trophy_band = trophies // 250 if type(trophies) is int else None
        return row.get("prestige_account"), row["brawler"], trophy_band

    def measure(matches):
        confirmed = [row for row in matches if type(row.get("observed_delta")) is int]
        timed = [(row, _match_seconds(row)) for row in confirmed]
        timed = [(row, seconds) for row, seconds in timed if seconds]
        with_cycle = [row for row in confirmed if row.get("prestige_cycle_seconds")]
        return {
            "matches": len(matches), "trophy_receipts": len(confirmed),
            "observed_balance": sum(row["observed_delta"] for row in confirmed) if confirmed else None,
            "launch_to_result_rate": round(3600 * sum(row["observed_delta"] for row, _ in timed)
                                           / sum(seconds for _, seconds in timed), 1) if timed else None,
            "cycle_rate": round(3600 * sum(row["observed_delta"] for row in with_cycle)
                                / sum(row["prestige_cycle_seconds"] for row in with_cycle), 1) if with_cycle else None,
            "setup_median_seconds": (round(median(max(0, row["prestige_cycle_seconds"] - seconds)
                                                 for row, seconds in timed if row in with_cycle), 1)
                                     if any(row in with_cycle for row, _ in timed) else None),
            "modes": dict(Counter(row["mode"] for row in matches)),
            "maps": dict(Counter(row.get("map") or "indisponível" for row in matches)),
        }

    comparison = []
    for key in dict.fromkeys(map(cohort, candidate)):
        group = [row for row in candidate if cohort(row) == key]
        baseline = [row for row in rows if cohort(row) == key and not row.get("prestige_strategy")
                    and row["completed_at"] < candidate[0]["completed_at"]][-30:]
        comparison.append({"brawler": key[1], "band": key[2], "baseline": measure(baseline),
                           "candidate": measure(group)})
    return {"candidate": len(candidate), "target": 30, "comparison": comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path(resolve_project_path("logs/gameplay_matches.jsonl")))
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--policy", type=Path, help="Compara uma calibração candidata no replay")
    parser.add_argument("--combat-features", nargs="+", choices=COMBAT_FEATURES)
    parser.add_argument("--prestige", action="store_true", help="Compara a amostra inicial do seletor do Prestígio")
    parser.add_argument("--top3", action="store_true", help="Relata as 21 séries confirmadas pelo Samsung")
    parser.add_argument("--audit", action="store_true", help="Compara vitórias e derrotas de todo o histórico do Samsung")
    parser.add_argument("--csv", type=Path, help="Exporta a auditoria partida a partida")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--validation", nargs="*", metavar="BRAWLER",
                        help="Relata as sequências da versão atual, incluindo os brawlers informados")
    args = parser.parse_args()
    if args.audit or args.csv:
        rows = load_audit(args.history.resolve().parent.parent, history=args.history)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            args.csv.write_text(audit_csv(rows), encoding="utf-8")
        report = {"outcomes": dict(Counter(map(outcome, rows))), "legacy": sum(
            row["audit_kind"] != "gameplay" for row in rows), "modes": {}}
        for mode in EVENTS:
            selected = [row for row in rows if row["mode"] == mode]
            report["modes"][mode] = {"outcomes": dict(Counter(map(outcome, selected))),
                                     **receipt_metrics(selected), "contrast": compare_outcomes(selected)}
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return
    if args.replay:
        replay(args.replay, policy=load_policy(args.policy) if args.policy else None, combat_features=args.combat_features or ())
        return
    last = None
    while True:
        review = MatchReview(args.history)
        if args.prestige:
            data = prestige_comparison(review.rows)
        elif args.top3:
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
        if not args.follow or args.prestige and data["candidate"] >= 30:
            return
        try:
            time.sleep(30 if args.prestige else 10)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
