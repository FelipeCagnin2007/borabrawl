from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from brawl_ball import BallPlan
from brawl_ball_catalog import load_catalog
from brawl_ball_combat import decide
from brawl_ball_vision import CombatFrame, Fighter
from circuit_arena import Arena
from circuit_audit import audit_csv, compare_outcomes, outcome, receipt_metrics, reconciled_matches
from circuit_campaign import SLOTS, engine_revision
from circuit_field import active_policy, automatic_trial, compare_candidate, promote_candidate
from circuit_objectives import Objective, team_decision
from circuit_policy import DEFAULT, effective, revision, save_json
from circuit_review import holdout, review_device, trophy_model
from circuit_rules import BALL, BOUNTY, CIRCUIT, GEMS, HEIST, TRIO, ZONE
from gameplay_review import MatchReview


def row(attempt, *, mode=BALL, result="victory", **fields):
    return {"attempt_id": attempt, "completed_at": 10000, "source": "device", "started": True, "confirmed": True,
            "mode": mode, "brawler": "darryl", "result": result, "map_id": 10, "started_trophies": 550,
            "loadout": {"power": 8}, "game_build": "test", "venue": "samsung", "engine": engine_revision(),
            "strategy": "base", "circuit": CIRCUIT, "own_goals": 1, "seconds": 60,
            "statistics": {"deaths": 0, "eliminations": 1}, "statistics_confirmed": True,
            "gesture_ms": {"p95": 180}, "trophies_observed": True, "trophy_delta": 7, **fields}


class AuditTests(unittest.TestCase):
    def test_trials_without_overlap_end_even_when_the_gameplay_engine_changed(self):
        slot = next(slot for slot in SLOTS if slot.mode == GEMS)
        key = f"{slot.mode}/{slot.brawler}"
        with TemporaryDirectory() as folder:
            state = Path(folder)
            history = state / "gameplay_matches.jsonl"
            baseline = active_policy(state)
            candidate = {**baseline, "pairs": {key: {"hazard_margin": 36}}}
            version = revision(candidate)
            save_json(state / "versions" / f"{version}.json", candidate)
            save_json(state / "automatic_trial.json", {"version": version, "baseline": revision(baseline)})
            ledger = MatchReview(history)
            for i in range(24):
                group, policy = ("reference", baseline) if i % 2 else ("candidate", candidate)
                ledger.append(row(f"attempt-{i}", mode=slot.mode, brawler=slot.brawler, completed_at=i + 100,
                                  engine="old-engine", map="", map_id=None,
                                  trial={"candidate": version, "group": group, "slot": key},
                                  tuning=asdict(effective(policy, slot.mode, slot.brawler))))
            progress = {member: {"current": 2 if member == slot else 0} for member in SLOTS}
            trial, result = automatic_trial(state, history, progress, {GEMS}, {"engine": "current-engine", "venue": "samsung"})
            self.assertIsNone(trial)
            self.assertEqual(result["reason"], "sem_pares_comparaveis")
            self.assertEqual(result["attempts"], 24)
            self.assertFalse((state / "automatic_trial.json").exists())
            self.assertFalse(result["passed"])
            self.assertEqual(active_policy(state), baseline)

    def test_device_review_distinguishes_inactivity_from_incomplete_evidence(self):
        with TemporaryDirectory() as folder:
            history = Path(folder) / "gameplay_matches.jsonl"
            review = MatchReview(history)
            review.append(row("offline", mode=BOUNTY, brawler="najia", confirmed=False, result=None,
                              reason="Desconexão por inatividade antes da confirmação do resultado."))
            review.append(row("covered", mode=BOUNTY, brawler="najia", confirmed=False, result=None,
                              reason="Uma recompensa cobriu a tela antes de confirmar o resultado."))
            review.append(row("other", mode=BOUNTY, brawler="carl", confirmed=True))
            result = review_device(history, mode=BOUNTY, brawler="najia", limit=30)
            self.assertEqual(result["attempts"], 2)
            self.assertEqual(result["matches"], 0)
            self.assertEqual(result["failures"], {"desconexao_por_inatividade": 1, "evidencia_incompleta": 1})

    def test_delayed_receipt_is_deduplicated_and_second_places_stay_distinct(self):
        first = row("a", mode=TRIO, result="unknown", confirmed=False, trophies_observed=False)
        receipt = row("r", mode=TRIO, trophy_adjusts="a", trophy_delta=5)
        result = row("late", mode=TRIO, result="2nd", reconciles_attempt="a")
        pending = row("p", mode=TRIO, result="4th", trophies_observed=False, trophy_delta=-8)
        merged = reconciled_matches([first, first, receipt, result, pending])
        self.assertEqual([outcome(match) for match in merged], ["second", "loss"])
        self.assertEqual(receipt_metrics(merged)["trophies_per_match"], 5)
        self.assertEqual(receipt_metrics(merged)["trophy_matches"], 1)
        self.assertEqual(receipt_metrics(merged)["trophies_per_hour"], 300)
        self.assertIn("2nd,5", audit_csv(merged))

    def test_contrast_counts_only_comparable_context_and_reports_signal_coverage(self):
        defeat = row("a", result="defeat", trophy_delta=-3, statistics={"deaths": 2})
        win = row("b", statistics={}, trophies_observed=False)
        different = row("c", result="defeat", map_id=49)
        report = compare_outcomes(reconciled_matches([defeat, win, different]))
        self.assertEqual(report["cohorts"], 1)
        self.assertEqual(report["loss"]["signals"]["morte"], {"samples": 1, "count": 1})
        self.assertNotIn("morte", report["win"]["signals"])
        self.assertEqual(report["win"]["trophy_matches"], 0)

    def test_holdout_reserves_the_latest_sessions_and_one_entire_map(self):
        data = [row(str(i), completed_at=20000 + i, session=session, map_id=map_id)
                for i, (session, map_id) in enumerate((("old", 2), ("old", 3), ("middle", 2), ("last", 3)))]
        search, sessions, maps = holdout(reconciled_matches(data), BALL)
        self.assertEqual(sessions, ("middle", "last"))
        self.assertEqual(maps, {3})
        self.assertEqual([match["attempt_id"] for match in search], ["0"])
        self.assertEqual(trophy_model(search, "darryl"), {})

    def test_real_promotion_rejects_more_wins_with_a_lower_trophy_balance(self):
        slot = SLOTS[0]
        with TemporaryDirectory() as folder:
            state = Path(folder)
            history = state / "gameplay_matches.jsonl"
            baseline = active_policy(state)
            candidate = {**baseline, "pairs": {f"{slot.mode}/{slot.brawler}": {"objective_play": 1}}}
            version = revision(candidate)
            save_json(state / "versions" / f"{version}.json", candidate)
            review = MatchReview(history)
            for index in range(20):
                for group, policy in (("reference", baseline), ("candidate", candidate)):
                    reviewed = group == "candidate"
                    review.append(row(f"{group}-{index}", completed_at=100 + index * 2 + reviewed,
                                      trial={"candidate": version, "group": group},
                                      result="victory" if reviewed or index >= 10 else "defeat",
                                      trophies_observed=True, trophy_delta=5 if reviewed else 16 if index >= 10 else -1,
                                      tuning=asdict(effective(policy, slot.mode, slot.brawler))))
            result = compare_candidate(state, history, version)
            self.assertFalse(result["passed"])
            change = result["checks"][0]["change"]
            self.assertEqual(change["win_rate"]["delta"], .5)
            self.assertEqual(change["trophies_per_match"]["delta"], -2.5)

    def test_field_guard_uses_comparable_capture_and_safe_observations(self):
        objectives = {
            ZONE: ({"zone_readings": 20, "zone_ms": 12000}, {"zone_readings": 20, "zone_ms": 6000}),
            HEIST: ({"score_readings": 5, "first_score": [100, 100], "last_score": [60, 20]},
                    {"score_readings": 5, "first_score": [100, 100], "last_score": [30, 20]}),
        }
        for (mode, (before, after)) in objectives.items():
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                slot = next(slot for slot in SLOTS if slot.mode == mode)
                state = Path(folder)
                baseline = active_policy(state)
                candidate = {**baseline, "pairs": {f"{mode}/{slot.brawler}": {"objective_play": 1}}}
                version = revision(candidate)
                save_json(state / "versions" / f"{version}.json", candidate)
                review = MatchReview(state / "gameplay_matches.jsonl")
                for index in range(20):
                    for group, policy, observation in (("reference", baseline, before), ("candidate", candidate, after)):
                        review.append(row(f"{group}-{index}", mode=mode, brawler=slot.brawler, completed_at=index + 1,
                                          trial={"candidate": version, "group": group}, objective_metrics=observation,
                                          trophy_delta=8 if group == "candidate" else 7,
                                          tuning=asdict(effective(policy, mode, slot.brawler))))
                checked = compare_candidate(state, review.path, version)
                self.assertFalse(checked["passed"])
                self.assertEqual(checked["checks"][0]["objective"]["pairs"], 20)
                self.assertTrue(checked["checks"][0]["objective"]["regressed"])

    def test_followup_rolls_back_after_consistent_real_trophy_regression(self):
        slot = SLOTS[0]
        key = f"{slot.mode}/{slot.brawler}"
        with TemporaryDirectory() as folder:
            state = Path(folder)
            history = state / "gameplay_matches.jsonl"
            baseline = active_policy(state)
            candidate = {**baseline, "pairs": {key: {"objective_play": 1}}}
            version = revision(candidate)
            save_json(state / "versions" / f"{version}.json", candidate)
            review = MatchReview(history)
            for index in range(20):
                for group, policy in (("reference", baseline), ("candidate", candidate)):
                    review.append(row(f"{group}-{index}", completed_at=100 + index, trophy_delta=8 if group == "candidate" else 7,
                                      trial={"candidate": version, "group": group, "slot": key},
                                      tuning=asdict(effective(policy, slot.mode, slot.brawler))))
            self.assertTrue(promote_candidate(state, history, version)["passed"])
            for index in range(20):
                review.append(row(f"normal-{index}", completed_at=time.time(), policy_version=version,
                                  trophy_delta=4, tuning=asdict(effective(candidate, slot.mode, slot.brawler))))
            progress = {member: {"current": 0} for member in SLOTS}
            trial, result = automatic_trial(state, history, progress, {BALL}, {})
            self.assertIsNone(trial)
            self.assertTrue(result["rollback"])
            self.assertEqual(active_policy(state), baseline)


class ObjectiveTests(unittest.TestCase):
    def test_gem_carrier_protects_countdown_with_two_gems(self):
        hero = Fighter((480, 280), (load_catalog().get("Ash"),), (9,), (7000, 7400), 1.0, (3, 3), "unready")
        frame = CombatFrame(hero, (), (Fighter((470, 340)),), (10, 7), 60)
        objective = Objective(pickups=((480, 240),), score=(10, 7), seconds=60, gems=2)
        clear = lambda *_: True
        before = team_decision(GEMS, frame, objective, 32, clear, clear, tuning=DEFAULT)
        after = team_decision(GEMS, frame, objective, 32, clear, clear, tuning=replace(DEFAULT, objective_play=1))
        self.assertFalse(before.retreat)
        self.assertTrue(after.retreat)
        self.assertTrue(after.objective_priority)

    def test_ball_carrier_passes_only_when_there_is_a_covered_outlet(self):
        hero = Fighter((480, 350), (load_catalog().get("Darryl"),), (9,), (7000, 7300), .96, (3, 3), "unready")
        enemy = Fighter((480, 74), (load_catalog().get("Shelly"),), (9,), (7600, 7600), 1.0, (3, 3), "ready")
        ally = Fighter((580, 322), health=(6000, 6200), fraction=.90)
        frame = CombatFrame(hero, (enemy,), (ally,), (0, 0), 70)
        plan = BallPlan("Conduzindo", (480, 96), holding=True, objective="advance")
        def clear(start, end):
            return {start, end} != {enemy.position, ally.position}
        self.assertNotEqual(decide(frame, plan, 32, clear, clear).action, "kick")
        move = decide(frame, plan, 32, clear, clear, objective_play=True)
        self.assertEqual((move.action, move.target), ("kick", ally.position))
        blocked = lambda _, end: end != ally.position
        self.assertNotEqual(decide(frame, plan, 32, blocked, clear, objective_play=True).action, "kick")

    def test_trio_arena_preserves_second_place(self):
        arena = Arena(TRIO, "shelly", DEFAULT, 6)
        for actor in arena.actors:
            actor.hp = actor.maximum if actor.side == 1 else 0
            actor.position = (450, 225)
        arena._objectives()
        self.assertEqual(arena.outcome().result, "2nd")
        self.assertFalse(arena.outcome().won)
