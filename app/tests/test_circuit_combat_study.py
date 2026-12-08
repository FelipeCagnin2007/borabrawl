from dataclasses import replace
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from brawl_ball_catalog import Ability
from brawl_ball_combat import Decision, Shot
from brawl_ball_vision import CombatFrame, Fighter
from circuit_combat_study import STUDY, CombatStudy, enabled_features, rollback_slot
from circuit_episodes import KINDS, EpisodeRecorder, episode_motion, episode_wall_lines
from circuit_hazards import Area
from circuit_policy import revision, save_json
from circuit_rules import BALL, EVENTS, GEMS, TRIO
from combat_adaptation import BURST_FEATURE, FEATURES, RELEASE_AIM, SURVIVAL_FEATURE, CombatAdaptation, LocalGeometry, MotionProgress
from combat_geometry import SHARED_GEOMETRY
from combat_trace import CombatTrace
from gameplay_review import MatchSlot
from phone_skins import SkinCache
from phone_trophies import TrophyReading, _read_loss_delta
from tools.circuit_device import _prepare_combat_study
from usb_events import Event, _event_card, lobby_rotation_seconds


class CombatEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.origin = (400, 250)
        self.enemy = Fighter((464, 250), fraction=1., track_id=7)
        self.view = CombatFrame(Fighter(self.origin, fraction=1., ammo=(3, 3)), (self.enemy,), (), None, None)
        self.attack = Ability("line", 7, damage=900, speed=10)
        self.cast = Decision("Ataque", action="attack", target=self.enemy.position, ability=self.attack, track_id=7)
        self.frame = SimpleNamespace(raw=None, timestamp=10., number=10)
        self.clear = lambda *args: True

    def test_cached_walls_move_with_camera_and_need_two_missing_scans(self):
        geometry = LocalGeometry()
        wall = [(405, 40, 425, 60)]
        self.assertEqual(geometry.update(1, 10., (0, 0), wall, wall, 10.)[0], tuple(wall))
        self.assertEqual(geometry.update(1, 10., (10, 4), wall, wall, 10.12)[0], ((415, 44, 435, 64),))
        self.assertEqual(geometry.update(2, 10.2, (10, 4), (), (), 10.2)[0], ((415, 44, 435, 64),))
        self.assertEqual(geometry.update(3, 10.4, (10, 4), (), (), 10.4)[0], ())
        self.assertFalse(geometry.update(3, 10.4, (10, 4), (), (), 11.3)[2])

    def test_saved_joystick_and_world_position_give_the_same_movement_as_live_samples(self):
        recorder = EpisodeRecorder()
        for index in range(12):
            shift = (index * 5, index * 3)
            position = tuple(a + b for a, b in zip(self.origin, shift))
            view = replace(self.view, own=replace(self.view.own, position=position))
            recorder.sample(view, self.cast, index * .25, sent=False, movement=True, latency=-1,
                            command=(32, 2), camera=shift)
        movement = recorder.movement_evidence()
        self.assertEqual(movement, episode_motion(recorder.payload({})))
        self.assertEqual(movement["command_ms"], 2500)
        self.assertEqual(movement["stalled_ms"], 2000)

    def test_half_second_without_movement_requires_a_command_before_it_counts(self):
        motion = MotionProgress()
        for stamp in (0, .2, .4, .65):
            motion.observe(self.origin, stamp, 32)
        self.assertEqual(motion.stalled_ms, 0)
        motion.sent((1, 0), self.origin, .65, 32)
        for stamp in (.9, 1.1, 1.34):
            motion.observe(self.origin, stamp, 32)
        self.assertTrue(motion.stalled)
        self.assertGreater(motion.stalled_ms, 0)
        motion.observe((418, 250), 1.50, 32)
        self.assertFalse(motion.stalled)

    def test_target_binding_ignores_closer_brawler_that_took_the_damage(self):
        trace = CombatTrace(CombatAdaptation())
        nearer = Fighter((452, 250), fraction=.4, track_id=19)
        changed = replace(self.view, enemies=(nearer, self.enemy))
        trace.observe(self.view, self.frame, (0, 0), 32, self.clear)
        trace.record(self.view, self.cast, "attack", self.origin, self.enemy.position, 32, 10., 10., (0, 0), self.clear)
        trace.observe(changed, SimpleNamespace(raw=None, timestamp=10.24, number=24), (0, 0), 32, self.clear)
        self.assertEqual(trace.shots[0]["outcome"], "unknown")
        health_drop = replace(changed, enemies=(nearer, replace(self.enemy, fraction=.8)))
        trace.observe(health_drop, SimpleNamespace(raw=None, timestamp=10.3, number=28), (0, 0), 32, self.clear)
        self.assertEqual(trace.shots[0]["outcome"], "hit")

    def test_geometry_in_every_frame_keeps_wall_distinct_from_a_missing_target(self):
        trace = CombatTrace(CombatAdaptation())
        trace.observe(self.view, self.frame, (0, 0), 32, self.clear)
        trace.record(self.view, self.cast, "attack", self.origin, self.enemy.position, 32, 10., 10., (0, 0),
                     self.clear, obstacle=(13, 7, 14, 8))
        trace.observe(replace(self.view, enemies=()), SimpleNamespace(raw=None, timestamp=10.6, number=44),
                      (0, 0), 32, self.clear)
        self.assertEqual(trace.shots[0]["outcome"], "wall")
        trace.record(self.view, self.cast, "attack", self.origin, self.enemy.position, 32, 10.7, 10.7, (0, 0),
                     self.clear, obstacle=(13, 7, 14, 8))
        trace.observe(replace(self.view, enemies=()), SimpleNamespace(raw=None, timestamp=11.3, number=84),
                      (0, 0), 32, lambda *args: False)
        self.assertEqual(trace.shots[1]["outcome"], "unknown")
        self.assertEqual(trace.metrics()["repeated_walls"], 1)

    def test_wall_line_check_requires_matching_cast_with_a_fresh_scan_at_release(self):
        episode = {"infos": {"elapsed_ms": [100, 200, 300, 400, 500, 600],
                             "executed": [KINDS["attack"], KINDS["attack"], KINDS["attack"],
                                          KINDS["attack"], KINDS["quick_shot"], KINDS["super"]],
                             "geometry_age_ms": [250, 220, 480, 250, 50, 50],
                             "latency_ms": [140, 180, 110, 170, 100, 100], "target_track": [7, 7, 7, 8, 7, 7]},
                   "combat_trace": {"schema": 1, "shots": [
                       {"t_ms": stamp, "kind": kind, "track": 7, "possible_wall": stamp == 200}
                       for stamp, kind in ((100, "attack"), (200, "attack"), (300, "attack"), (400, "attack"),
                                           (510, "quick_shot"), (600, "super"))]}}
        self.assertEqual(episode_wall_lines(episode), {"clear": 1, "blocked": 1, "unknown": 3})

    def test_a_later_death_keeps_the_earlier_video_evidence(self):
        trace = CombatTrace(CombatAdaptation())
        pixels = np.zeros((12, 20, 3), dtype=np.uint8)
        for stamp in (10, 10.5, 12, 12.5):
            frame = SimpleNamespace(raw=pixels, timestamp=stamp)
            if stamp in {10.5, 12.5}:
                trace.death(frame)
            else:
                trace.observe_image(frame)
        examples = trace.examples()
        self.assertIn("combat-respawn-1-01", examples)
        self.assertIn("combat-respawn-2-01", examples)

    def test_blocked_target_is_replaced_and_arcing_attack_keeps_its_path(self):
        state = CombatAdaptation(("walls",))
        alternate = Fighter((415, 190), fraction=.6, track_id=8)
        visual = replace(self.view, enemies=(self.enemy, alternate))
        checks = dict(mode=GEMS, tile=32, clear=lambda a, b: b[1] < 220, walk=self.clear, now=10)
        self.assertEqual(state.choose(visual, self.cast, **checks).track_id, 8)
        lob = replace(self.cast, ability=replace(self.attack, aim="lob"))
        self.assertEqual(state.choose(visual, lob, **checks), lob)

    def test_aim_calibration_waits_for_repeated_signed_errors_and_resets(self):
        state = CombatAdaptation(("aim",))
        for _ in range(3):
            state.feedback(7, "line", .034)
        self.assertEqual(state._lead(self.enemy, "line", .1), .1)
        state.feedback(7, "line", .034)
        self.assertAlmostEqual(state._lead(self.enemy, "line", .1), .128)
        self.assertEqual(state._lead(replace(self.enemy, track_id=8), "line", .1), .1)
        state.reset()
        self.assertEqual(state._lead(self.enemy, "line", .1), .1)

    def test_detour_checks_the_swept_path_and_releases_after_clearing_the_wall(self):
        from play import Play

        wall = ((422, 219, 445, 281),)
        walk = lambda a, b: not Play.walls_block_swept_circle(a, b, 13, wall)
        action = Decision("Atravessando a faixa", move=(475, 250))
        state = CombatAdaptation(("movement",))
        checks = dict(mode=BALL, tile=32, clear=self.clear, walk=walk)
        result = state.choose(self.view, action, now=10, **checks)
        self.assertIsNotNone(result.move)
        self.assertTrue(walk(self.origin, result.move))
        self.assertNotEqual(result.move, action.move)
        in_front = replace(self.view, own=replace(self.view.own, position=(470, 215)))
        result = state.choose(in_front, action, now=11, **checks)
        self.assertEqual(result.move, action.move)

    def test_survival_checks_the_final_detour_after_routing_around_a_wall(self):
        hurt = replace(self.view, own=replace(self.view.own, fraction=.40, health=(2000, 2000), taking_damage=True))
        state = CombatAdaptation(("movement", SURVIVAL_FEATURE))
        preferred, detour = Decision("Rota", move=(450, 220)), Decision("Desvio", move=(450, 275))
        danger = lambda point, *args, **kwargs: (3600 if point[1] >= 260 else 200, False)
        with patch.object(state, "_choose", return_value=detour), patch("combat_survival._danger", side_effect=danger):
            changed = state.choose(hurt, preferred, mode=BALL, tile=32, clear=self.clear, walk=self.clear, now=10)
        self.assertTrue(changed.retreat)
        self.assertNotEqual(changed.move, detour.move)
        self.assertEqual(state.changes["survival_interventions"], 1)

    def test_survival_uses_a_recent_health_reading_only_while_it_is_fresh(self):
        hurt = replace(self.view, own=replace(self.view.own, fraction=.25, health=(1400, 1400)))
        covered = replace(hurt, own=replace(hurt.own, fraction=None, health=None))
        state = CombatAdaptation((SURVIVAL_FEATURE,))
        state.observe(hurt, 10., (0, 0), 32)
        attack = Decision("Avançando", move=(455, 250))
        danger = lambda point, *args, **kwargs: (2100 if point[0] >= 423 else 150, False)
        with patch("combat_survival._danger", side_effect=danger):
            fresh = state.choose(covered, attack, mode=GEMS, tile=32, clear=self.clear, walk=self.clear, now=10.3)
            expired = state.choose(covered, attack, mode=GEMS, tile=32, clear=self.clear, walk=self.clear, now=10.8)
        self.assertTrue(fresh.retreat)
        self.assertIs(expired, attack)

    def test_burst_recovery_retreats_after_the_enemy_and_health_bar_disappear(self):
        state = CombatAdaptation((BURST_FEATURE,))
        state.observe(self.view, 10., (0, 0), 32)
        hurt = replace(self.view, own=replace(self.view.own, position=(452, 250), fraction=.28), enemies=())
        state.observe(hurt, 10.4, (15, 0), 32)
        covered = replace(hurt, own=replace(hurt.own, fraction=None))
        state.observe(covered, 10.55, (15, 0), 32)
        push = Decision("Avançando", (490, 250))
        checks = dict(mode=GEMS, tile=32, clear=self.clear, walk=self.clear, offset=(15, 0))
        chosen = state.choose(covered, push, now=10.55, **checks)
        self.assertEqual(chosen.move, (415, 250))
        self.assertTrue(chosen.retreat)
        self.assertEqual(state.changes["burst_retreats"], 1)
        self.assertIs(state.choose(covered, push, now=10.9, **checks), push)

    def test_burst_recovery_preserves_defense_and_never_returns_through_hazards_or_walls(self):
        state = CombatAdaptation((BURST_FEATURE,))
        state.observe(self.view, 10., (0, 0), 32)
        hurt = replace(self.view, own=replace(self.view.own, position=(452, 250), fraction=.25), enemies=())
        state.observe(hurt, 10.4, (0, 0), 32)
        push = Decision("Avançando", (490, 250))
        checks = dict(mode=BALL, tile=32, clear=self.clear, now=10.4)
        self.assertIs(state.choose(hurt, push, walk=self.clear, protect=True, **checks), push)
        self.assertIs(state.choose(hurt, push, walk=lambda *_: False, **checks), push)
        self.assertIs(state.choose(hurt, push, walk=self.clear, hazards=(Area((425, 250), 7),), **checks), push)
        retreat = Decision("Recuando", (400, 250), retreat=True)
        self.assertIs(state.choose(hurt, retreat, walk=self.clear, **checks), retreat)

    def test_survival_keeps_the_goal_shot_and_a_safe_finishing_shot(self):
        state = CombatAdaptation((SURVIVAL_FEATURE,))
        kick = Decision("Chutando", move=(455, 250), action="kick", target=(520, 200))
        finish = replace(self.cast, move=(455, 250))
        danger = lambda point, *args, **kwargs: (4400 if point[0] > 432 else 200, False)
        with (patch("combat_survival._danger", side_effect=danger),
              patch("combat_survival.forecast", return_value=Shot(self.enemy.position, 3500, .24))):
            vital = state.choose(self.view, kick, mode=BALL, tile=32, clear=self.clear, walk=self.clear, now=10, protect=True)
            changed = state.choose(self.view, finish, mode=BALL, tile=32, clear=self.clear, walk=self.clear, now=10)
        self.assertIs(vital, kick)
        self.assertEqual(changed.action, "attack")
        self.assertEqual(changed.target, finish.target)


class SamsungStudyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "data" / "circuit"
        self.state.mkdir(parents=True)
        self.data = {"id": "test-study", "engine": "engine", "enabled": True, "policy": {"shared": {}},
                     "arena": {f"{BALL}/{name}": list(FEATURES) for name in EVENTS[BALL].brawlers}}
        save_json(self.state / STUDY, self.data)
        self.slot = MatchSlot("darryl", BALL)
        self.options = {"engine": "engine", "build": "test-build", "venue": "samsung-usb-matchmaking"}

    @staticmethod
    def row(name, group, index, *, map_id=18):
        reference = group == "reference"
        key = f"{BALL}/{name}"
        return {"trial": {"combat_study": "test-study", "group": group, "slot": key,
                          "features": [] if reference else list(FEATURES)},
                "confirmed": True, "started": True, "source": "device", "engine": "engine",
                "venue": "samsung-usb-matchmaking", "game_build": "test-build", "mode": BALL, "brawler": name,
                "map_id": map_id, "loadout": {"power": 9}, "started_trophies": 510, "result": "victory",
                "own_goals": 1, "statistics_confirmed": True, "statistics": {"deaths": 2 if reference else 1},
                "trophy_delta": 8, "trophies_observed": True, "gesture_ms": {"p95": 240, "samples": 10},
                "combat_movement": {"schema": 1, "command_ms": 20_000, "observed_ms": 25_000,
                                    "stalled_ms": 1500 if reference else 500, "reversals": 0},
                "combat_diagnostics": {"schema": 1, "shots": {"hit": 6 if reference else 8,
                                                              "miss": 2, "wall": 2 if reference else 0},
                                       "active_ms": 26000, "stalled_ms": 1500 if reference else 500,
                                       "opportunities": 12, "capture_fps": 57.},
                "attempt_id": f"{name}:{group}:{index}", "completed_at": time.time() + index}

    def test_pairing_preserves_the_map_and_uses_the_smaller_arm(self):
        rows = [self.row("darryl", "reference", 1), self.row("darryl", "candidate", 2, map_id=19),
                self.row("darryl", "reference", 3, map_id=None)]
        study = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(study.report()["covered"], 0)
        self.assertEqual(study.report()["confirmed_matches"], 2)
        self.assertEqual(study.assignment(self.slot, Event(BALL, "map", 18), 510, 9)["group"], "candidate")
        self.assertEqual(study.assignment(self.slot, Event(BALL, "map", 19), 510, 9)["group"], "reference")

    def test_control_requires_release_timing_then_schedules_verified_matches(self):
        key = f"{BALL}/darryl"
        enabled = [SHARED_GEOMETRY, RELEASE_AIM]
        self.data.update(focus="control", arena={key: enabled}, reference_features={key: []})
        save_json(self.state / STUDY, self.data)
        rows = []
        for index in range(4):
            for arm, flags in (("reference", []), ("candidate", enabled)):
                row = self.row("darryl", arm, index)
                row["trial"]["features"] = flags
                diagnostics = row["combat_diagnostics"]
                diagnostics["normal_shots"] = diagnostics["shots"]
                rows.append(row)
        study = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(study.report()["passed_slots"], [])
        self.assertFalse(study.report()["slots"][key]["gates"]["aim_latency"])
        for row in rows:
            ms = 225 if row["trial"]["group"] == "reference" else 165
            row["combat_timing"] = {"gestures": {"attack": {"ready_to_release_ms": {"samples": 12, "p95": ms}}}}
        study = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(study.report()["passed_slots"], [key])
        study.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), tuple(enabled))
        following = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(following.smoke_slot((self.slot,)), self.slot)

    def test_geometry_only_uses_wall_line_proof_without_converting_unknown_shots_to_hits(self):
        key = f"{BALL}/darryl"
        enabled = [SHARED_GEOMETRY]
        self.data.update(focus="control", arena={key: enabled}, reference_features={key: []})
        save_json(self.state / STUDY, self.data)
        rows = []
        for index in range(4):
            for arm, flags in (("reference", []), ("candidate", enabled)):
                row = self.row("darryl", arm, index)
                row["trial"]["features"] = flags
                row["combat_diagnostics"]["normal_shots"] = {"unknown": 10}
                stamps = list(range(100, 1100, 100))
                episode = {"metadata": {"attempt_id": row["attempt_id"], "engine": self.data["engine"]},
                           "infos": {"elapsed_ms": stamps, "executed": [KINDS["attack"]] * 10,
                                     "geometry_age_ms": [100] * 8 + ([550] if arm == "reference" else [100]) * 2,
                                     "latency_ms": [100] * 10, "target_track": [7] * 10},
                           "combat_trace": {"schema": 1, "shots": [
                               {"t_ms": stamp, "kind": "attack", "track": 7,
                                "possible_wall": arm == "reference" and stamp <= 300} for stamp in stamps]}}
                save_json(self.state / "episodes" / f"{row['attempt_id']}.json", episode)
                rows.append(row)
        result = CombatStudy.load(self.state, rows, **self.options).report()["slots"][key]
        self.assertEqual(result["baseline"]["wall_line_coverage"], .8)
        self.assertTrue(result["wall_line_sample"])
        self.assertTrue(result["gates"]["walls"])
        self.assertFalse(result["gates"]["aim"])
        self.assertTrue(result["passed"])
        (self.state / "episodes" / f"{rows[-1]['attempt_id']}.json").unlink()
        result = CombatStudy.load(self.state, rows, **self.options).report()["slots"][key]
        self.assertFalse(result["gates"]["walls"])
        self.assertFalse(result["passed"])

    def test_control_refuses_an_arena_profile_that_changed_the_reference(self):
        key = f"{BALL}/darryl"
        batches = [{"seeds": list(range(start, start + 64)), "passed": True} for start in (20, 90)]
        record = {"features": [SHARED_GEOMETRY, RELEASE_AIM], "reference_features": [], "passed": True, "batches": batches}
        arena = {"engine": "new-engine", "policy": revision({"schema": 1, "shared": {}, "modes": {}, "brawlers": {}}),
                 "samples_per_batch": 64, "focus": "control", "holdout": True, "pairs": {key: record}}
        with (patch("tools.circuit_device.engine_revision", return_value="new-engine"),
              patch("tools.circuit_device.active_policy", return_value=self.data["policy"])):
            arena["policy"] = revision(self.data["policy"])
            installed = _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)
            self.assertEqual(installed["arena"][key], record["features"])
            record["reference_features"] = ["aim"]
            with self.assertRaises(ValueError):
                _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)

    def test_assignment_uses_the_same_power_level(self):
        first = self.row("darryl", "reference", 1)
        second = dict(self.row("darryl", "candidate", 2), loadout={"power": 10})
        study = CombatStudy.load(self.state, [first, second], **self.options)
        event = Event(BALL, "map", 18)
        self.assertEqual(study.assignment(self.slot, event, 510, 9)["group"], "candidate")
        self.assertEqual(study.assignment(self.slot, event, 510, 10)["group"], "reference")

    def test_survival_study_compares_with_prior_profile_and_targets_only_admitted_slots(self):
        key = f"{BALL}/darryl"
        previous, candidate = [*FEATURES], ["aim", "walls", "movement", SURVIVAL_FEATURE]
        self.data.update(focus="survival", parent_study="earlier", arena={key: candidate}, reference_features={key: previous})
        save_json(self.state / STUDY, self.data)
        wrong = self.row("darryl", "reference", 9)
        rows = [wrong]
        for index in range(4):
            for group, features in (("reference", previous), ("candidate", candidate)):
                row = self.row("darryl", group, index)
                row["trial"]["features"] = features
                rows.append(row)
        untouched = CombatStudy.load(self.state, rows, **self.options).report()
        self.assertEqual(untouched["passed_slots"], [])
        self.assertEqual(untouched["slots"][key]["active_candidate_matches"], 0)
        rows[2]["combat_diagnostics"]["adaptations"] = {"survival_interventions": 1}
        study = CombatStudy.load(self.state, rows, **self.options)
        other = MatchSlot("edgar", BALL)
        self.assertIsNone(study.slot((other,)))
        assigned = study.assignment(self.slot, Event(BALL, "map", 18), 510, 9)
        self.assertEqual(assigned["features"], previous)
        report = study.save_report()
        self.assertEqual((report["covered"], report["total"], report["paired"]), (1, 1, 4))
        self.assertEqual(report["passed_slots"], [key])
        study.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), ())

    def test_survival_stops_a_profile_with_confirmed_mortality_and_win_regressions(self):
        key = f"{BALL}/darryl"
        previous, candidate = list(FEATURES), [*FEATURES, BURST_FEATURE]
        self.data.update(focus="survival", parent_study="earlier", arena={key: candidate},
                         reference_features={key: previous}, candidate_feature=BURST_FEATURE)
        save_json(self.state / STUDY, self.data)
        rows = []
        for index in range(4):
            reference = self.row("darryl", "reference", index)
            reference["trial"]["features"] = previous
            after = self.row("darryl", "candidate", index)
            after["trial"]["features"] = candidate
            after.update(statistics={"deaths": 3}, result="defeat", trophy_delta=-5)
            rows.extend((reference, after))
        study = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(study.report()["regressed_slots"], [key])
        self.assertIsNone(study.slot((self.slot,)))
        without_fourth_pair = CombatStudy.load(self.state, rows[:-2], **self.options)
        self.assertEqual(without_fourth_pair.slot((self.slot,)), self.slot)

    def test_survival_start_keeps_the_previous_policy_and_rejects_other_changes(self):
        key = f"{BALL}/darryl"
        batches = [{"seeds": list(range(start, start + 64)), "passed": True} for start in (111, 222)]
        record = {"features": ["aim", "walls", "movement", SURVIVAL_FEATURE], "reference_features": list(FEATURES),
                  "passed": True, "batches": batches}
        arena = {"engine": "new-engine", "policy": revision(self.data["policy"]), "samples_per_batch": 64,
                 "focus": "survival", "holdout": True, "parent_study": self.data["id"], "pairs": {key: record}}
        with patch("tools.circuit_device.engine_revision", return_value="new-engine"):
            updated = _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)
            self.assertEqual(updated["reference_features"][key], list(FEATURES))
            self.assertEqual(updated["policy"], self.data["policy"])
            record["features"].remove("walls")
            with self.assertRaises(ValueError):
                _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)

    def test_burst_trial_adds_only_the_new_retreat_to_the_field_reference(self):
        key = f"{BALL}/darryl"
        previous = list(FEATURES)
        self.data.update(focus="survival", reference_features={key: previous},
                         arena={key: ["aim", "walls", "movement", SURVIVAL_FEATURE]})
        batches = [{"seeds": list(range(start, start + 64)), "passed": True} for start in (111, 222)]
        record = {"features": [*previous, BURST_FEATURE], "reference_features": previous,
                  "passed": True, "batches": batches}
        arena = {"engine": "new-engine", "policy": revision(self.data["policy"]), "samples_per_batch": 64,
                 "focus": "survival", "holdout": True, "parent_study": self.data["id"],
                 "candidate_feature": BURST_FEATURE, "pairs": {key: record}}
        with patch("tools.circuit_device.engine_revision", return_value="new-engine"):
            updated = _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)
            self.assertEqual(updated["arena"][key], [*previous, BURST_FEATURE])
            self.assertEqual(updated["reference_features"][key], previous)
            self.assertEqual(updated["candidate_feature"], BURST_FEATURE)
            record["features"].remove("survival")
            with self.assertRaises(ValueError):
                _prepare_combat_study(self.data, self.state, arena, replace_profiles=False)

    def test_reading_the_saved_image_can_reject_a_false_leading_digit(self):
        first = dict(self.row("darryl", "reference", 1), started_trophies=128, trophies=136)
        second = dict(self.row("darryl", "candidate", 2), started_trophies=36, trophies=44)
        replay = self.root / "logs" / "gameplay_replays" / str(round(first["completed_at"] * 1000)) / "match.json"
        replay.parent.mkdir(parents=True)
        save_json(replay, {"match": {"attempt_id": first["attempt_id"]},
                           "scenes": {"trophy-receipt": {"total_read": 136, "delta_read": 8}}})
        (replay.parent / "trophy-receipt.jpg").touch()
        with patch("phone_trophies.receipt_trophy_reading", return_value=TrophyReading(36, 8)):
            study = CombatStudy.load(self.state, [first, second], **self.options)
        self.assertEqual(study.report()["paired"], 1)
        self.assertEqual(first["started_trophies"], 128)
        self.assertEqual(study.report()["trophy_evidence"][first["attempt_id"]]["band"], 0)
        with patch("phone_trophies.receipt_trophy_reading", return_value=TrophyReading(104, 8)):
            study = CombatStudy.load(self.state, [first, second], **self.options)
        self.assertEqual(study.report()["paired"], 0)

    def test_result_still_counts_when_trophy_loss_is_only_readable_in_its_receipt(self):
        first = dict(self.row("darryl", "reference", 1), started_trophies=None, trophies_observed=False,
                     trophy_delta=0, result="defeat")
        second = dict(self.row("darryl", "candidate", 2), started_trophies=5, trophies=13)
        replay = self.root / "logs" / "gameplay_replays" / str(round(first["completed_at"] * 1000)) / "match.json"
        replay.parent.mkdir(parents=True)
        save_json(replay, {"match": {"attempt_id": first["attempt_id"]}})
        (replay.parent / "trophy-receipt.jpg").touch()
        with patch("phone_trophies.receipt_trophy_reading", return_value=TrophyReading(10, -5)):
            report = CombatStudy.load(self.state, [first, second], **self.options).report()
        self.assertEqual(report["paired"], 1)
        self.assertEqual(report["slots"][f"{BALL}/darryl"]["baseline"]["trophy_delta"], -5)
        self.assertFalse(first["trophies_observed"])

    def test_visible_minus_recovers_the_loss_amount_when_ocr_reads_just_the_digit(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        frame[88:90, 104:114] = 255
        frame[80:96, 116:125] = 255
        with (patch("phone_trophies._read_number", return_value="5"),
              patch("phone_trophies._read_dark_digits", return_value=""),
              patch("phone_trophies._recognize_mask", return_value="5")):
            self.assertEqual(_read_loss_delta(frame, None), -5)
            frame[88:90, 104:114] = 0
            self.assertIsNone(_read_loss_delta(frame, None))

    def test_ocr_map_accepts_small_known_confusions_and_keeps_ambiguity(self):
        cache = SkinCache(self.state / "maps.json")
        cache.maps = {"heist": {"bomjogo20": [15000900]}}
        self.assertEqual(cache.map_id("heist", "BOM Joco2o"), 15000900)
        self.assertEqual(cache.map_id("heist", "DOM Joco2o"), 15000900)
        self.assertIsNone(cache.map_id("heist", ""))
        cache.maps["heist"]["bomjogo2o"] = [15000901]
        self.assertIsNone(cache.map_id("heist", "BomJoco20"))
        cache.maps["hot-zone"] = {"noliminar": [15001023]}
        self.assertEqual(cache.map_id("hot-zone", "Nojliminar"), 15001023)

    def test_trio_submenu_has_priority_over_visible_fallback(self):
        preferred = {"text": "COMBATE", "confidence": .82}
        fallback = {"text": "FUTE-BRAWL", "confidence": .91}
        trio = {"text": "TRIPLO", "confidence": .81}
        self.assertEqual(_event_card([fallback, preferred], (TRIO, BALL), compact=True, grouped=False),
                         (preferred, True))
        self.assertEqual(_event_card([fallback, trio], (TRIO, BALL), compact=True, grouped=True), (trio, True))
        self.assertEqual(_event_card([fallback, preferred], (BALL, TRIO), compact=True, grouped=False),
                         (fallback, False))

    def test_map_title_needs_visual_verification_to_replace_a_catalog_id(self):
        first = self.row("darryl", "reference", 1, map_id=None)
        second = self.row("darryl", "candidate", 2, map_id=None)
        first.update(map="Linha súbita", map_verified=True)
        second.update(map="Linha subita", map_verified=False)
        study = CombatStudy.load(self.state, [first, second], **self.options)
        self.assertEqual(study.report()["paired"], 0)
        second["map_verified"] = True
        study = CombatStudy.load(self.state, [first, second], **self.options)
        self.assertEqual(study.report()["paired"], 1)

    def test_loss_without_statistics_still_counts_for_the_result_comparison(self):
        before = self.row("darryl", "reference", 1)
        after = self.row("darryl", "candidate", 2)
        after.update(result="defeat", statistics_confirmed=False, statistics={}, trophy_delta=-7)
        study = CombatStudy.load(self.state, [before, after], **self.options)
        pair = study.report()["slots"][f"{BALL}/darryl"]
        self.assertEqual(pair["paired"], 1)
        self.assertEqual(pair["paired_deaths"], 0)
        self.assertEqual(pair["candidate"]["wins"], 0)
        self.assertFalse(pair["gates"]["survival"])

    def test_comparison_uses_independent_motion_instead_of_the_bot_stall_counter(self):
        before = self.row("darryl", "reference", 1)
        after = self.row("darryl", "candidate", 2)
        after["combat_diagnostics"]["stalled_ms"] = 0
        after["combat_movement"]["stalled_ms"] = 1500
        study = CombatStudy.load(self.state, [before, after], **self.options)
        slot = study.report()["slots"][f"{BALL}/darryl"]
        self.assertEqual(slot["paired_movement"], 1)
        self.assertEqual(slot["baseline"]["stalled_share"], slot["candidate"]["stalled_share"])
        self.assertFalse(slot["gates"]["movement"])

    def test_match_without_a_shot_counts_without_supplying_latency_evidence(self):
        before = self.row("darryl", "reference", 1)
        after = dict(self.row("darryl", "candidate", 2), result="defeat", own_goals=0, gesture_ms=None)
        after["combat_diagnostics"].update(shots={}, opportunities=0)
        study = CombatStudy.load(self.state, [before, after], **self.options)
        pair = study.report()["slots"][f"{BALL}/darryl"]
        self.assertEqual(pair["paired"], 1)
        self.assertEqual(pair["candidate"]["matches_without_offensive_shots"], 1)
        self.assertFalse(pair["gates"]["usb"])
        self.assertFalse(pair["gates"]["actions"])

    def test_new_candidate_reuses_matching_reference_but_keeps_old_results_separate(self):
        before = self.row("darryl", "reference", 1)
        rejected = self.row("darryl", "candidate", 2)
        target = f"{BALL}/darryl"
        self.data["arena"][target] = ["aim", "walls"]
        save_json(self.state / STUDY, self.data)
        review = CombatStudy.load(self.state, [before, rejected], **self.options)
        self.assertEqual(review.report()["slots"][target]["valid"], {"reference": 1})
        self.assertEqual(review.report()["slots"][target]["previous_variants"][0]["attempt"], rejected["attempt_id"])

    def test_replacing_a_profile_uses_the_frozen_policy(self):
        key = f"{BALL}/darryl"
        batches = [{"seeds": list(range(start, start + 64)), "passed": True} for start in (300, 800)]
        arena = {"engine": "engine", "policy": revision(self.data["policy"]), "samples_per_batch": 64,
                 "pairs": {key: {"passed": True, "batches": batches, "features": ["walls", "aim"]}}}
        with patch("tools.circuit_device.engine_revision", return_value="engine"), patch(
                "tools.circuit_device.active_policy", return_value={"shared": {"changed": True}}) as live:
            updated = _prepare_combat_study(self.data, self.state, arena, replace_profiles=True)
            live.assert_not_called()
        self.assertEqual(updated["id"], self.data["id"])
        self.assertEqual(updated["arena"][key], ["aim", "walls"])
        self.assertEqual(self.data["arena"][key], list(FEATURES))

    def test_stale_assessment_cannot_activate_a_replaced_profile(self):
        rows = [self.row(name, group, i) for name in EVENTS[BALL].brawlers
                for group in ("reference", "candidate") for i in range(2)]
        old = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(old.report()["passed_events"], [BALL])
        self.data["arena"][f"{BALL}/darryl"] = ["aim"]
        save_json(self.state / STUDY, self.data)
        old.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), ())

    def test_rotation_countdown_uses_only_the_verified_minutes(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        with patch("usb_events.extract_all_text_boxes", return_value=[
            {"text": "Novo mapaem: a2m O5", "confidence": .30}
        ]):
            self.assertEqual(lobby_rotation_seconds(frame), 42 * 60)
        with patch("usb_events.extract_all_text_boxes", return_value=[
            {"text": "Novo mapa em: 5s", "confidence": .90}
        ]):
            self.assertEqual(lobby_rotation_seconds(frame), 0)

    def test_activation_requires_all_three_brawlers_and_rollback_survives_refresh(self):
        rows = [self.row(name, group, i) for name in EVENTS[BALL].brawlers
                for group in ("candidate", "reference") for i in range(2)]
        initial = CombatStudy.load(self.state, rows[:-4], **self.options)
        initial.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), ())
        study = CombatStudy.load(self.state, rows, **self.options)
        self.assertEqual(study.save_report()["passed_events"], [BALL])
        study.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), FEATURES)
        rollback_slot(self.state, f"{BALL}/darryl")
        study.activate_passed()
        self.assertEqual(enabled_features(self.state, self.slot), ())


if __name__ == "__main__":
    unittest.main()
