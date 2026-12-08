from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from brawl_ball import BallPlan
from brawl_ball_combat import Decision
from brawl_ball_control import BallControl
from circuit_arena import Arena, TILE
from circuit_objectives import Objective, team_decision
from circuit_policy import DEFAULT, SEED_POLICY, effective, load_policy, save_json
from circuit_rules import BALL, BOUNTY, EVENTS, HEIST, TRIO, ZONE
from circuit_scenarios import role_opening
from circuit_tactics import specialize
from circuit_vision import CircuitVision, _read_bounty_hud, _visible_heist_hud, has_bounty_hud
from tools.train_circuit import TRAINING_ORDER, _verified_scopes


class CircuitRolesTests(unittest.TestCase):
    def test_team_modes_wait_for_the_live_controls_after_fusion_countdown(self):
        screen = np.zeros((540, 960, 3), dtype=np.uint8)
        for mode, brawler, hud_detector in (
            (HEIST, "jessie", "_visible_heist_hud"), (BOUNTY, "najia", "has_bounty_hud"),
        ):
            with (self.subTest(mode=mode),
                  patch("brawl_ball_control.read_super_button", side_effect=("unknown", "charging", "charging")),
                  patch(f"circuit_vision.{hud_detector}", side_effect=(False, True))):
                control, play = BallControl(), Mock()
                control.configure_match(mode, "candidate", brawler, tuning=DEFAULT)
                for number in (1, 2, 3, 4):
                    frame = SimpleNamespace(raw=screen, geometry=0, number=number, timestamp=float(number))
                    self.assertEqual(control.update_state(play, frame, "match", brawler, dict), number >= 3)
                    self.assertEqual(control.in_match, number >= 3)
                self.assertEqual(control.started, 3.0)

    def test_bounty_reads_the_side_badges_only_when_both_are_visible(self):
        hsv = np.zeros((456, 960, 3), dtype=np.uint8)
        hsv[3:39, 8:52] = hsv[3:39, 908:950] = (27, 155, 210)
        hsv[9:41, 52:121] = (105, 140, 98)
        hsv[7:37, 838:908] = (172, 160, 87)
        hsv[18:24, 490:516] = (0, 0, 230)
        with patch("circuit_vision._bounty_value", side_effect=(10, 4, 89)) as number:
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            self.assertTrue(has_bounty_hud(frame))
            self.assertEqual(_read_bounty_hud(frame), ((10, 4), 89, None))
            hsv[3:39, 911:950] = 0
            self.assertEqual(_read_bounty_hud(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)), (None, None, None))
            self.assertEqual(number.call_count, 3)

    def test_bounty_rejects_an_unconfirmed_score_or_an_impossible_clock_jump(self):
        vision = CircuitVision()
        self.assertEqual(vision._confirm_bounty_numbers((0, 0), 114, 1), (None, None))
        self.assertEqual(vision._confirm_bounty_numbers((0, 0), 113, 2), ((0, 0), 113))
        vision.last_score = (3, 0)
        self.assertEqual(vision._confirm_bounty_numbers((0, 0), 17, 3), (None, None))
        self.assertEqual(vision._confirm_bounty_numbers((0, 0), 112, 4), (None, None))
        self.assertEqual(vision._confirm_bounty_numbers((3, 2), 111, 5), (None, 111))
        self.assertEqual(vision._confirm_bounty_numbers((3, 2), 110, 6), ((3, 2), 110))

    def test_heist_spawn_has_a_safe_route_with_visible_hud_only(self):
        arena = Arena(HEIST, "jessie", DEFAULT, 0)
        view = replace(arena.view(), enemies=(), allies=())
        origin = view.own.position
        clear = lambda *_: True
        left_exit = lambda start, end: end[0] < start[0]
        moving = team_decision(HEIST, view, Objective(score=(100, 100)), TILE, clear, left_exit, tuning=DEFAULT)
        self.assertLess(moving.move[0], origin[0])
        self.assertLess(moving.move[1], origin[1])
        uncertain = team_decision(HEIST, view, Objective(), TILE, clear, left_exit, tuning=DEFAULT)
        self.assertIsNone(uncertain.move)
        before_ocr = replace(view, own=replace(view.own, fraction=None, ammo=None))
        self.assertIsNotNone(team_decision(HEIST, before_ocr, Objective(hud_visible=True), TILE, clear, left_exit,
                                           tuning=DEFAULT).move)
        under_fire = replace(view, own=replace(view.own, taking_damage=True))
        safe = team_decision(HEIST, under_fire, Objective(score=(100, 100)), TILE, clear, left_exit, tuning=DEFAULT)
        self.assertIsNone(safe.move)

    def test_safe_bars_and_clock_allow_heist_exit_without_ocr(self):
        hsv = np.zeros((540, 960, 3), dtype=np.uint8)
        hsv[24:39, 19:120] = (110, 160, 225)
        hsv[24:39, 835:925] = (167, 160, 225)
        self.assertFalse(_visible_heist_hud(hsv))
        hsv[16:25, 469:486] = (0, 0, 225)
        self.assertTrue(_visible_heist_hud(hsv))
        hsv[24:39, 835:925] = (110, 160, 225)
        self.assertFalse(_visible_heist_hud(hsv))

    def test_all_eligible_pairs_have_a_reproducible_video_scenario(self):
        self.assertEqual(len(TRAINING_ORDER), 21)
        for mode, spec in EVENTS.items():
            for name in spec.brawlers:
                with self.subTest(mode=mode, brawler=name):
                    opening = role_opening(mode, name)
                    self.assertEqual(opening["scenario"], f"{mode}/{name}")
                    self.assertTrue(opening["clip"].startswith("https://www.youtube.com/watch?v="))
                    base = Arena(mode, name, DEFAULT, 2, case=opening)
                    candidate = Arena(mode, name, replace(DEFAULT, role_play=1), 2, case=opening)
                    self.assertEqual(base.view(), candidate.view())
                    self.assertEqual(base.hero.position, opening["own"][0][0])
                    self.assertIsInstance(candidate.decision(), Decision)
                    reserved = Arena(mode, name, DEFAULT, 2, heldout=True, case=opening)
                    self.assertNotEqual(reserved.walls, base.walls)

    def test_darryl_rolls_toward_the_loose_ball_and_keeps_a_verified_kick(self):
        arena = Arena(BALL, "darryl", DEFAULT, 1, case=role_opening(BALL, "darryl"))
        hold = Decision("Guardando munição")
        ball = BallPlan("Bola livre", arena.ball, objective="collect")
        args = (BALL, "darryl", arena.view(), hold, TILE, arena.projectile, arena.passable)
        self.assertEqual(specialize(*args, ball=ball).action, "super")
        self.assertIs(specialize(*args, ball=replace(ball, holding=True)), hold)

    def test_trio_releases_role_decision_when_gas_or_retreat_is_active(self):
        arena = Arena(TRIO, "edgar", DEFAULT, 2, case=role_opening(TRIO, "edgar"))
        retreat = Decision("Saindo do gás", (480, 230), retreat=True)
        self.assertIs(specialize(TRIO, "edgar", arena.view(), retreat, TILE, arena.projectile, arena.passable,
                                 escape=(480, 230)), retreat)

    def test_role_play_is_scoped_to_one_pair_for_training_and_policy_loading(self):
        policy = load_policy(SEED_POLICY)
        slot = TRAINING_ORDER[0]
        self.assertEqual(_verified_scopes(policy, slot, {"role_play": 1}), ("pair",))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            invalid = {**policy, "modes": {ZONE: {"role_play": 1}}}
            save_json(path, invalid)
            self.assertRaises(ValueError, load_policy, path)
            save_json(path, {**policy, "pairs": {f"{slot.mode}/{slot.brawler}": {"role_play": 1}}})
            self.assertEqual(effective(load_policy(path), slot.mode, slot.brawler).role_play, 1)
            self.assertEqual(effective(load_policy(path), BALL, "edgar").role_play, 0)
