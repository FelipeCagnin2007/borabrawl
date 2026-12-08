from concurrent.futures import Future
from dataclasses import replace
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from brawl_ball import BallPlan, BrawlBallStrategy, locate_ball
from brawl_ball_catalog import at_power, load_catalog
from brawl_ball_combat import Decision, _danger, _protected_position, decide, forecast
from brawl_ball_control import BallControl
from brawl_ball_vision import CombatFrame, CombatVision, Fighter, Track, _camera_translation, _identities, has_respawn_countdown, read_enemy_super, read_fighter_hud
from play import Play
from phone_powers import gadget_use
from phone_super import READY
from showdown_trio import decide_trio


def clear(*_):
    return True


def blocked(*_):
    return False


class BallVisionTests(unittest.TestCase):
    def test_colored_ball_with_one_visible_arc(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        center = (477, 96)
        cv2.circle(frame, center, 17, (54, 22, 58), -1)
        cv2.circle(frame, center, 15, (188, 77, 159), -1)
        cv2.ellipse(frame, center, (25, 23), 0, 190, 280, (250, 250, 250), 4)
        self.assertLessEqual(math.dist(locate_ball(frame), center), 5)

    def test_colored_kickoff_ball_is_detected_just_under_the_clock(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        center = (480, 43)
        cv2.circle(frame, center, 17, (54, 22, 58), -1)
        cv2.circle(frame, center, 15, (188, 77, 159), -1)
        cv2.ellipse(frame, center, (25, 23), 0, 20, 145, (250, 250, 250), 4)
        cv2.rectangle(frame, (477, 12), (526, 30), (21, 17, 34), -1)
        cv2.putText(frame, "2:30", (484, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        self.assertEqual(locate_ball(frame), center)

    def test_colored_ball_is_found_when_carrier_glow_lights_its_dark_rim(self):
        frame = np.full((456, 960, 3), (84, 70, 136), dtype=np.uint8)
        center = (684, 240)
        cv2.circle(frame, center, 17, (48, 35, 68), -1)
        cv2.circle(frame, center, 15, (182, 79, 152), -1)
        cv2.ellipse(frame, center, (24, 23), 0, -40, 110, (250, 250, 250), 4)
        self.assertEqual(locate_ball(frame), center)

    def test_colored_effect_and_health_bar_do_not_imply_a_ball(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        cv2.circle(frame, (477, 96), 16, (188, 77, 159), -1)
        cv2.rectangle(frame, (452, 71), (502, 74), (250, 250, 250), -1)
        self.assertIsNone(locate_ball(frame))

    def test_ash_rage_does_not_count_as_ammo(self):
        from brawl_ball_vision import _ammo_under_bar

        view = np.full((90, 140, 3), (30, 28, 45), np.uint8)
        view[29:33, 22:35] = (245, 133, 42)
        view[35:39, 22:65] = (242, 218, 75)
        ammo = _ammo_under_bar(view, 22, 25, 45, 3, False, rage_meter=True)
        self.assertEqual(ammo, (1, 1))

    def test_single_ammo_slot_is_read_at_the_center_of_the_health_bar(self):
        from brawl_ball_vision import _ammo_under_bar

        view = np.full((90, 140, 3), (33, 31, 62), np.uint8)
        view[28:33, 20:65] = (71, 226, 50)
        view[33:39, 34:51] = (21, 18, 25)
        view[34:38, 35:50] = (241, 128, 54)
        self.assertEqual(_ammo_under_bar(view, 20, 30, 45, 1, False), (1, 1))
        view[34:38, 35:50] = (21, 18, 25)
        view[39:43, 34:51] = (59, 48, 112)
        self.assertEqual(_ammo_under_bar(view, 20, 30, 45, 1, False), (0, 0))

    def test_receiving_lane_can_use_a_detour_around_a_wall(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ally = (550, 282), (488, 149)
        ball = (465, 116)

        def wall_between_player_and_lane(start, end):
            return start != player or end[1] >= 130

        with patch("brawl_ball.locate_ball", return_value=ball):
            plan = BrawlBallStrategy().decide(frame, player, [ally], [], wall_between_player_and_lane, 9)
        self.assertEqual(plan.label, "Abrindo linha de passe")
        self.assertLess(plan.target[1], ball[1])
        self.assertFalse(wall_between_player_and_lane(player, plan.target))

    def test_receiver_opens_at_the_opposite_post_when_a_teammate_has_the_ball(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ball, ally, rival = (535, 230), (405, 172), (403, 185), (448, 116)
        with (patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.locate_away_goal", return_value=(480, 85, 212))):
            plan = BrawlBallStrategy().decide(frame, player, [ally], [rival], clear, 9)
            blocked_lane = BrawlBallStrategy().decide(
                frame, player, [ally], [rival], lambda origin, target: origin != ball or target[0] < 540, 9
            )
        self.assertEqual(plan.label, "Abrindo no segundo poste para receber")
        self.assertEqual(plan.target, (568, 160))
        self.assertTrue(blocked_lane is None or blocked_lane.label != plan.label)

    def test_carrier_switches_play_if_the_receiver_has_an_open_shot(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ball, teammate, rival = (388, 220), (406, 232), (548, 212), (447, 130)

        def wall_in_front_of_carrier(start, target):
            return start[0] >= 450 or target[1] > 100

        with (patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(480, 85, 212))):
            plan = BrawlBallStrategy().decide(frame, player, [teammate], [rival], wall_in_front_of_carrier, 9,
                                            movement_clear=blocked)
            no_opening = BrawlBallStrategy().decide(frame, player, [teammate], [rival],
                                                  lambda start, target: target[1] > 100, 9, movement_clear=blocked)
            intercepted = BrawlBallStrategy().decide(frame, player, [teammate], [(430, 248)], wall_in_front_of_carrier,
                                                    9, movement_clear=blocked)
        self.assertEqual((plan.label, plan.target, plan.objective), ("Passe para o segundo poste", teammate, "pass"))
        self.assertEqual(plan.aim_origin, ball)
        self.assertFalse(no_opening.kick)
        self.assertTrue(intercepted.holding)
        self.assertFalse(intercepted.kick)

    def test_offset_ball_in_possession_triggers_goal_cover(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        rival = (488, 311)
        with patch("brawl_ball.locate_ball", return_value=(465, 278)):
            plan = BrawlBallStrategy().decide(frame, (475, 340), [], [rival], clear, 9)
        self.assertTrue(plan.defensive)
        self.assertEqual(plan.carrier, rival)

    def test_defender_covers_the_goal_before_a_rival_reaches_a_loose_ball(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ball, rival = (470, 280), (622, 328), (616, 264)
        with patch("brawl_ball.locate_ball", return_value=ball):
            approaching = BrawlBallStrategy().decide(
                frame, player, [], [rival], clear, 9, enemy_motion=((rival, (0, 85)),)
            )
            leaving = BrawlBallStrategy().decide(
                frame, player, [], [rival], clear, 9, enemy_motion=((rival, (0, -85)),)
            )
            behind_wall = BrawlBallStrategy().decide(
                frame, player, [], [rival], clear, 9, movement_clear=lambda start, end: start != rival
            )

        self.assertEqual((approaching.objective, approaching.carrier), ("defend", rival))
        self.assertTrue(approaching.defensive)
        self.assertGreater(approaching.target[1], ball[1])
        self.assertIsNone(leaving)
        self.assertIsNone(behind_wall)

    def test_healthy_brawler_pursues_a_distant_loose_ball_down_a_clear_lane(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ball = (482, 234), (706, 284)
        allies = [(751, 105), (588, 108)]
        with (patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            plan = BrawlBallStrategy().decide(frame, player, allies, [(750, 59)], clear, 9)
            self.assertEqual(plan.objective, "collect")
            self.assertEqual(plan.target, ball)
            self.assertIsNone(BrawlBallStrategy().decide(frame, player, allies, [(720, 145)], clear, 9))
            self.assertIsNone(BrawlBallStrategy().decide(frame, player, allies, [], clear, 9))
            self.assertIsNone(BrawlBallStrategy().decide(frame, player, allies, [], blocked, 9))

    def test_safe_carrier_can_move_sideways_to_leave_a_blocked_lane(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player = (480, 310)
        solid = [(380, 240, 580, 277)]

        def path(start, target):
            return not Play.walls_block_swept_circle(start, target, 12, solid)

        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(480, 100)),
              patch("brawl_ball.read_own_health", return_value=0.9)):
            plan = BrawlBallStrategy().decide(frame, player, [], [], path, 9)

        self.assertTrue(plan.holding)
        self.assertFalse(plan.kick)
        self.assertTrue(path(player, plan.target))
        self.assertGreater(abs(plan.target[0] - player[0]), 120)

    def test_carrier_steps_parallel_to_the_wall_and_keeps_the_safe_detour(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player = (489, 234)
        wall = [(426, 193, 529, 225)]
        strategy = BrawlBallStrategy()

        def path(start, target):
            return not Play.walls_block_swept_circle(start, target, 12, wall)

        with (patch("brawl_ball.locate_ball", return_value=player) as ball,
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            step = strategy.decide(frame, player, [], [], path, 9)
            moved = (player[0] + math.copysign(28, step.target[0] - player[0]), player[1])
            ball.return_value = moved
            continued = strategy.decide(frame, moved, [], [], clear, 9.3)
            resumed = strategy.decide(frame, moved, [], [], clear, 10.5)

        self.assertEqual(step.label, "Contornando a parede com a bola")
        self.assertGreaterEqual(step.target[1], player[1])
        self.assertTrue(path(player, step.target))
        self.assertEqual(continued.target, step.target)
        self.assertEqual(resumed.label, "Conduzindo por uma faixa aberta")

    def test_carrier_takes_the_short_side_route_when_it_opens_a_clear_advance(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (702, 240)

        def path(start, target):
            # The wall blocks diagonal advances from here. The outer lane is accessible in two steps.
            return target[1] >= 230 or start[0] >= 744

        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=None),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            plan = BrawlBallStrategy().decide(frame, player, [], [], path, 9)

        self.assertEqual(plan.label, "Contornando a parede com a bola")
        self.assertEqual(plan.target, (747, 240))
        self.assertTrue(path(plan.target, (747, 175)))

    def test_carrier_can_advance_away_from_two_rivals_on_the_same_side(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player = (533, 218)
        opponents = [(340, 182), (354, 247)]
        walls = [(431, 112, 525, 184)]
        path = lambda start, target: not Play.walls_block_swept_circle(start, target, 12, walls)
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.read_own_health", return_value=0.47)):
            plan = BrawlBallStrategy().decide(frame, player, [(389, 308)], opponents, path, 9)
        self.assertEqual(plan.objective, "advance")
        self.assertLess(plan.target[1], player[1] - 80)
        self.assertTrue(path(player, plan.target))

    def test_carrier_uses_a_wider_safe_lane_before_clearing_the_ball(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player = (504, 234)
        opponents = [(442.5, 98), (494, 40), (584, 60)]
        teammates = [(467, 242), (659.5, 49)]
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            plan = BrawlBallStrategy().decide(frame, player, teammates, opponents, clear, 9)

        self.assertEqual(plan.objective, "advance")
        self.assertEqual(plan.target, (648, 196))
        self.assertFalse(plan.kick)

    def test_open_dribble_lane_is_sent_for_combat_risk_evaluation(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player = (528, 246)
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            plan = BrawlBallStrategy().decide(frame, player, [], [], clear, 9)
        self.assertTrue(plan.holding)
        self.assertEqual(plan.objective, "advance")
        self.assertLess(plan.target[1], player[1] - 80)

    def test_carrier_walks_over_the_goal_line_if_the_last_step_is_clear(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        player, goal = (465, 132), (480, 85, 212)
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=goal),
              patch("brawl_ball.read_own_health", return_value=0.9)):
            run_in = BrawlBallStrategy().decide(frame, player, [], [], clear, 9)
            blocked_step = BrawlBallStrategy().decide(frame, player, [], [], clear, 9, movement_clear=blocked)
        self.assertEqual((run_in.target, run_in.objective, run_in.kick), ((465, 70), "advance", False))
        self.assertTrue(blocked_step.kick)

    def test_screen_relative_target_does_not_create_timed_detours(self):
        position = (450, 270)
        action = Decision("Voltando à jogada", (480, 55))
        for relative in (False, True):
            with self.subTest(relative=relative):
                control = BallControl()
                control._check_progress(action, position, 1, 32, clear, relative_move=relative)
                updated = control._check_progress(action, position, 2.6, 32, clear, relative_move=relative)
                self.assertEqual(updated == action, relative)
                self.assertEqual(control.counts["route_changes"], 0 if relative else 1)


class CombatTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()
        self.own = self.fighter("Shelly", (470, 260), health=(4600, 4700), fraction=1, ammo=(3, 3))
        self.rival = self.fighter("Piper", (470, 200), health=(1700, 1750), fraction=.5, ammo=(0, 1))

    def fighter(self, name, position, **kwargs):
        return Fighter(position, (self.catalog.get(name),), (3,), **kwargs)

    def view(self, own=None, enemies=None, allies=()):
        return CombatFrame(own or self.own, (self.rival,) if enemies is None else enemies, allies, (0, 0), 60)

    def test_cover_scores_each_position_once_and_still_breaks_contact_under_fire(self):
        def pressure(point, *_args):
            return (0 if point == self.own.position else 350), False

        with patch("brawl_ball_combat._danger", side_effect=pressure) as danger:
            self.assertIsNone(_protected_position(self.view(), 32, clear, clear, None))
            self.assertEqual(danger.call_count, 25)
            danger.reset_mock()
            self.assertIsNotNone(_protected_position(self.view(), 32, clear, clear, None, under_fire=True))
            self.assertEqual(danger.call_count, 25)

    def test_trio_cover_follows_the_moving_teammate_without_a_timed_detour(self):
        own = self.fighter("El Primo", (481.5, 273.5), fraction=1.0, ammo=(3, 3))
        allies = (Fighter((438.5, 168.5), fraction=1.0), Fighter((453.5, 175.5), fraction=1.0))
        action = decide_trio(self.view(own, enemies=(), allies=allies), 32, clear, clear)
        self.assertEqual(action.reason, "Dando cobertura à equipe")
        self.assertTrue(action.relative_move)
        control = BallControl()
        control._check_progress(action, own.position, 7.0, 32, clear, relative_move=action.relative_move)
        self.assertEqual(
            control._check_progress(action, own.position, 8.7, 32, clear, relative_move=action.relative_move), action
        )
        self.assertEqual(control.counts["route_changes"], 0)

    def test_route_detour_stops_when_the_decision_or_direction_changes(self):
        from circuit_policy import DEFAULT

        origin = (480, 260)
        holding = Decision("Controlando espaço com a equipe", (480, 370))
        revised = (Decision("Avançando para o alcance do ataque", (505, 370)),
                   replace(holding, move=(480, 150)))
        for action in revised:
            with self.subTest(action=action):
                control = BallControl()
                control.circuit_tuning = DEFAULT
                control._check_progress(holding, origin, 1.0, 32, clear)
                self.assertNotEqual(control._check_progress(holding, origin, 2.6, 32, clear), holding)
                self.assertEqual(control.counts["route_changes"], 1)
                self.assertEqual(control._check_progress(action, origin, 2.7, 32, clear), action)
                self.assertIsNone(control.route)

    def test_trio_collects_a_reachable_cube_beside_a_healthy_teammate(self):
        own = self.fighter("El Primo", (350.5, 279.5), fraction=1.0, ammo=(3, 3))
        allies = (Fighter((554.5, 298.5), fraction=0.73),)
        cube = (516.5, 259.3)
        view = self.view(own, enemies=(), allies=allies)
        action = decide_trio(view, 32, clear, clear, cubes=(cube,))
        self.assertEqual(action.reason, "Recolhendo cubo com segurança")
        self.assertEqual(action.move, cube)
        self.assertNotEqual(decide_trio(replace(view, allies=()), 32, clear, clear, cubes=(cube,)).move, cube)

    def test_camera_scroll_does_not_make_a_stationary_enemy_move(self):
        before = np.random.default_rng(21).integers(0, 255, (114, 240), dtype=np.uint8)
        after = cv2.warpAffine(before, np.float32([[1, 0, 2], [0, 1, -4]]), (240, 114))
        motion = _camera_translation(before, after)
        np.testing.assert_allclose(motion, (8, -16), atol=0.3)
        vision = CombatVision(self.catalog)
        old_track = vision._associate(((500, 160),), 1.0)[0]
        vision.field_offset = motion
        new_track = vision._associate(((508, 144),), 1.2)[0]
        self.assertEqual(new_track.id, old_track.id)
        np.testing.assert_allclose(new_track.velocity, (0, 0), atol=0.7)

    def test_recent_rival_uses_the_current_camera_offset_and_expires(self):
        vision = CombatVision(self.catalog)
        vision.tracks = {
            1: Track(1, (300, 140), 10, velocity=(60, -20), field_offset=(4, 8)),
            2: Track(2, (420, 200), 9.8),
        }
        vision.field_offset = (12, -2)

        self.assertEqual(vision.recent_enemy_motion(10.25), (((308, 130), (60, -20)),))
        self.assertEqual(vision.recent_enemy_motion(10.42), ())

    def test_enemy_prediction_turns_when_the_rival_reverses_direction(self):
        vision = CombatVision(self.catalog)
        tracked, = vision._associate(((510, 160),), 1.0)
        tracked.velocity = (90, 0)

        updated, = vision._associate(((494, 160),), 1.2)
        self.assertEqual(updated.id, tracked.id)
        self.assertLess(updated.velocity[0], 0)
        recovered, = vision._associate(((494, 160),), 1.66)
        self.assertEqual(recovered.velocity, (0, 0))

    def test_delayed_enemy_identification_accounts_for_camera_scroll(self):
        vision = CombatVision(self.catalog)
        tracked, = vision._associate(((300, 140),), 1.0)
        result = Future()
        result.set_result({"elprimo": [(285, 92, 315, 143)]})
        vision.pending = (vision.generation, "identity", 1.0, ((tracked.id, tracked.position, (0, 0)),), result)
        vision.field_offset = (110, 0)
        updated, = vision._associate(((410, 140),), 1.2)

        vision.collect(1.3)
        self.assertEqual(updated.id, tracked.id)
        self.assertEqual(updated.profile.name, "El Primo")

    def test_enemy_detector_accepts_catalog_aliases_for_raw_model_labels(self):
        image = np.zeros((456, 960, 3), dtype=np.uint8)
        primo_box, cordelius_box = (285, 92, 315, 143), (440, 103, 468, 141)
        model = Mock()
        model.detect_objects.return_value = {
            "primo": [primo_box], "cordelious": [cordelius_box], "ball": [(0, 0, 20, 20)],
        }
        with patch("brawl_ball_vision._auxiliary_detector", return_value=model):
            self.assertEqual(_identities(image, {"elprimo", "cordelius"}),
                             {"elprimo": [primo_box], "cordelius": [cordelius_box]})

    def test_carrier_avoids_advancing_into_a_rival_super(self):
        own = self.fighter("Darryl", (533, 258), health=(3000, 3100), fraction=0.47, ammo=(2, 3))
        rival = self.fighter("Colt", (413, 142), health=(4500, 5000), ammo=(3, 3), super=READY)
        plan = BallPlan("Conduzindo por uma faixa aberta", (589, 142), holding=True, objective="advance")
        guarded = decide(self.view(own, enemies=(rival,)), plan, 32, clear, clear)
        self.assertTrue(guarded.retreat)
        self.assertNotEqual(guarded.move, plan.target)
        safe = decide(self.view(own, enemies=()), plan, 32, clear, clear)
        self.assertEqual(safe.move, plan.target)

    def test_edgar_uses_shield_when_reloading_under_crossfire(self):
        own = self.fighter("Edgar", (298, 269), fraction=0.83, health=(5050, 6000), ammo=(0, 0))
        foes = (Fighter((439.5, 301.5)), Fighter((355.5, 312.5)))
        action = Decision("Mudando para uma faixa protegida", (220, 269), retreat=True)
        self.assertTrue(gadget_use("Hardcore", self.view(own, enemies=foes), action, 32, clear, clear))
        self.assertFalse(gadget_use("Hardcore", self.view(own, enemies=foes[1:]), action, 32, clear, clear))
        self.assertFalse(gadget_use("Hardcore", self.view(own, enemies=foes), action, 32, blocked, clear))

    def test_shotgun_can_approach_even_for_a_damage_dealer(self):
        rival = self.fighter("Ash", (470, 80), health=(7400, 7600), ammo=(0, 0), super="unready")
        action = decide(self.view(enemies=(rival,)), None, 32, clear, clear)
        self.assertEqual(action.action, "attack")
        self.assertEqual(action.reason, "Pressionando a curta distância")
        self.assertLess(action.move[1], self.own.position[1])
        guarded = decide(self.view(enemies=(replace(rival, super=READY),)), None, 32, clear, clear)
        self.assertNotEqual(guarded.reason, "Pressionando a curta distância")

    def test_catalog_covers_roster_and_special_weapons(self):
        self.assertGreaterEqual(len(self.catalog.variants), 111)
        piper = self.catalog.get("Piper").attack
        self.assertGreater(piper.per_hit(7, 9, 4000, 4000), piper.per_hit(7, 2, 4000, 4000))
        self.assertAlmostEqual(self.catalog.get("Shelly").attack.per_hit(11, 1, 1000, 3000), 680)
        self.assertGreater(self.catalog.get("Colt").attack.impacts, 1)
        self.assertEqual(self.catalog.get("Poco").attack.impacts, 1)
        self.assertGreater(self.catalog.get("Poco").super.heal, 0)
        self.assertGreater(self.catalog.get("Hank").attack.charge, 0)
        self.assertGreater(self.catalog.get("Angelo").attack.charge, 0)
        self.assertTrue(self.catalog.get("Amber").attack.stream)
        self.assertEqual(self.catalog.get("Bonnie").ammo, 1)
        self.assertGreater(len(self.catalog.forms(self.catalog.get("Meg"))), 1)
        self.assertTrue(self.catalog.get("Bull").super.variable_distance)
        self.assertEqual(self.catalog.get("El Primo").super.aim, "jump")
        self.assertEqual(self.catalog.get("Edgar").super.aim, "jump")
        self.assertIsNotNone(self.catalog.get("Rey"))
        self.assertIsNotNone(self.catalog.get("Ruby"))
        self.assertIsNotNone(self.catalog.get("Thunder Frogs"))

    def test_thrower_uses_wall_while_regular_shot_is_blocked(self):
        normal = self.catalog.get("Colt").attack
        lob = self.catalog.get("Barley").attack
        self.assertEqual(forecast(normal, self.own.position, self.rival, 3, 3, 32, blocked).damage, 0)
        self.assertGreater(forecast(lob, self.own.position, self.rival, 3, 3, 32, blocked).damage, 0)

    def test_distance_aim_leads_for_the_longer_usb_gesture(self):
        lob = self.catalog.get("Barley").attack
        rival = replace(self.rival, velocity=(60, 0))
        quick = forecast(replace(lob, aim="line"), self.own.position, rival, 7, 1, 32, clear)
        aimed = forecast(lob, self.own.position, rival, 7, 1, 32, clear)
        self.assertAlmostEqual(aimed.target[0] - quick.target[0], 4.5, places=2)

    def test_narrow_burst_leads_the_crossing_rival_without_aiming_through_a_wall(self):
        attack = self.catalog.get("Colt").attack
        rival = replace(self.rival, velocity=(60, 0))
        single = forecast(replace(attack, impacts=1), self.own.position, rival, 7, 1, 32, clear)
        burst = forecast(attack, self.own.position, rival, 7, 1, 32, clear)
        self.assertAlmostEqual(burst.target[0] - single.target[0], 14.4, places=2)
        self.assertEqual(burst.target[1], single.target[1])

        obstruction = (single.target[0] + burst.target[0]) / 2
        stop = forecast(attack, self.own.position, rival, 7, 1, 32, lambda start, target: target[0] < obstruction)
        self.assertEqual(stop.damage, 0)

    def test_stationary_supers_cover_a_teammate_from_a_reachable_position(self):
        ally = self.fighter("Poco", (480, 246), health=(4500, 4500), fraction=0.82, ammo=(2, 2))
        rival = self.fighter("Bull", (480, 130), health=(7500, 8000), fraction=1, ammo=(0, 0))
        for name in ("8-Bit", "Jessie"):
            with self.subTest(name=name):
                own = self.fighter(name, (475, 270), health=(4800, 5000), fraction=0.9, ammo=(1, 1), super=READY)
                view = self.view(own, (rival,), (ally,))
                action = decide(view, None, 32, clear, clear)
                self.assertEqual(action.action, "super")
                self.assertGreater(action.target[1], own.position[1])
                self.assertNotEqual(decide(view, None, 32, clear, blocked).action, "super")

    def test_jessie_can_target_a_clear_chain_between_rivals_in_both_events(self):
        own = self.fighter("Jessie", (480, 315), health=(5300, 5300), fraction=1, ammo=(1, 1), super="unready")
        first = Fighter((380, 155), health=(7000, 7000), super="unready")
        second = Fighter((210, 155), health=(7400, 7400), super="unready")
        isolated = Fighter((650, 295), health=(6300, 6300), super="unready")

        def through_wall_only(start, end):
            return {start, end} != {first.position, second.position}

        view = self.view(own, (first, second, isolated))
        for mode in ("brawl-ball", "showdown-trio"):
            with self.subTest(mode=mode):
                self.assertEqual(decide(view, None, 32, clear, clear, mode=mode).target, first.position)
                self.assertEqual(decide(view, None, 32, through_wall_only, clear, mode=mode).target, isolated.position)

    def test_poco_uses_spare_ammo_to_heal_only_on_an_open_safe_lane(self):
        own = self.fighter("Poco", (470, 270), fraction=0.95, ammo=(2, 2), super="unready")
        ally = Fighter((535, 175), fraction=0.42)
        view = self.view(own, (), (ally,))
        self.assertEqual(own.profiles[0].attack.heal, 300)
        for mode in ("brawl-ball", "showdown-trio"):
            with self.subTest(mode=mode):
                healing = decide(view, None, 32, clear, clear, mode=mode)
                self.assertEqual((healing.action, healing.target), ("attack", ally.position))
                self.assertNotEqual(decide(view, None, 32, blocked, clear, mode=mode).action, "attack")
                last_shot = replace(view, own=replace(own, ammo=(1, 1)))
                self.assertNotEqual(decide(last_shot, None, 32, clear, clear, mode=mode).action, "attack")
                distant = Fighter((760, 320), super="unready")
                self.assertEqual(decide(replace(view, enemies=(distant,)), None, 32, clear, clear, mode=mode).target,
                                 ally.position)
                close = replace(distant, position=(512, 232))
                self.assertEqual(decide(replace(view, enemies=(close,)), None, 32, clear, clear, mode=mode).target,
                                 close.position)

    def test_poco_shares_its_critical_self_heal_with_an_injured_ally(self):
        own = self.fighter("Poco", (419.5, 263.5), fraction=0.29, ammo=(1, 1), super="ready")
        ally = Fighter((500.0, 218.0), fraction=0.66)
        rival = Fighter((585.0, 194.0), super="unready")
        action = decide(self.view(own, (rival,), (ally,)), None, 32, blocked, clear)
        self.assertEqual((action.action, action.target), ("super", ally.position))

    def test_shots_depend_on_ammo_power_range_and_shield(self):
        attack = self.own.profiles[0].attack
        full = forecast(attack, self.own.position, self.rival, 3, 3, 32, clear)
        self.assertTrue(np.isfinite(full.kill_time))
        self.assertEqual(forecast(attack, self.own.position, self.rival, 3, 0, 32, clear).damage, 0)
        self.assertEqual(forecast(attack, self.own.position, replace(self.rival, shield=True), 11, 3, 32, clear).damage, 0)
        out = replace(self.rival, position=(470, 10))
        self.assertEqual(forecast(attack, self.own.position, out, 11, 3, 32, clear).damage, 0)
        self.assertGreater(forecast(attack, self.own.position, self.rival, 11, 1, 32, clear).damage,
                           forecast(attack, self.own.position, self.rival, 3, 1, 32, clear).damage)

    def test_percent_damage_tracks_remaining_health_shot_by_shot(self):
        attack = self.catalog.get("Colette").attack
        tank = self.fighter("Frank", (470, 180), health=(13000, 13000), fraction=1)
        one = forecast(attack, self.own.position, tank, 3, 1, 32, clear, optimistic=True)
        two = forecast(attack, self.own.position, tank, 3, 2, 32, clear, optimistic=True)
        self.assertGreater(two.damage, one.damage)
        self.assertLess(two.damage, 2 * one.damage)

    def test_shot_leads_a_moving_rival_during_frame_and_gesture_delay(self):
        origin = (470, 260)
        rival = Fighter((470, 130), health=(500, 550), velocity=(64, 0))
        attack = self.catalog.get("Jessie").attack
        earlier = forecast(attack, origin, rival, 7, 1, 32, clear)
        aligned = forecast(attack, origin, rival, 7, 1, 32, clear, input_delay=0.19)

        self.assertAlmostEqual(aligned.target[0] - earlier.target[0], 64 * 0.09)
        self.assertAlmostEqual(aligned.kill_time - earlier.kill_time, 0.09)
        edge = (aligned.target[0] + earlier.target[0]) / 2
        blocked_ahead = forecast(attack, origin, rival, 7, 1, 32,
                                 lambda start, target: target[0] < edge, input_delay=0.19)
        self.assertEqual(blocked_ahead.damage, 0)

    def test_shot_adjusts_impact_time_for_a_rival_closing_or_moving_away(self):
        origin = (470, 260)
        rival = Fighter((470, 130), health=(500, 550))
        attack = self.catalog.get("Jessie").attack
        stationary = forecast(attack, origin, rival, 7, 1, 32, clear)
        closing = forecast(attack, origin, replace(rival, velocity=(0, 78)), 7, 1, 32, clear)
        leaving = forecast(attack, origin, replace(rival, velocity=(0, -78)), 7, 1, 32, clear)

        self.assertLess(closing.kill_time, stationary.kill_time)
        self.assertGreater(leaving.kill_time, stationary.kill_time)
        self.assertGreater(closing.target[1], rival.position[1])
        self.assertLess(leaving.target[1], rival.position[1])

    def test_threat_accounts_for_the_opponents_approach_and_last_attack(self):
        own = self.fighter("Bull", (470, 282), health=(6200, 6400), ammo=(2, 2))
        rival = self.fighter("El Primo", (470, 177), ammo=(1, 2), super="unready")
        approaching = replace(rival, velocity=(0, 88))
        self.assertEqual(_danger(own.position, own, (rival,), 32, clear), (0, False))
        self.assertGreater(_danger(own.position, own, (approaching,), 32, clear)[0], 0)
        self.assertEqual(_danger(own.position, own, (approaching,), 32, blocked), (0, False))

        in_range = replace(rival, position=(470, 225))
        between_attacks = replace(in_range, last_attack_age=0.02)
        self.assertGreater(_danger(own.position, own, (in_range,), 32, clear, seconds=0.35)[0], 0)
        self.assertEqual(_danger(own.position, own, (between_attacks,), 32, clear, seconds=0.35), (0, False))

    def test_opponent_super_changes_exposure_decision(self):
        low = replace(self.own, health=(2600, 2700), fraction=.58)
        rival = Fighter((470, 100), super="ready")
        decision = decide(self.view(low, (rival,)), None, 32, clear, clear)
        self.assertIn("Super rival", decision.reason)
        self.assertEqual(decision.action, "hold")

    def test_ball_reserves_ammo_and_preserves_goal_cover(self):
        shot = BallPlan("Chute ao gol", (470, 100), holding=True, kick=True, objective="goal")
        self.assertEqual(decide(self.view(), shot, 32, clear, clear).action, "kick")
        empty = replace(self.own, ammo=(0, 0))
        self.assertEqual(decide(self.view(empty), shot, 32, clear, clear).action, "hold")
        self.assertEqual(decide(self.view(replace(empty, super="ready")), shot, 32, clear, clear).action,
                         "super_kick")
        defence = BallPlan("Cobrindo o gol", (470, 320), defensive=True, objective="defend")
        self.assertEqual(decide(self.view(empty), defence, 32, clear, clear).move, defence.target)

    def test_long_goal_shot_cannot_spend_normal_ammo(self):
        shot = BallPlan("Chute longo ao gol com o Super", (470, 60), holding=True, kick=True,
                        objective="goal", super_kick=True)
        self.assertEqual(decide(self.view(), shot, 32, clear, clear).action, "hold")
        ready = replace(self.own, super="ready")
        cast = decide(self.view(ready), shot, 32, clear, clear)
        self.assertEqual((cast.action, cast.target), ("super_kick", shot.target))

    def test_ambiguous_ammo_can_take_one_clear_shot(self):
        uncertain = replace(self.own, ammo=(0, 1))
        self.assertEqual(decide(self.view(uncertain), None, 32, clear, clear).action, "attack")
        self.assertEqual(decide(self.view(uncertain), None, 32, clear, clear, can_probe=False).action, "hold")

    def test_reloading_behind_the_team_uses_a_relative_waypoint(self):
        own = self.fighter("Carl", (451, 287), ammo=(0, 0), fraction=1)
        enemy = Fighter((743, 84), super="unready")
        result = decide(self.view(own, (enemy,)), None, 32, clear, clear)
        self.assertEqual(result.reason, "Recarregando atrás da equipe")
        self.assertTrue(result.relative_move)

    def test_trio_melee_advances_into_range_without_leaving_ally_cover(self):
        own = self.fighter("El Primo", (295, 274), health=(10881, 11700), fraction=1, ammo=(3, 3))
        allies = (Fighter((412.5, 286.5), fraction=0.97), Fighter((432.5, 324.5), fraction=0.97))
        for position in ((201, 235), (200.6, 274)):
            with self.subTest(enemy=position):
                enemy = Fighter(position, fraction=0.54)
                view = self.view(own, enemies=(enemy,), allies=allies)
                decision = decide_trio(view, 32, clear, clear)
                self.assertEqual(decision.reason, "Avançando para o alcance do ataque")
                self.assertLess(math.dist(decision.move, enemy.position), 3 * 32)
                self.assertLess(math.dist(decision.move, allies[0].position), 4.5 * 32)
                at_range = replace(view, own=replace(own, position=decision.move))
                self.assertEqual(decide_trio(at_range, 32, clear, clear).action, "attack")

    def test_trio_alone_enters_range_for_a_confirmed_fast_elimination(self):
        own = self.fighter("El Primo", (470, 300), health=(8500, 8700), fraction=1, ammo=(3, 3))
        enemy = self.fighter("Piper", (470, 168), health=(1200, 1350), fraction=.53, ammo=(1, 1), super="unready")
        vulnerable = decide_trio(self.view(own, (enemy,)), 32, clear, clear)
        healthy = decide_trio(self.view(own, (replace(enemy, health=(2800, 3000), fraction=.92),)), 32, clear, clear)

        self.assertEqual(vulnerable.reason, "Avançando para o alcance do ataque")
        self.assertLess(math.dist(vulnerable.move, enemy.position), 3 * 32)
        self.assertEqual(healthy.reason, "Mantendo cobertura até a equipe voltar")
        self.assertIsNone(healthy.move)

    def test_suplex_keeps_the_attack_on_a_wounded_carrier_in_range(self):
        own = self.fighter("El Primo", (349, 275), health=(10310, 11700), fraction=0.95, ammo=(2, 2))
        enemy = Fighter((295.5, 204.5), fraction=0.195, super="unready")
        punch = Decision("Pressionando para abrir espaço", action="attack", target=(307, 224),
                         ability=own.profiles[0].attack)
        self.assertFalse(gadget_use("Suplex Supplement", self.view(own, enemies=(enemy,)), punch, 32, clear, clear))
        healthy = replace(enemy, fraction=0.85)
        self.assertTrue(gadget_use("Suplex Supplement", self.view(own, enemies=(healthy,)), punch, 32, clear, clear))

    def test_last_ammo_helps_ally_with_ball_and_is_reserved_for_safe_pickup(self):
        ammo = replace(self.own, ammo=(1, 1))
        receive = BallPlan("Abrindo linha de passe", (515, 285), objective="support")
        self.assertEqual(decide(self.view(ammo), receive, 32, clear, clear).action, "attack")
        loose = BallPlan("Buscando a bola", (470, 288), objective="collect")
        rival = replace(self.rival, position=(470, 175))
        self.assertEqual(decide(self.view(ammo, (rival,)), loose, 32, clear, clear).action, "hold")

    def test_healthy_player_can_collect_an_open_ball_before_pressuring(self):
        loose = BallPlan("Buscando a bola", (500, 300), objective="collect")
        own = replace(self.own, ammo=(3, 3), fraction=0.94)
        rival = Fighter((470, 153), health=(1200, 1200), ammo=(0, 0), super="unready")
        decision = decide(self.view(own, (rival,)), loose, 32, clear, clear)
        self.assertEqual(decision.action, "hold")
        self.assertEqual(decision.move, loose.target)
        self.assertEqual(decision.reason, "Recolhendo a bola livre")

    def test_healthy_player_reserves_a_shot_on_the_clear_route_to_a_more_distant_ball(self):
        own = replace(self.own, position=(461.5, 275.5), fraction=1.0, ammo=(3, 3))
        rival = Fighter((271, 105), fraction=1.0, velocity=(-10.5, 78), super="unready")
        ball = BallPlan("Recolhendo a bola livre", (480, 128), objective="collect")
        view = self.view(own, enemies=(rival,))
        choice = decide(view, ball, 32, clear, clear, input_delay=0.15)

        self.assertEqual((choice.action, choice.move), ("hold", ball.target))
        self.assertEqual(decide(view, ball, 32, clear, blocked, input_delay=0.15).action, "attack")

    def test_empty_ammo_under_close_fire_takes_cover_even_when_hp_is_obscured(self):
        own = self.fighter("Bull", (452, 265), ammo=(0, 0), super=READY)
        enemy = self.fighter("Doug", (414, 238), health=(1800, 5000))
        ball = BallPlan("Buscando a bola", (480, 97), objective="collect")
        decision = decide(self.view(own, (enemy,)), ball, 32, clear, clear)
        self.assertTrue(decision.retreat)
        self.assertEqual(decision.reason, "Recuando para recarregar")
        self.assertGreater(math.dist(decision.move, enemy.position), math.dist(own.position, enemy.position))

    def test_recent_damage_keeps_hurt_brawler_moving_when_rival_is_behind_cover(self):
        own = self.fighter("Bull", (470, 280), health=(2400, 2800), fraction=0.40,
                           ammo=(2, 2), taking_damage=True)
        enemy = Fighter((470, 170), super="unready")
        decision = decide(self.view(own, enemies=(enemy,)), None, 32, blocked, clear)

        self.assertTrue(decision.retreat)
        self.assertEqual(decision.action, "hold")
        self.assertGreater(math.dist(decision.move, enemy.position), math.dist(own.position, enemy.position))
        no_damage = decide(self.view(replace(own, taking_damage=False), enemies=(enemy,)), None, 32, blocked, clear)
        self.assertFalse(no_damage.retreat)

    def test_reaches_short_escape_between_walls(self):
        own = replace(self.own, health=(1100, 1200), fraction=.25, ammo=(0, 0))
        enemy = Fighter((470, 160), super="aiming")
        def short_path(start, end):
            return 0 < end[0] - start[0] < 21 and 12 < end[1] - start[1] < 34
        result = decide(self.view(own, (enemy,)), None, 32, clear, short_path)
        self.assertTrue(result.retreat)
        self.assertTrue(short_path(own.position, result.move))
        self.assertLess(math.dist(own.position, result.move), 35)

    def test_healthy_short_range_brawlers_keep_their_attack_in_range(self):
        for name, distance in (("Bull", 4.6), ("El Primo", 2.7), ("Edgar", 1.7)):
            with self.subTest(brawler=name):
                hp = at_power(self.catalog.get(name).health, 3)
                own = self.fighter(name, (470, 300), health=(hp, hp), fraction=1, ammo=(3, 3))
                enemy = Fighter((470, 300 - distance * 32), health=(5100, 5500), super="unready")
                result = decide(self.view(own, (enemy,)), None, 32, clear, clear)
                self.assertEqual(result.action, "attack")
                self.assertLessEqual(math.dist(result.move or own.position, enemy.position),
                                     math.dist(own.position, enemy.position))

    def test_darryl_closes_to_effective_shotgun_range_with_a_safe_route(self):
        own = self.fighter("Darryl", (470, 300), health=(8800, 9000), fraction=1, ammo=(3, 3))
        enemy = self.fighter("Colt", (470, 140), health=(7000, 7500), ammo=(0, 0), super="unready")
        decision = decide(self.view(own, (enemy,)), None, 32, clear, clear)
        self.assertEqual(decision.action, "attack")
        self.assertEqual(decision.reason, "Pressionando a curta distância")
        self.assertLess(math.dist(decision.move, enemy.position), math.dist(own.position, enemy.position) - 20)

    def test_darryl_rolls_into_a_safe_finishing_distance_under_ally_cover(self):
        own = self.fighter("Darryl", (470, 306), health=(8800, 9000), fraction=1, ammo=(3, 3), super=READY)
        rival = self.fighter("Piper", (470, 98), health=(4200, 4500), ammo=(1, 1), super="unready")
        ally = Fighter((502, 230), fraction=.8)
        view = self.view(own, (rival,), (ally,))

        decision = decide(view, None, 32, clear, clear)
        self.assertEqual(decision.action, "super")
        self.assertEqual(decision.target, rival.position)
        self.assertNotEqual(decide(view, None, 32, clear, blocked).action, "super")
        self.assertNotEqual(decide(replace(view, allies=()), None, 32, clear, clear).action, "super")

    def test_healthy_melee_brawler_steps_in_against_an_isolated_enemy(self):
        own = self.fighter("El Primo", (470, 300), health=(7700, 7800), fraction=1, ammo=(3, 3))
        enemy = Fighter((470, 159), health=(3700, 4000), super="unready")
        result = decide(self.view(own, (enemy,)), None, 32, clear, clear)
        self.assertEqual(result.reason, "Avançando para o alcance do ataque")
        self.assertLess(math.dist(result.move, enemy.position), math.dist(own.position, enemy.position))
        control = BallControl()
        for now in (1, 2.6):
            self.assertEqual(control._check_progress(result, own.position, now, 32, clear,
                                                     relative_move=result.relative_move), result)

    def test_melee_brawler_keeps_goal_coverage_when_it_can_also_attack(self):
        own = self.fighter("Bull", (470, 300), health=(5800, 6000), fraction=1, ammo=(3, 3))
        enemy = Fighter((470, 162), health=(4800, 5000), super="unready")
        cover = BallPlan("Cobrindo o gol", (470, 380), objective="defend")
        result = decide(self.view(own, (enemy,)), cover, 32, clear, clear)
        self.assertEqual(result.action, "attack")
        self.assertGreaterEqual((result.move or own.position)[1], own.position[1])

    def test_short_range_brawler_retreats_with_low_health_or_enemy_super(self):
        own = self.fighter("Edgar", (470, 300), health=(2300, 2350), fraction=.53, ammo=(3, 3))
        enemy = Fighter((470, 240), health=(4400, 4500), super="ready")
        result = decide(self.view(own, (enemy,)), None, 32, clear, clear)
        self.assertTrue(result.retreat)
        self.assertGreater(math.dist(result.move, enemy.position), math.dist(own.position, enemy.position))

    def test_safe_quick_finish_on_lone_defender_takes_priority_over_retreat(self):
        own = self.fighter("El Primo", (470, 300), health=(3000, 3300), fraction=.45, ammo=(2, 2))
        defender = Fighter((470, 220), health=(550, 600), super="unready")
        retreat = BallPlan("Recuando para curar", (500, 340), defensive=True, objective="recover")

        choice = decide(self.view(own, (defender,)), retreat, 32, clear, clear)
        threatened = decide(self.view(own, (replace(defender, super="ready"),)), retreat, 32, clear, clear)
        crossfire = decide(self.view(own, (defender, Fighter((516, 250)))), retreat, 32, clear, clear)

        self.assertEqual(choice.reason, "Finalizando defensor isolado")
        self.assertEqual(choice.action, "attack")
        self.assertTrue(threatened.retreat)
        self.assertTrue(crossfire.retreat)

    def test_carrier_can_walk_the_safe_start_of_a_dangerous_forward_lane(self):
        own = self.fighter("El Primo", (480, 270), health=(6100, 6300), fraction=1, ammo=(3, 3))
        rivals = (Fighter((480, 80), super="unknown"), Fighter((500, 88), super="unready"))
        carrier = BallPlan("Conduzindo por uma faixa aberta", (480, 130), holding=True, objective="advance")
        view = self.view(own, rivals)
        safe = decide(view, carrier, 32, clear, clear)
        self.assertEqual(safe.move, (480, 230))
        self.assertFalse(safe.retreat)
        self.assertTrue(decide(view, carrier, 32, clear, clear, candidate=False).retreat)
        self.assertTrue(decide(view, carrier, 32, clear, blocked).retreat)
        charged = replace(view, enemies=(replace(rivals[0], super="ready"), rivals[1]))
        self.assertTrue(decide(charged, carrier, 32, clear, clear).retreat)

    def test_edgar_uses_mobility_super_only_with_room_and_follow_up(self):
        own = self.fighter("Edgar", (470, 300), health=(4400, 4440), fraction=1, ammo=(3, 3), super="ready")
        enemy = Fighter((470, 170), health=(1800, 2200), super="unready")

        def separated(start, end):
            return (start[1] < 240) == (end[1] < 240)

        engage = decide(self.view(own, (enemy,)), None, 32, separated, separated)
        self.assertEqual(engage.action, "super")
        self.assertLess(math.dist(engage.target, enemy.position), 32)
        self.assertFalse(separated(own.position, engage.target))

        second = Fighter((505, 183), health=(4700, 5000), super="unready")
        unsafe = (
            (self.view(own, (enemy, second)), None, separated),
            (self.view(own, (replace(enemy, super="ready"),)), None, separated),
            (self.view(replace(own, ammo=(1, 1)), (enemy,)), None, separated),
            (self.view(own, (enemy,)), BallPlan("Cobrindo o gol", (470, 320), defensive=True, objective="defend"), separated),
            (self.view(own, (enemy,)), None, lambda start, end: start != end and separated(start, end)),
        )
        for index, (view, ball, path) in enumerate(unsafe):
            with self.subTest(scenario=index):
                self.assertNotEqual(decide(view, ball, 32, separated, path).action, "super")

    def test_movement_supers_cast_at_the_planned_distance(self):
        for name in ("Bull", "El Primo", "Edgar"):
            with self.subTest(brawler=name):
                own = self.fighter(name, (470, 260))
                ability = own.profiles[0].super
                choice = Decision("Super", action="super", target=(470, 260 - ability.reach * 16), ability=ability)
                controller = BallControl()
                controller.latest = self.view(own)
                controller.super_charge.observe(READY, 10)
                play = Mock(attack_min_interval=0.32, super_cooldown=0.6)
                play.window_controller.width = 960
                play.angle_from_direction.return_value = 270
                controller.perform(play, choice, {}, 10)
                play.window_controller.cast_combat.assert_called_once()
                args, kwargs = play.window_controller.cast_combat.call_args
                self.assertEqual(args, (270,))
                self.assertTrue(kwargs["super_button"])
                self.assertFalse(kwargs["tap"])
                self.assertAlmostEqual(kwargs["strength"], 0.5)

    def test_ball_kick_preserves_carls_ammo(self):
        for name, spent in (("Carl", 0), ("Barley", 1)):
            with self.subTest(brawler=name):
                control = BallControl()
                control.latest = self.view(self.fighter(name, (470, 260)), enemies=())
                control.profile_name = name.casefold()
                choice = Decision("Chute", action="kick", target=(470, 150))
                play = Mock(attack_min_interval=0.32)
                play.window_controller.width = 960
                play.angle_from_direction.return_value = 270
                control.perform(play, choice, {}, 10)
                self.assertEqual(control.spent, spent)
                self.assertEqual(control.counts["kicks"], 1)

    def test_primo_spends_super_for_supported_ball_without_an_instant_kill(self):
        own = self.fighter("El Primo", (470, 390), health=(7000, 7300), fraction=.86, ammo=(3, 3), super="ready")
        rival = Fighter((470, 255), health=(5900, 6200), super="unready")
        teammate = Fighter((515, 350), fraction=.85)
        ball = BallPlan("Disputando a bola", (475, 260), objective="collect")
        view = self.view(own, (rival,), (teammate,))
        candidate = decide(view, ball, 32, clear, clear)
        reference = decide(view, ball, 32, clear, clear, candidate=False)
        self.assertEqual(candidate.action, "super")
        self.assertNotEqual(reference.action, "super")
        self.assertGreater(math.dist(candidate.target, own.position), 70)

    def test_primo_can_interrupt_the_ball_carrier_with_a_safe_jump(self):
        own = self.fighter("El Primo", (470, 390), health=(7500, 7800), fraction=1, ammo=(3, 3), super="ready")
        enemy = Fighter((470, 280), health=(2600, 3000), super="unready")
        cover = BallPlan("Cobrindo o gol", (470, 430), defensive=True, objective="defend", carrier=enemy.position)

        def separated(start, end):
            return (start[1] < 330) == (end[1] < 330)

        self.assertEqual(decide(self.view(own, (enemy,)), cover, 32, separated, separated).action, "super")
        self.assertEqual(decide(self.view(own, (enemy,)), cover, 32, separated, blocked).action, "hold")

    def test_attacks_the_rival_carrying_the_ball_instead_of_the_nearest_goal(self):
        carrier = replace(self.rival, position=(510, 300))
        decoy = replace(self.rival, position=(470, 350))
        defence = BallPlan("Cobrindo o gol", (470, 353), defensive=True, objective="defend",
                           carrier=carrier.position)
        result = decide(self.view(enemies=(decoy, carrier)), defence, 32, clear, clear)
        self.assertEqual(result.target, carrier.position)

    def test_self_protection_is_used_under_pressure_during_retreat(self):
        rosa = self.fighter("Rosa", (470, 260), health=(2600, 2660), fraction=.36, ammo=(2, 2), super="ready")
        rival = self.fighter("Shelly", (470, 220), health=(5200, 5500), fraction=.9, ammo=(3, 3), super="unready")
        under_fire = decide(self.view(rosa, (rival,)), None, 32, clear, clear)
        self.assertTrue(under_fire.retreat)
        self.assertEqual(under_fire.action, "super")
        self.assertEqual(under_fire.target, rosa.position)

        at_cover = decide(self.view(rosa, (rival,)), None, 32, blocked, clear)
        self.assertNotEqual(at_cover.action, "super")

    def test_joystick_follows_short_waypoint_with_a_wall_beyond_it(self):
        play = Play.__new__(Play)
        play.window_controller = Mock(scale_factor=0.5, width_ratio=0.5, height_ratio=0.5)
        play.TILE_SIZE = 64
        play.frame = np.zeros((540, 960, 3), np.uint8)
        walls = [(480, 249, 510, 289)]
        movement = play.adaptive_ball_movement((450, 270), (465, 270), {"ball_walls": walls})
        self.assertGreater(movement[0], 0)
        self.assertEqual(movement[1], 0)
        play.window_controller.stop_joystick.assert_not_called()

    def test_joystick_preserves_the_angle_already_checked_against_walls(self):
        play = Play.__new__(Play)
        play.window_controller = Mock(scale_factor=0.5, width_ratio=0.5, height_ratio=0.5)
        play.TILE_SIZE = 64
        play.frame = np.zeros((540, 960, 3), np.uint8)
        origin = (480, 280)
        target = (origin[0] + 64, origin[1] - 36)

        dx, dy = play.adaptive_ball_movement(origin, target, {})

        self.assertGreater(dx, 0)
        self.assertAlmostEqual(dy / dx, -36 / 64)

    def test_joystick_can_start_leaving_gas_before_a_safe_step_is_in_range(self):
        play = Play.__new__(Play)
        play.window_controller = Mock(scale_factor=0.5, width_ratio=0.5, height_ratio=0.5)
        play.TILE_SIZE = 64
        play.frame = np.zeros((540, 960, 3), np.uint8)
        fog = np.zeros((540, 960), np.uint8)
        fog[:, 400:] = 255
        data = {"fog_mask": (fog, (0, 0))}

        escape = play.adaptive_ball_movement((480, 270), (330, 270), data)
        self.assertLess(escape[0], 0)
        self.assertIsNone(play.adaptive_ball_movement((480, 270), (630, 270), data))

    def test_goal_banner_without_countdown_is_not_a_respawn(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        frame[158:178, 445:572] = 255
        self.assertFalse(has_respawn_countdown(frame))
        cv2.putText(frame, "4", (498, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        self.assertTrue(has_respawn_countdown(frame))

    def test_new_ammo_reading_after_shot_is_not_decremented_again(self):
        controller = BallControl()
        controller.in_match = True
        controller.mode = "active"
        controller.shot_at = 100.0
        controller.spent = 1
        controller.vision.ammo_seen = 100.15
        play = Mock(current_brawler="shelly", is_super_ready=False, super_cooldown=0.6)
        play.window_controller.width = 960
        play.window_controller.brawler_power_level = 3
        play.get_player_pos.return_value = self.own.position
        data = {"player": [(0, 0, 10, 10)], "enemy": [], "teammate": [], "ball_walls": []}
        frame = SimpleNamespace(timestamp=100.201, raw=np.zeros((456, 960, 3), np.uint8))
        view = self.view(replace(self.own, ammo=(1, 1)), enemies=())
        with patch.object(controller.vision, "observe", return_value=view):
            controller.evaluate(play, data, None, frame)
        self.assertEqual(controller.latest.own.ammo, (1, 1))

    def test_goal_shot_keeps_the_release_and_flight_frames_without_counting_a_goal(self):
        controller = BallControl()
        controller.mode, controller.policy = "active", "candidate"
        controller.in_match, controller.started = True, 100.0
        controller.latest = self.view(enemies=())
        controller.last_objective = "goal"
        image = np.zeros((456, 960, 3), np.uint8)
        controller.last_phone_frame = SimpleNamespace(timestamp=100.1, raw=image)
        play = Mock()
        play.current_brawler = "shelly"
        play.attack_min_interval = 0.25
        play.window_controller.width = 960
        play.get_player_pos.return_value = self.own.position
        data = {"player": [(0, 0, 10, 10)], "enemy": [], "teammate": [], "ball_walls": []}
        shot = Decision("Chute ao gol", action="kick", target=(475, 120))
        controller.perform(play, shot, data, 100.1)
        with patch.object(controller.vision, "observe", return_value=controller.latest):
            for stamp in (100.5, 100.9):
                frame = SimpleNamespace(timestamp=stamp, raw=image.copy())
                controller.evaluate(play, data, None, frame)
        self.assertEqual(set(controller.examples), {"kick", "goal-shot", "goal-shot-release", "goal-shot-flight"})
        for second, target in ((102, (460, 120)), (104, (490, 120))):
            controller.last_objective = "goal"
            controller.last_phone_frame = SimpleNamespace(timestamp=second, raw=image)
            controller._record_goal_shot(replace(shot, target=target), second)
            with patch.object(controller.vision, "observe", return_value=controller.latest):
                for stamp in (second + 0.4, second + 0.8):
                    frame = SimpleNamespace(timestamp=stamp, raw=image.copy())
                    controller.evaluate(play, data, None, frame)
        self.assertEqual(controller.examples["goal-shot"][1]["target"], shot.target)
        self.assertEqual(controller.examples["goal-shot-latest"][1]["target"], (490, 120))
        self.assertEqual(controller.examples["goal-shot-latest-flight"][1]["target"], (490, 120))
        self.assertIsNone(controller.goals.count())
        self.assertIsNone(controller.goal_shot)

    def test_shadow_never_executes_and_mode_is_fixed_until_next_match(self):
        controller = BallControl()
        play = Mock()
        raw = np.zeros((456, 960, 3), np.uint8)
        phone_frame = SimpleNamespace(raw=raw, timestamp=10, number=1, geometry=0)
        with patch("brawl_ball_control.has_brawl_ball_scoreboard", return_value=True):
            self.assertTrue(controller.update_state(play, phone_frame, "match", "shelly", lambda: {}))
            self.assertEqual(controller.mode, "shadow")
            again = replace_frame(phone_frame, number=2)
            self.assertTrue(controller.update_state(play, again, "match", "shelly",
                                                    lambda: {"brawl_ball_combat_mode": "active"}))
            self.assertEqual(controller.mode, "shadow")
            self.assertFalse(controller.update_state(play, again, "match", "shelly", lambda: {}))
        play.window_controller.assert_not_called()

    def test_managed_match_keeps_its_validated_catalog_across_live_disk_updates(self):
        controller = BallControl()
        controller.configure_match("brawl-ball", "candidate", "jessie")
        play = Mock()
        raw = np.zeros((456, 960, 3), np.uint8)
        frame = SimpleNamespace(raw=raw, timestamp=10, number=1, geometry=0)

        with (patch("brawl_ball_control.has_brawl_ball_scoreboard", return_value=True),
              patch("brawl_ball_control.load_catalog", side_effect=AssertionError("catalog reloaded during the session"))):
            self.assertTrue(controller.update_state(play, frame, "match", "jessie", lambda: {}))
            self.assertEqual(controller.mode, "active")
            controller.finish_match(play)
            self.assertTrue(controller.update_state(play, replace_frame(frame, number=2), "match", "jessie", lambda: {}))
            self.assertEqual(controller.mode, "active")

        with self.assertRaisesRegex(RuntimeError, "perfil de combate"):
            controller.configure_match("brawl-ball", "candidate", "sem perfil")

    def test_match_review_saves_score_from_the_final_goal_animation(self):
        controller = BallControl()
        controller.last_live_score = (1, 0)
        controller.goals.score = (2, 0)
        controller.goals.banners[(1, 0)] = (object(), {"score": (1, 0)})
        self.assertEqual(controller.review()["last_visible_score"], (2, 0))
        controller.last_live_score = (2, 1)
        self.assertEqual(controller.review()["last_visible_score"], (2, 1))

    def test_burst_interval_prevents_a_second_gesture_before_the_attack_finishes(self):
        colt = self.fighter("Colt", (470, 280), health=(4800, 4800), ammo=(3, 3))
        controller = BallControl()
        controller.latest = self.view(colt, enemies=())
        play = Mock()
        play.attack_min_interval = 0.32
        play.window_controller.width = 960
        play.window_controller.cast_combat.return_value = True
        attack = Decision("Atacando", action="attack", target=(465, 100), ability=colt.profiles[0].attack)
        kick = Decision("Chute ao gol", action="kick", target=(465, 100))
        with patch("brawl_ball_control.time.time", return_value=100.0):
            controller.perform(play, attack, {}, 100.0)
            controller.perform(play, attack, {}, 100.42)
            controller.perform(play, kick, {}, 100.59)
            self.assertEqual(play.window_controller.cast_combat.call_count, 1)
            controller.perform(play, kick, {}, 100.67)
        self.assertEqual(play.window_controller.cast_combat.call_count, 2)
        self.assertEqual(controller.counts["kicks"], 1)

    def test_quick_shot_at_close_range_sends_movement_before_the_tap(self):
        own = self.fighter("Bull", (470, 280), ammo=(1, 1))
        rival = Fighter((470, 193))
        controller = BallControl()
        controller.latest = self.view(own, enemies=(rival,))
        controller.last_phone_frame = SimpleNamespace(timestamp=12.0)
        play = Mock(attack_min_interval=0.32)
        play.window_controller.width = 960
        play.adaptive_ball_movement.return_value = (34, 13)
        play.window_controller.cast_combat.return_value = True
        attack = Decision("Finalizando defensor isolado", move=(495, 265), action="attack",
                          target=rival.position, ability=own.profiles[0].attack)
        with patch("brawl_ball_control.time.time", return_value=12.16):
            self.assertEqual(controller.perform(play, attack, {}, 12.0), (34, 13))

        self.assertTrue(play.window_controller.cast_combat.call_args.kwargs["tap"])
        calls = [call[0] for call in play.mock_calls]
        self.assertLess(calls.index("do_movement"), calls.index("window_controller.cast_combat"))
        self.assertEqual(controller.counts["quick_shots"], 1)

    def test_quick_shot_keeps_manual_aim_for_a_crossing_or_ambiguous_target(self):
        own = self.fighter("Colt", (470, 280), ammo=(2, 2))
        rival = Fighter((470, 228))
        controller = BallControl()
        controller.latest = self.view(own, enemies=(rival,))
        attack = Decision("Pressionando", action="attack", target=(492, 228), ability=own.profiles[0].attack)
        self.assertIsNone(controller._quick_shot_target(attack, 32, (), Play))
        straight = replace(attack, target=rival.position)
        self.assertEqual(controller._quick_shot_target(straight, 32, (), Play), rival.position)
        self.assertIsNone(controller._quick_shot_target(straight, 32, [(460, 245, 480, 260)], Play))
        controller.scene_geometry = {"cubes": {"boxes": [(473, 244)]}}
        self.assertIsNone(controller._quick_shot_target(straight, 32, (), Play))
        controller.scene_geometry = {}
        controller.latest = self.view(own, enemies=(rival, Fighter((487, 232))))
        self.assertIsNone(controller._quick_shot_target(straight, 32, (), Play))

    def test_circuit_quick_shot_uses_shorter_interval_when_a_burst_is_finished(self):
        from circuit_policy import DEFAULT

        own = self.fighter("Bull", (470, 280), ammo=(1, 1))
        rival = Fighter((470, 210))
        control = BallControl()
        control.circuit_tuning = DEFAULT
        control.latest = self.view(own, enemies=(rival,))
        control.last_phone_frame = SimpleNamespace(timestamp=12.26)
        control.shot_at, control.shot_interval = 12.0, .42
        play = Mock(attack_min_interval=.35)
        play.window_controller.width = 960
        play.window_controller.cast_combat.return_value = True
        attack = Decision("Finalizando", action="attack", target=rival.position, ability=own.profiles[0].attack)
        with patch("brawl_ball_control.time.time", return_value=12.27):
            control.perform(play, attack, {}, 12.26)
            play.window_controller.cast_combat.assert_not_called()
            control.shot_interval = .19
            control.perform(play, attack, {}, 12.26)
        self.assertTrue(play.window_controller.cast_combat.call_args.kwargs["tap"])

    def test_najia_followup_is_recorded_as_its_own_gesture_in_the_episode(self):
        from circuit_episodes import KINDS
        from circuit_policy import DEFAULT

        own = self.fighter("Najia", (470, 280), ammo=(0, 0))
        rival = Fighter((500, 145), fraction=.2)
        control = BallControl()
        control.configure_match("bounty", "candidate", "najia", tuning=DEFAULT)
        control.profile_name = "najia"
        control.latest = self.view(own, enemies=(rival,))
        control.last_phone_frame = SimpleNamespace(timestamp=20, number=5)
        play = Mock(attack_min_interval=.35)
        play.window_controller.width = 960
        play.window_controller.try_secondary_attack.return_value = rival.position
        with patch("brawl_ball_control.time.time", return_value=20.1):
            control.perform(play, Decision("Mantendo cobertura"), {}, 20)
        self.assertEqual(control.counts["secondary_attacks"], 1)
        self.assertEqual(control.spent, 0)
        _, action, info = control.circuit_episode.frames[0]
        self.assertEqual(action[0], KINDS["secondary_attack"])
        self.assertEqual(info["executed"], KINDS["secondary_attack"])
        self.assertEqual(info["frame_id"], 5)
        control.hazard_step = True
        control.perform(play, Decision("Evitando dano em área"), {}, 20.2)
        play.window_controller.try_secondary_attack.assert_called_once()

    def test_circuit_counts_reversals_when_navigation_labels_alternate(self):
        from circuit_policy import DEFAULT

        controller = BallControl()
        controller.circuit_tuning = DEFAULT
        origin = (470, 280)
        reach = lambda *args: True
        first = Decision("Avançando", move=(530, 280))
        second = Decision("Buscando cobertura", move=(410, 280))
        controller._check_progress(first, origin, 3.0, 32, reach)
        controller._check_progress(second, origin, 3.1, 32, reach)
        correction = controller._check_progress(first, origin, 3.2, 32, reach)
        self.assertEqual(controller.counts["route_changes"], 1)
        self.assertNotEqual(correction.move, first.move)
        retreat = Decision("Recuando", move=(470, 328), retreat=True)
        self.assertEqual(controller._check_progress(retreat, origin, 3.25, 32, reach), retreat)

    def test_transformed_meg_uses_observed_maximum_health(self):
        vision = CombatVision(self.catalog)
        vision.own.profile = self.catalog.get("Meg")
        vision.own.full_hp = 7400
        self.assertEqual([p.form for p in vision._fighter(vision.own, 10, 11).profiles], ["MechaDudeBig"])

    def test_unidentified_ball_rival_health_uses_confirmed_full_health(self):
        vision = CombatVision(self.catalog)
        track = Track(1, (480, 180), 10, fraction=0.25, full_hp=8000)
        rival = vision._fighter(track, 10, use_observed_maximum=True)
        self.assertEqual(rival.profiles, ())
        self.assertAlmostEqual(rival.health[0], 1040)
        self.assertAlmostEqual(rival.health[1], 2960)
        self.assertIsNone(vision._fighter(track, 10).health)

    def test_health_ocr_reaches_each_visible_rival_with_same_frame_budget(self):
        vision = CombatVision(self.catalog)
        image = np.zeros((456, 960, 3), np.uint8)
        rivals = [(350, 186), (470, 160), (590, 178)]
        tracks = [Track(index, point, 10, profile=self.rival.profiles[0])
                  for index, point in enumerate(rivals, 1)]
        vision.tracks = {track.id: track for track in tracks}
        hud = SimpleNamespace(health=1.0, ammo=(3, 3), digits=image[:8, :32])
        future = Mock(result=Mock(return_value=({}, None, None)))
        with (patch.object(vision, "_associate", return_value=tracks),
              patch("brawl_ball_vision.read_fighter_hud", return_value=hud),
              patch("brawl_ball_vision._WORKER.submit", return_value=future) as submit):
            for index in range(3):
                frame = SimpleNamespace(raw=image, game=image, timestamp=10.0 + index, number=index + 1)
                vision.observe(frame, self.own.position, rivals, (), self.own.profiles[0], 3, "unready")
        self.assertEqual([[key for key, _ in call.args[2]] for call in submit.call_args_list],
                         [[0, 1], [0, 2], [0, 3]])

    def test_health_stays_available_during_a_short_hit_flash_then_expires(self):
        vision = CombatVision(self.catalog)
        image = np.zeros((456, 960, 3), np.uint8)
        high = SimpleNamespace(health=0.92, ammo=(2, 2), digits=image[:8, :32])
        hurt = replace_frame(high, health=0.41)
        readings = []
        with (patch("brawl_ball_vision.read_fighter_hud", side_effect=(high, hurt, None, None)),
              patch("brawl_ball_vision._WORKER.submit", return_value=Future())):
            for index, stamp in enumerate((10.0, 10.10, 10.33, 10.60), 1):
                frame = SimpleNamespace(raw=image, game=image, timestamp=stamp, number=index)
                readings.append(vision.observe(frame, self.own.position, (), (), self.own.profiles[0], 3, "unready").own)
        self.assertEqual([(fighter.fraction, fighter.taking_damage) for fighter in readings],
                         [(0.92, False), (0.41, True), (0.41, True), (None, False)])

    def test_active_combat_still_processes_result_when_state_checker_lags(self):
        play = Mock()
        play.adaptive_ball.mode = "active"
        play.adaptive_ball.charge_at = None
        play.adaptive_ball.update_state.return_value = False
        play.time_since_walls_checked, play.walls_treshold = time.time(), 10
        play.last_walls_data, play.last_bushes_data, play.last_map_object_data = [], [], {}
        play.get_main_data.return_value = {}
        play.validate_game_data.return_value = None
        play.time_since_player_last_found = time.time()
        play.time_since_last_proceeding, play.no_detection_proceed_delay = 0, 0
        main = Mock()
        main.get_latest_state.return_value = "match"
        frame = np.zeros((540, 960, 3), np.uint8)
        with patch("play.get_state", return_value="end_victory"):
            Play.main(play, frame, "shelly", main, phone_frame=Mock())
        main.handle_detected_state.assert_called_once_with("end_victory")
        play.adaptive_ball.perform.assert_not_called()


def replace_frame(frame, **values):
    return SimpleNamespace(**{**vars(frame), **values})


class HudTests(unittest.TestCase):
    def test_tinted_ammo_does_not_replace_a_low_health_bar(self):
        background = cv2.cvtColor(np.array([[[57, 60, 99]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)[0, 0]
        frame = np.full((456, 960, 3), background, dtype=np.uint8)
        cv2.putText(frame, "BOT 2", (452, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (54, 239, 26), 1)
        cv2.putText(frame, "665", (456, 179), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (244, 244, 244), 2)
        frame[181:186, 448:493] = (31, 22, 44)
        frame[181:185, 449:453] = (221, 36, 50)
        frame[186:194, 448:493] = (32, 22, 32)
        for left in (449, 464, 479):
            frame[188:192, left:left + 14] = (215, 32, 53)

        hud = read_fighter_hud(frame, (470, 243), "own", capacity=3)
        self.assertIsNotNone(hud)
        self.assertLess(hud.health, 0.15)

    def test_health_bar_stays_visible_when_effects_shorten_the_detected_body_box(self):
        frame = np.full((456, 960, 3), (40, 35, 100), np.uint8)
        cv2.putText(frame, "BOT", (455, 198), cv2.FONT_HERSHEY_SIMPLEX, .49, (52, 240, 22), 1)
        cv2.putText(frame, "6660", (455, 208), cv2.FONT_HERSHEY_SIMPLEX, .37, (255, 255, 255), 1)
        frame[209:218, 447:494] = (16, 17, 24)
        frame[211:215, 449:491] = (88, 244, 47)
        frame[218:224, 447:494] = (16, 17, 24)
        for left in (449, 464, 479):
            frame[219:223, left:left + 12] = (230, 157, 35)

        reading = read_fighter_hud(frame, (470, 242), "own", capacity=3)

        self.assertGreaterEqual(reading.health, 0.95)
        self.assertEqual(reading.ammo, (3, 3))

    def test_visible_ammo_pips_take_priority_over_a_dark_background(self):
        frame = np.full((456, 960, 3), (39, 34, 105), np.uint8)
        cv2.putText(frame, "BOT", (455, 173), cv2.FONT_HERSHEY_SIMPLEX, .49, (52, 240, 22), 1)
        cv2.putText(frame, "7200", (455, 182), cv2.FONT_HERSHEY_SIMPLEX, .37, (255, 255, 255), 1)
        frame[185:189, 450:491] = (111, 242, 19)
        frame[191:196, 448:493] = (144, 143, 147)
        for left in (450, 465, 480):
            frame[192:195, left:left + 13] = (144, 83, 43)

        reading = read_fighter_hud(frame, (470, 240), "own", capacity=3)
        self.assertEqual(reading.ammo, (3, 3))

        frame[191:196, 448:493] = (39, 34, 105)
        reading = read_fighter_hud(frame, (470, 240), "own", capacity=3)
        self.assertIsNone(reading.ammo)

        frame[192:195, 448:493] = (12, 14, 24)
        reading = read_fighter_hud(frame, (470, 240), "own", capacity=3)
        self.assertEqual(reading.ammo, (0, 0))

    def test_recognizes_full_ammo_below_a_tall_brawler_health_bar(self):
        frame = np.full((456, 960, 3), (71, 121, 66), np.uint8)
        cv2.putText(frame, "BOT", (454, 168), cv2.FONT_HERSHEY_SIMPLEX, .49, (52, 240, 22), 1)
        cv2.putText(frame, "6000", (456, 177), cv2.FONT_HERSHEY_SIMPLEX, .37, (255, 255, 255), 1)
        cv2.rectangle(frame, (448, 179), (493, 187), (10, 12, 26), -1)
        cv2.rectangle(frame, (450, 181), (491, 184), (111, 242, 19), -1)
        cv2.rectangle(frame, (448, 188), (493, 196), (11, 14, 34), -1)
        for left in (450, 465, 480):
            cv2.rectangle(frame, (left, 190), (left + 12, 193), (230, 157, 35), -1)
        reading = read_fighter_hud(frame, (470, 246), "own", capacity=3)
        self.assertGreaterEqual(reading.health, 0.95)
        self.assertEqual(reading.ammo, (3, 3))

    def test_detects_health_and_two_ammo_pips(self):
        frame = np.full((456, 960, 3), (71, 121, 66), np.uint8)
        cv2.rectangle(frame, (449, 197), (493, 202), (10, 12, 26), -1)
        cv2.rectangle(frame, (450, 197), (481, 200), (111, 242, 19), -1)
        cv2.putText(frame, "3200", (456, 192), cv2.FONT_HERSHEY_SIMPLEX, .37, (255, 255, 255), 1)
        cv2.putText(frame, "BOT", (454, 181), cv2.FONT_HERSHEY_SIMPLEX, .49, (52, 240, 22), 1)
        cv2.rectangle(frame, (450, 205), (494, 213), (11, 14, 34), -1)
        cv2.rectangle(frame, (451, 208), (464, 210), (230, 157, 35), -1)
        cv2.rectangle(frame, (466, 208), (479, 210), (230, 157, 35), -1)
        reading = read_fighter_hud(frame, (470, 248), "own", capacity=3)
        self.assertIsNotNone(reading)
        self.assertAlmostEqual(reading.health, .78, delta=.07)
        self.assertEqual(reading.ammo, (2, 2))

    def test_super_detector_distinguishes_charged_ring_from_base(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        center = (460, 218)
        cv2.ellipse(frame, center, (19, 14), 0, 0, 360, (242, 45, 45), 3)
        self.assertEqual(read_enemy_super(frame, center), "unready")
        cv2.ellipse(frame, center, (31, 23), 0, 0, 360, (242, 45, 45), 3)
        self.assertEqual(read_enemy_super(frame, center), "ready")


if __name__ == "__main__":
    unittest.main()
