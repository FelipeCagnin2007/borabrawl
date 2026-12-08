from concurrent.futures import Future
from dataclasses import replace
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import scrcpy
from borabrawl_web.phone import Frame, UsbController
from brawl_ball_catalog import Ability
from brawl_ball_combat import Decision
from brawl_ball_control import BallControl
from brawl_ball_vision import CombatFrame, Fighter
from combat_adaptation import MotionProgress
from combat_aim import AimSnapshot, LatestAim, resolve_aim
from combat_geometry import LatestWallScan, WallRoute
from combat_timing import CombatTiming
from play import Play


def frame(number, stamp, *, geometry=7, ready=1_000_000_000):
    raw = np.zeros((456, 960, 3), dtype=np.uint8)
    return Frame(raw, raw, stamp, number, geometry, ready)


class WallScanTests(TestCase):
    @staticmethod
    def read(scan, image, offset, epoch, executor):
        return scan.update(image, offset, epoch, executor=executor, detect=Mock(), interval=.2)

    def test_wall_result_is_projected_from_its_own_frame_and_latest_job_is_bounded(self):
        scan = LatestWallScan()
        first, second = Future(), Future()
        executor = Mock()
        executor.submit.side_effect = first, second
        self.assertEqual(self.read(scan, frame(1, 10.), (10, 0), (7, 0), executor), ({}, None))
        self.assertEqual(self.read(scan, frame(2, 10.25), (20, 0), (7, 0), executor), ({}, None))
        self.assertEqual(executor.submit.call_count, 1)
        first.set_result({"wall": [(450, 180, 480, 210)], "bush": [(490, 200, 530, 230)]})
        objects, proof = self.read(scan, frame(3, 10.35), (30, 0), (7, 0), executor)
        self.assertEqual(proof, (1, 10.))
        self.assertEqual(objects["wall"], ((470, 180, 500, 210),))
        self.assertNotIn("bush", Play.blocking_map_object_classes() | Play.line_of_sight_map_object_classes())
        second.set_result({"wall": [(10, 10, 20, 20)]})
        self.assertEqual(scan.project((0, 0), (7, 1), 10.4), ({}, None))

    def test_wall_gone_on_two_reliable_scans_and_old_result_expires(self):
        scan = LatestWallScan()
        jobs = [Future() for _ in range(4)]
        executor = Mock()
        executor.submit.side_effect = jobs
        readings = ({"wall": [(450, 180, 480, 210)]}, {"bush": [(490, 200, 530, 230)]},
                    {"bush": [(490, 200, 530, 230)]})
        for i, objects in enumerate(readings):
            stamp = 10 + i * .21
            self.read(scan, frame(i * 2 + 1, stamp), (0, 0), (7, 0), executor)
            jobs[i].set_result(objects)
            aligned, _ = self.read(scan, frame(i * 2 + 2, stamp + .08), (0, 0), (7, 0), executor)
            self.assertEqual(bool(aligned.get("wall")), i < 2)
        self.assertEqual(scan.project((0, 0), (7, 0), 12), ({}, None))

    def test_route_keeps_a_clear_corner_and_avoids_a_failed_direction(self):
        route, motion = WallRoute(), MotionProgress()
        obstacles = [(451, 210, 481, 274)]
        origin, goal = (421, 239), (519, 239)

        def blocked(a, b, walls):
            return Play.walls_block_swept_circle(a, b, 11, walls)

        options = dict(walls=obstacles, blocked=blocked, walk=lambda a, b: not blocked(a, b, obstacles),
                       shape=(456, 960), motion=motion, risk=lambda _: 0)
        point = route.choose(origin, goal, (0, 0), 32, 10., **options)
        self.assertIsNotNone(point)
        self.assertFalse(blocked(origin, point, obstacles))
        self.assertEqual(route.choose(origin, goal, (0, 0), 32, 10.4, **options), point)
        length = np.linalg.norm(np.subtract(point, origin))
        motion.heading = tuple((a - b) / length for a, b in zip(point, origin))
        motion.stalled = True
        recovery = route.choose(origin, goal, (0, 0), 32, 10.65, **options)
        self.assertIsNotNone(recovery)
        self.assertNotEqual(recovery, point)
        self.assertFalse(blocked(origin, recovery, obstacles))


class ReleaseTests(TestCase):
    def setUp(self):
        self.target = Fighter((470, 220), fraction=1., track_id=4, velocity=(0, 32))
        self.view = CombatFrame(Fighter((389, 220), ammo=(2, 2)), (self.target,), (), (0, 0), 60)
        self.action = Decision("Atacar", action="attack", track_id=4, target=self.target.position,
                               ability=Ability("line", 8, damage=950, speed=12))

    def snapshot(self, number=1, *, target=None, wall_seen=10., clear=lambda *_: True):
        view = replace(self.view, enemies=(target or self.target,))
        return AimSnapshot(frame(number, 10.), view, (7, 2), (0, 0), wall_seen, clear, None, 32)

    def test_release_targets_the_current_observation_and_suppresses_closed_lines(self):
        first = self.snapshot()
        later = replace(self.target, position=(476, 240))
        second = self.snapshot(2, target=later)
        clocks = dict(now=10.03, now_ns=1_030_000_000)
        original = resolve_aim(self.action, 4, first, first, **clocks)
        moved = resolve_aim(self.action, 4, first, second, **clocks)
        self.assertGreater(moved.angle, original.angle)
        self.assertIsNone(resolve_aim(self.action, 4, first, replace(second, clear=lambda *_: False), **clocks))
        self.assertIsNone(resolve_aim(self.action, 4, first, replace(second, epoch=(7, 3)), **clocks))
        self.assertIsNone(resolve_aim(self.action, 4, first, self.snapshot(2, target=replace(later, track_id=9)), **clocks))
        self.assertIsNone(resolve_aim(self.action, 4, first, second, now=10.2, now_ns=1_200_000_000))

    def test_aim_can_wait_briefly_for_a_new_track_then_applies_its_line_of_sight(self):
        first = self.snapshot()
        second = replace(self.snapshot(2, target=replace(self.target, position=(476, 240))),
                         frame=frame(2, 10.14, ready=1_140_000_000))
        aim = LatestAim()
        for snapshot in (second, replace(second, clear=lambda *_: False), None):
            aim.publish(first)

            def next_snapshot(condition, *, timeout):
                self.assertLessEqual(timeout, .04)
                self.assertFalse(condition())
                aim.publish(snapshot)
                self.assertTrue(condition())

            with (patch.object(aim._updated, "wait_for", side_effect=next_snapshot),
                  patch("combat_aim.time.monotonic_ns", return_value=1_197_000_000),
                  patch("combat_aim.time.time", return_value=10.197)):
                resolved = aim._resolve(self.action, 4, first)
            self.assertIs(resolved.snapshot if resolved else None, second if snapshot is second else None)

    def test_close_tap_keeps_its_separate_freshness_limit_and_wall_check(self):
        target = replace(self.target, position=(443, 220))
        control = BallControl()
        control.latest = replace(self.view, enemies=(target,))
        control.late_aim = LatestAim()
        control.last_phone_frame = frame(1, 10., ready=1_000_000_000)
        play = Mock(attack_min_interval=.32)
        play.window_controller.width = 960
        play.window_controller.cast_combat.return_value = True
        data = {"geometry_epoch": (7, 2), "shared_geometry": True, "combat_wall_fresh": True}
        action = replace(self.action, target=target.position)
        with (patch("brawl_ball_control.time.monotonic_ns", return_value=1_197_000_000),
              patch("brawl_ball_control.time.time", return_value=10.197)):
            control.perform(play, action, {**data, "projectile_walls": [(403, 205, 422, 234)]}, 10.)
            play.window_controller.cast_combat.assert_not_called()
            control.perform(play, action, data, 10.)
        self.assertTrue(play.window_controller.cast_combat.call_args.kwargs["tap"])
        self.assertEqual(control.counts["quick_shots"], 1)

    def bo_combat(self, origin=(389, 220), target=(443, 220)):
        control = BallControl()
        control.game_mode = "showdown-trio"
        profile = control.vision.catalog.get("Bo")
        enemy = Fighter(target, fraction=1.)
        control.latest = replace(self.view, own=Fighter(origin, ammo=(2, 2), profiles=(profile,)), enemies=(enemy,))
        control.last_phone_frame = frame(8, 10.4)
        play = Mock(attack_min_interval=.32)
        play.window_controller.width = 960
        play.window_controller.cast_combat.return_value = True
        play.walls_block_line_of_sight.side_effect = Play.walls_block_line_of_sight
        play.walls_block_swept_circle.side_effect = Play.walls_block_swept_circle
        return control, play, replace(self.action, target=target, ability=profile.attack)

    def test_bo_trio_holds_when_camera_moves_wall_into_quick_shot(self):
        control, play, attack = self.bo_combat()
        scan, executor, inference = LatestWallScan(), Mock(), Future()
        executor.submit.return_value = inference
        epoch = (7, 0)
        WallScanTests.read(scan, frame(7, 10.2), (0, 0), epoch, executor)
        old_wall = [(400, 178, 425, 201)]
        inference.set_result({"wall": old_wall, "bush": [(418, 195, 435, 235)]})
        objects, capture = WallScanTests.read(scan, control.last_phone_frame, (0, 22), epoch, executor)
        detector = object.__new__(Play)
        detector.wall_box_min_size = 20
        detector.wall_box_merge_iou = .25
        detector.wall_box_merge_center_distance = 35
        classes = Play.line_of_sight_map_object_classes()
        blockers = detector.map_object_boxes_for_classes(objects, classes)
        self.assertFalse(control._projectile_blocked(play, control.latest.own.position, attack.target, old_wall))
        data = {"camera_aligned_walls": True, "combat_wall_fresh": True, "wall_capture": capture}
        with patch("brawl_ball_control.time.time", return_value=10.45):
            control.perform(play, attack, {**data, "projectile_walls": blockers}, 10.4)
            play.window_controller.cast_combat.assert_not_called()
            self.assertEqual(control.spent, 0)
            self.assertEqual(control.counts["shots_held_for_wall"], 1)
            bushes_only = {"bush": objects["bush"]}
            clear_line = detector.map_object_boxes_for_classes(bushes_only, classes)
            self.assertFalse(clear_line)
            control.perform(play, attack, {**data, "projectile_walls": clear_line}, 10.4)
        self.assertTrue(play.window_controller.cast_combat.call_args.kwargs["tap"])

    def test_bo_trio_holds_when_the_release_ray_shifts_into_a_wall(self):
        control, play, attack = self.bo_combat(origin=(389, 220), target=(535, 220))
        play.adaptive_ball_movement.return_value = (0, 50)
        attack = replace(attack, move=(389, 265))
        walls = [(506, 231, 517, 255)]
        self.assertFalse(control._projectile_blocked(play, (389, 220), attack.target, walls))
        self.assertFalse(control._projectile_blocked(play, (389, 228), attack.target, walls))
        data = {"camera_aligned_walls": True, "combat_wall_fresh": True, "projectile_walls": walls}
        with patch("brawl_ball_control.time.time", return_value=10.45):
            control.perform(play, attack, data, 10.4)
        play.do_movement.assert_called_once()
        play.window_controller.cast_combat.assert_not_called()
        self.assertEqual(control.spent, 0)

    def test_bo_trio_holds_stale_arrow_but_can_place_mines_over_walls(self):
        control, play, attack = self.bo_combat()
        with patch("brawl_ball_control.time.time", return_value=10.68):
            data = {"camera_aligned_walls": True, "combat_wall_fresh": True, "wall_capture": (2, 10.05)}
            control.perform(play, attack, data, 10.4)
            play.window_controller.cast_combat.assert_not_called()
            self.assertEqual(control.counts["shots_held_for_stale_wall"], 1)
            mine = replace(attack, action="super", ability=control.latest.own.profiles[0].super)
            with patch.object(control, "send_super", return_value=True) as cast:
                control.perform(play, mine, {**data, "projectile_walls": [(400, 200, 435, 250)]}, 10.4)
                cast.assert_called_once()

    def controller(self):
        device = object.__new__(UsbController)
        device.width, device.height = 960, 540
        device.width_ratio = device.height_ratio = .5
        device.PID_ATTACK = 2
        device._input_lock = RLock()
        device._input_mode = "bot"
        device._pointers = {}
        device._aim_ticket = device._secondary_attack = device._primary_cast = None
        device.attack_down_ns = device.attack_up_ns = 0
        device.latest = lambda: frame(1, 10.)
        device.scrcpy_client = SimpleNamespace(alive=True, resolution=(960, 456), control=Mock())
        return device

    @patch("borabrawl_web.phone.time.sleep")
    def test_legacy_gesture_is_cancelled_at_the_button_if_the_target_disappears(self, _sleep):
        device = self.controller()
        ticket = device.reserve_aim(7)
        solved = SimpleNamespace(angle=20, strength=1.)
        self.assertIsNone(device.reserve_aim(7))
        self.assertIsNone(device.revalidated_attack(ticket, 0, 1, False, Mock(side_effect=(solved, None))))
        calls = [entry.args for entry in device.scrcpy_client.control.touch.call_args_list]
        self.assertEqual(calls[0][2], scrcpy.ACTION_DOWN)
        self.assertEqual(calls[-2][2], scrcpy.ACTION_MOVE)
        self.assertEqual(calls[-1][2], scrcpy.ACTION_UP)
        self.assertEqual(calls[-1][:2], calls[0][:2])
        self.assertFalse(device._pointers)

    @patch("borabrawl_web.phone.time.sleep")
    def test_aim_release_moves_to_new_angle_on_same_pointer(self, _sleep):
        device = self.controller()
        ticket = device.reserve_aim(7)
        solved = SimpleNamespace(angle=44, strength=1.)
        completion = device.revalidated_attack(ticket, 0, 1, False, lambda: solved)
        self.assertIs(completion[0], solved)
        self.assertGreaterEqual(completion[2], completion[1])
        calls = [entry.args for entry in device.scrcpy_client.control.touch.call_args_list]
        self.assertNotEqual(calls[-1][:2], calls[0][:2])
        self.assertEqual(calls[-1][:2], calls[-2][:2])
        self.assertTrue(all(call[-1] == 2 for call in calls))


class CombatTimingTests(TestCase):
    def test_collab_preserves_only_current_movement_when_detection_drops(self):
        control = BallControl()
        control.mode, control.geometry = "active", 7
        control.continue_moving_until = 10.3
        play = Mock()
        with patch("brawl_ball_control.time.time", return_value=10.2), \
                patch("brawl_ball_control.has_respawn_countdown", return_value=False) as respawn, \
                patch("brawl_ball_control.read_super_button", return_value="charging"):
            control.no_player(play, frame(1, 10.1), bridge_detection_gap=True)
            play.window_controller.release_movement.assert_not_called()
            respawn.return_value = True
            control.no_player(play, frame(2, 10.2), bridge_detection_gap=True)
        play.window_controller.release_movement.assert_called_once()
        self.assertEqual(control.continue_moving_until, 0)

    def test_only_observed_ammo_change_is_a_game_response(self):
        measure = CombatTiming()
        initial = frame(1, 10.)
        measure.frame(initial, now_ns=1_006_000_000)
        measure.inference_done(initial, now_ns=1_048_000_000)
        decision = measure.decision(initial, (2, 2), now_ns=1_055_000_000)
        measure.released(decision, "attack", 1_058_000_000, 1_126_000_000, spend_ammo=True)
        measure.observe_ammo(frame(2, 10.16, ready=1_160_000_000), (2, 2))
        self.assertNotIn("release_to_ammo_change_ms", measure.summary()["gestures"]["attack"])
        measure.observe_ammo(frame(3, 10.19, ready=1_190_000_000), (1, 1))
        result = measure.summary()
        self.assertEqual(result["stages"]["detectors_ms"]["p95"], 42)
        self.assertEqual(result["gestures"]["attack"]["ready_to_release_ms"]["p95"], 126)
        self.assertEqual(result["gestures"]["attack"]["release_to_ammo_change_ms"]["p95"], 64)
