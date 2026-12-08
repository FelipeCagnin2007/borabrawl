import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from borabrawl_web.phone import UsbController
from borabrawl_web.session import GameRun, Session
from brawl_ball import BallPlan, BrawlBallStrategy, ball_waypoint, locate_forward_ball_hint, locate_rear_ball_hint
from phone_trophies import (
    TrophyReading, _parse_signed, read_battle_statistics, read_brawler_card_power_level, read_lobby_power_level, read_lobby_trophy_total,
    read_trophy_result, result_shows_statistics,
)
from play import Play
from state_finder import (
    _phone_result_from_title, get_trophy_milestone_button, parse_portuguese_result, phone_connection_state,
)
from trophy_observer import TrophyObserver


class UsbStartupTests(unittest.TestCase):
    def test_claw_button_is_retried_on_fresh_frames_until_the_reward_opens(self):
        controller = Mock()
        run = GameRun(controller, [], threading.Event())
        run._stop.wait = Mock()
        screen = np.zeros((540, 960, 3), dtype=np.uint8)
        controller.latest.side_effect = [
            SimpleNamespace(number=number, game=screen, timestamp=42)
            for number in (1, 1, 2, 3)
        ]
        with (patch("borabrawl_web.session.time.monotonic", return_value=5),
              patch("borabrawl_web.session.time.time", return_value=42),
              patch("state_finder.is_in_phone_claw_reward", side_effect=(True, True, False)),
              patch("state_finder.get_phone_claw_release_button", return_value=(857, 431))):
            run._complete_claw_reward(5)

        self.assertEqual(controller.click.call_count, 2)
        self.assertTrue(all(tap.args == (857, 431) and tap.kwargs == {"delay": .11}
                            for tap in controller.click.call_args_list))

    def test_reward_recovery_only_resumes_after_two_fresh_lobby_frames(self):
        controller = Mock()
        controller.is_game_visible.return_value = True
        run = GameRun(controller, [], threading.Event())
        run._phase = "stopped"
        run.resume_after_reward = True
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        controller.latest.side_effect = [
            SimpleNamespace(number=index, game=frame, timestamp=stamp)
            for index, stamp in ((10, 8), (11, 10), (12, 10), (12, 10), (13, 10))
        ]
        with patch("borabrawl_web.session.time.time", return_value=10), patch(
            "state_finder.get_state", side_effect=["claw_reward", "lobby", "lobby"],
        ):
            self.assertEqual([run.has_returned_to_reward_lobby() for _ in range(5)],
                             [False, False, False, False, True])

    def test_circuit_capture_rate_counts_frames_the_engine_did_not_process(self):
        session = object.__new__(Session)
        session._capture_sample = session._capture_fps = None
        first = SimpleNamespace(game=object(), geometry=0, number=100, timestamp=10)
        second = SimpleNamespace(game=object(), geometry=0, number=155, timestamp=11)
        session.controller = Mock()
        session.controller.latest.side_effect = [first, second]
        with patch("borabrawl_web.session.time.time", side_effect=[10, 11]):
            self.assertTrue(session._sample_capture_rate(10))
            self.assertIsNone(session._capture_fps)
            self.assertTrue(session._sample_capture_rate(11))
        self.assertEqual(session._capture_fps, 55.0)

    def setUp(self):
        self.phone = object.__new__(UsbController)
        self.phone.brawl_stars_package = "com.supercell.brawlstars"
        self.phone._shell = Mock()

    def test_android_is_muted_and_verified_before_opening_game(self):
        self.phone._shell.side_effect = [
            "0", "volume is 5 in range [0..15]", "", "", "2", "volume is 0 in range [0..15]",
            "showing=false", "com.supercell.brawlstars/.GameApp", "Starting: Intent",
        ]

        self.assertTrue(self.phone.open_game())
        calls = [args for args, _ in self.phone._shell.call_args_list]
        self.assertEqual(calls[2][-2:], ("--set", "0"))
        self.assertEqual(calls[3], ("cmd", "notification", "set_dnd", "none"))
        self.assertEqual(calls[-1], ("am", "start", "-n", "com.supercell.brawlstars/.GameApp"))

    def test_audio_verification_failure_blocks_game_launch(self):
        self.phone._shell.side_effect = ["0", "volume is 5", "", "", "0", "volume is 0"]

        with self.assertRaisesRegex(RuntimeError, "silêncio total"):
            self.phone.open_game()
        self.assertFalse(any(args[0] == "am" for args, _ in self.phone._shell.call_args_list))

    def test_najia_follows_up_once_with_a_fresh_target(self):
        self.phone.width = 960
        self.phone.press = Mock(return_value=True)
        enemy = SimpleNamespace(position=(340, 250), shield=False)
        view = SimpleNamespace(own=SimpleNamespace(position=(200, 250)), enemies=[enemy])
        clear = Mock(return_value=True)
        for mode in ("showdown-trio", "bounty"):
            self.phone.configure_match_attack(mode, "najia", "candidate")
            with (self.subTest(mode=mode),
                  patch("borabrawl_web.phone.time.monotonic", return_value=10) as clock,
                  patch("borabrawl_web.phone.time.time", return_value=42)):
                self.assertTrue(self.phone.cast_combat(0, tap=True))
                self.assertFalse(self.phone.try_secondary_attack(view, 42, clear=clear))
                clock.return_value = 10.30
                self.assertFalse(self.phone.try_secondary_attack(view, 41, clear=clear))
                clear.return_value = False
                self.assertFalse(self.phone.try_secondary_attack(view, 42, clear=clear))
                clear.return_value = True
                self.assertTrue(self.phone.try_secondary_attack(view, 42, clear=clear))
                self.assertFalse(self.phone.try_secondary_attack(view, 42, clear=clear))
        self.assertEqual(self.phone.press.call_count, 4)

    def test_najia_does_not_follow_up_while_carrying_or_after_kicking(self):
        self.phone.width = 960
        self.phone.press = Mock(return_value=True)
        self.phone.configure_match_attack("brawl-ball", "najia", "candidate")
        rival = SimpleNamespace(position=(340, 250), shield=False)
        view = SimpleNamespace(own=SimpleNamespace(position=(200, 250)), enemies=[rival])
        clear = Mock(return_value=True)

        with patch("borabrawl_web.phone.time.monotonic", return_value=10) as clock, patch(
            "borabrawl_web.phone.time.time", return_value=42
        ):
            self.assertTrue(self.phone.cast_combat(0, tap=True))
            clock.return_value = 10.30
            self.assertFalse(self.phone.try_secondary_attack(view, 42, clear=clear, holding_ball=True))
            self.assertTrue(self.phone.cast_combat(0, tap=True, follow_up=False))
            clock.return_value = 10.60
            self.assertFalse(self.phone.try_secondary_attack(view, 42, clear=clear))

        self.assertEqual(self.phone.press.call_count, 2)

    def test_najia_aims_the_second_gesture_from_the_jar_with_camera_motion(self):
        self.phone.width = 960
        self.phone.press = Mock(return_value=True)
        self.phone._combat_points = Mock(return_value=((250, 150), (290, 180)))
        self.phone.swipe = Mock(return_value=True)
        self.phone.PID_ATTACK = 2
        self.phone.configure_match_attack("brawl-ball", "najia", "candidate")
        rival = SimpleNamespace(position=(425, 300), shield=False, velocity=(0, 0))
        view = SimpleNamespace(own=SimpleNamespace(position=(198, 250)), enemies=[rival])
        camera = (20, 4)
        clear = Mock(return_value=True)

        with (patch("borabrawl_web.phone.time.monotonic", return_value=10) as clock,
              patch("borabrawl_web.phone.time.time", return_value=42)):
            self.assertTrue(self.phone.cast_combat(0, tap=True, follow_up_origin=(200, 250), camera=(8, 4)))
            clock.return_value = 10.30
            clear.side_effect = (True, False)
            self.assertIsNone(self.phone.try_secondary_attack(view, 42, clear=clear, camera=camera))
            self.phone.swipe.assert_not_called()
            clear.side_effect = None
            self.assertEqual(self.phone.try_secondary_attack(view, 42, clear=clear, camera=camera), rival.position)
            self.assertIsNone(self.phone.try_secondary_attack(view, 42, clear=clear, camera=camera))

        launch, jar = clear.call_args_list[-2].args
        self.assertEqual(launch, (212, 250))
        self.assertAlmostEqual(jar[0], 281.81, places=1)
        self.assertEqual(clear.call_args.args[0], jar)
        self.assertEqual(clear.call_args.args[1], rival.position)
        angle = self.phone._combat_points.call_args.args[0]
        self.assertGreater(angle, 18)
        self.assertLess(angle, 22)
        self.phone.press.assert_called_once_with("attack")
        self.phone.swipe.assert_called_once()

        with (patch("borabrawl_web.phone.time.monotonic", side_effect=(12, 12.30)),
              patch("borabrawl_web.phone.time.time", return_value=44)):
            rival.velocity = 0, 60
            self.phone.cast_combat(0, tap=True, follow_up_origin=(200, 250), camera=(8, 4))
            lead = self.phone.try_secondary_attack(view, 44, clear=clear, camera=camera)
        self.assertEqual(lead[0], rival.position[0])
        self.assertGreater(lead[1], rival.position[1] + 15)

    def test_najia_prefers_a_reachable_wounded_target_in_bounty(self):
        from brawl_ball_vision import Fighter
        from phone_secondary_attack import aimed_secondary_target, secondary_attack_timing

        origin = (300, 220)
        shielded = Fighter((325, 220), shield=True)
        healthy = Fighter((375, 220), fraction=.95)
        wounded = Fighter((404, 230), fraction=.28)
        remote = Fighter((466, 245), fraction=.15)
        closing = Fighter((366, 265), fraction=.12, velocity=(0, 185))
        enemies = (shielded, healthy, wounded, remote, closing)
        timing = secondary_attack_timing("bounty", "najia")
        open_lane = lambda _, point: point[1] < 275
        self.assertEqual(aimed_secondary_target(origin, enemies, timing, 32, open_lane, gesture_time=.085),
                         wounded.position)
        self.assertEqual(aimed_secondary_target(origin, enemies, timing, 32,
                                               lambda _, point: point == healthy.position, gesture_time=.085),
                         healthy.position)

    def test_najia_does_not_lead_a_moving_target_through_a_wall(self):
        from brawl_ball_vision import Fighter
        from phone_secondary_attack import aimed_secondary_target, secondary_attack_timing

        origin = (300, 220)
        rival = Fighter((410, 220), fraction=.20, velocity=(0, 150))
        timing = secondary_attack_timing("bounty", "najia")
        clear = lambda *_: True
        in_open = aimed_secondary_target(origin, (rival,), timing, 32, clear, gesture_time=.085)
        self.assertGreater(in_open[1], rival.position[1] + 30)
        self.assertEqual(aimed_secondary_target(origin, (rival,), timing, 32, clear, gesture_time=.085,
                                               walk=lambda *_: False), rival.position)

    def test_stop_closes_the_configured_game(self):
        self.phone.usb_state = Mock(return_value="device")
        self.phone._shell.side_effect = ["", ""]

        self.phone.close_game()
        self.phone._shell.assert_any_call("am", "force-stop", "com.supercell.brawlstars", timeout=5)
        self.phone._shell.assert_any_call("pidof", "com.supercell.brawlstars")

    def test_super_uses_button_position_on_usb_display(self):
        self.phone.width_ratio = self.phone.height_ratio = 0.5
        self.phone.click = Mock()

        self.phone.press("super")

        self.phone.click.assert_called_once_with(666.0, 391.0, 0.02, touch_up=True, touch_down=True)

    def test_auto_attack_uses_button_position_on_usb_display(self):
        self.phone.width_ratio = self.phone.height_ratio = 0.5
        self.phone.click = Mock()

        self.phone.press("attack")

        self.phone.click.assert_called_once_with(799.0, 328.0, 0.02, touch_up=True, touch_down=True)

    def test_distance_aim_waits_before_releasing_the_attack(self):
        self.phone.width = 960
        self.phone.width_ratio = self.phone.height_ratio = 0.5
        self.phone.PID_ATTACK = 2
        self.phone._secondary_attack = None
        self.phone.swipe = Mock(return_value=True)

        for precise, expected in ((False, 0.015), (True, 0.09)):
            with self.subTest(precise=precise):
                self.assertTrue(self.phone.cast_combat(30, strength=0.6, settle_aim=precise))
                self.assertEqual(self.phone.swipe.call_args.kwargs["hold"], expected)
                self.assertTrue(self.phone.swipe.call_args.kwargs["release"])

    def test_proceed_reports_success_only_when_the_lobby_press_is_sent(self):
        self.phone.width_ratio = self.phone.height_ratio = 0.5
        self.phone.click = Mock(side_effect=[False, True])

        self.assertFalse(self.phone.press("proceed"))
        self.assertTrue(self.phone.press("proceed"))

    def test_lobby_power_is_preserved_until_the_brawler_is_reselected(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        self.phone.latest = Mock(return_value=None)
        self.phone.brawler_power_level = None
        with (patch("state_finder.is_in_lobby", return_value=True),
              patch("phone_trophies.read_lobby_trophy_total", return_value=85),
              patch("phone_trophies.read_lobby_power_level", side_effect=[3, 7]) as power):
            self.assertEqual(self.phone.read_lobby_trophies(frame), 85)
            self.assertEqual(self.phone.read_lobby_trophies(frame), 85)
            self.assertEqual(self.phone.brawler_power_level, 3)
            power.assert_called_once()
            self.phone.brawler_power_level = None
            self.phone.read_lobby_trophies(frame)
            self.assertEqual(self.phone.brawler_power_level, 7)


class SharedControlTests(unittest.TestCase):
    def test_other_device_dialog_waits_without_retrying_and_clears_after_lobby(self):
        controller = Mock()
        run = GameRun(controller, [], threading.Event())
        run.lobby_recovery = Mock()
        self.assertTrue(run.recover_game_connection("phone_session_conflict", pending_until=125))
        self.assertIn("Outro dispositivo", run.gameplay["notice"])
        self.assertTrue(run.recover_game_connection("phone_session_conflict", local_retry=True))
        controller.click.assert_not_called()
        controller.restart_brawl_stars.assert_not_called()
        self.assertFalse(run.recover_game_connection("lobby"))
        self.assertEqual(run.gameplay["notice"], "")

    def test_inactivity_can_reload_once_without_closing_the_pending_attempt(self):
        controller = Mock()
        controller.screenshot.return_value = np.zeros((540, 960, 3), dtype=np.uint8)
        run = GameRun(controller, [], threading.Event())
        run.lobby_recovery = Mock()
        with (patch("borabrawl_web.session.time.monotonic", return_value=100) as clock,
              patch("state_finder.get_phone_inactivity_reload_button", return_value=(480, 483))):
            self.assertTrue(run.recover_game_connection("phone_inactive", pending_until=125))
            clock.return_value = 104
            run.recover_game_connection("phone_inactive", pending_until=125)
            controller.click.assert_not_called()
            clock.return_value = 105
            run.recover_game_connection("phone_inactive", pending_until=125)
            controller.click.assert_called_once_with(480, 483)
            self.assertFalse(run.inactive_reward_ready(116))
            self.assertTrue(run.inactive_reward_ready(117))
            clock.return_value = 121
            run.recover_game_connection("phone_inactive", pending_until=125)
            controller.click.assert_called_once()
            controller.restart_brawl_stars.assert_not_called()
            run.confirm_game_connection()
            self.assertFalse(run.inactive_reward_ready(126))

    def test_connection_recovery_preserves_the_active_attempt_and_backs_off(self):
        controller = Mock()
        controller.screenshot.return_value = np.zeros((540, 960, 3), dtype=np.uint8)
        run = GameRun(controller, [], threading.Event())
        run.mark_running()
        with (patch("borabrawl_web.session.time.monotonic", return_value=100) as clock,
              patch("state_finder.get_phone_login_retry_button", return_value=(475, 485))):
            self.assertTrue(run.recover_game_connection("phone_connecting", pending_until=325))
            clock.return_value = 324
            self.assertTrue(run.recover_game_connection("phone_connecting", pending_until=325))
            controller.restart_brawl_stars.assert_not_called()
            clock.return_value = 325
            self.assertTrue(run.recover_game_connection("phone_connecting", pending_until=325))
            controller.restart_brawl_stars.assert_called_once()

            clock.return_value = 339
            self.assertTrue(run.recover_game_connection("phone_login_error"))
            controller.click.assert_not_called()
            clock.return_value = 340
            self.assertTrue(run.recover_game_connection("phone_login_error"))
            controller.click.assert_called_once_with(475, 485)
            run.arm_battery_finish()
            clock.return_value = 400
            run.recover_game_connection("phone_login_error")
            controller.click.assert_called_once()
            self.assertFalse(run.recover_game_connection("lobby"))
            self.assertEqual(run.gameplay["notice"], "")

    def test_manual_input_is_enabled_after_pause_acknowledgment(self):
        controller = Mock()
        present = threading.Event()
        present.set()
        run = GameRun(controller, [], present)

        run.mark_running()
        run.pause()
        self.assertEqual(run.phase, "pausing")
        controller.set_input_mode.assert_called_with("blocked")
        self.assertTrue(run.should_pause())

        run.mark_paused()
        self.assertEqual(run.phase, "paused")
        controller.set_input_mode.assert_called_with("manual")

        run.resume()
        controller.set_input_mode.assert_called_with("bot")
        run.request_stop()
        self.assertTrue(run.should_stop())
        run.mark_paused()
        controller.set_input_mode.assert_called_with("blocked")


class PhoneResultTests(unittest.TestCase):
    def test_other_device_dialog_requires_the_conflict_text_and_reload_button(self):
        screen = np.zeros((456, 960, 3), dtype=np.uint8)
        screen[276:426, 271:677] = 43
        screen[399:417, 432:519] = 225
        from state_finder import is_phone_session_conflict

        with (patch("state_finder._phone_text_cache", {}),
              patch("state_finder.extract_text_strings",
                    side_effect=(["Conexão perdida"], ["Outro dispositivo está conectado a esse", "jogo."],
                                 ["Recarregar"]))):
            self.assertTrue(is_phone_session_conflict(screen))
        with (patch("state_finder._phone_text_cache", {}),
              patch("state_finder.extract_text_strings",
                    side_effect=(["Conexão perdida"], ["A conexão com o servidor caiu."]))):
            self.assertFalse(is_phone_session_conflict(screen))

    def test_phone_connection_screens_require_both_layout_and_text(self):
        screen = np.zeros((456, 960, 3), dtype=np.uint8)
        with (patch("state_finder._phone_text_cache", {}), patch("state_finder.extract_text_strings") as read):
            read.return_value = ["Conectando", "sezma"]
            self.assertIsNone(phone_connection_state(screen))
            read.assert_not_called()
            screen[411:430, 377:581] = (40, 129, 217)
            screen[368:388, 359:565] = 240
            self.assertEqual(phone_connection_state(screen), "phone_connecting")

            screen[:] = 0
            screen[288:433, 265:675] = 36
            read.side_effect = (["Falha no login"], ["Tentar novamente"])
            self.assertEqual(phone_connection_state(screen), "phone_login_error")

    def test_lobby_trophy_mask_excludes_the_icon_and_its_white_glint(self):
        for icon_color in ((229, 155, 50), (240, 240, 240)):
            with self.subTest(icon_color=icon_color):
                frame = np.zeros((456, 960, 3), dtype=np.uint8)
                frame[69:81, 489:505] = icon_color
                frame[70:73, 507:510] = (240, 240, 240)
                frame[70:82, 517:524] = (240, 240, 240)
                with patch("phone_trophies._recognize_mask", return_value="4") as ocr:
                    self.assertEqual(read_lobby_trophy_total(frame), 4)
                    mask = ocr.call_args.args[0]
                    self.assertEqual(cv2.countNonZero(mask), 12 * 7)

    def test_prestige_trophy_mask_keeps_three_digits_separate_from_power(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        frame[69:81, 454:470] = (229, 155, 50)
        for x in (476, 486, 496, 530):
            frame[70:82, x:x + 7] = 240
        with patch("phone_trophies._recognize_mask", return_value="456") as ocr:
            self.assertEqual(read_lobby_trophy_total(frame), 456)
            self.assertEqual(cv2.countNonZero(ocr.call_args.args[0]), 3 * 12 * 7)

    def test_fourth_place_uses_the_signed_result_fallback(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        with (patch("phone_trophies._read_trophy_bar_total", return_value=445),
              patch("phone_trophies._read_number", return_value=""),
              patch("phone_trophies._read_dark_digits", return_value="-9")):
            self.assertEqual(read_trophy_result(frame, "trio_showdown_3"), TrophyReading(445, -9))

    def test_power_reader_follows_the_badge_instead_of_its_fixed_old_position(self):
        for center in (533, 565):
            frame = np.zeros((456, 960, 3), dtype=np.uint8)
            cv2.ellipse(frame, (center, 73), (15, 16), 0, 0, 360, (213, 21, 157), -1)
            frame[69:76, center - 3:center + 3] = 240
            with patch("phone_trophies._read_number", return_value="9") as ocr:
                self.assertEqual(read_lobby_power_level(frame), 9)
                self.assertGreater(np.count_nonzero(ocr.call_args.args[0] == 240), 0)

    def test_power_reader_looks_below_the_max_level_badge_flame(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        cv2.ellipse(frame, (531, 75), (17, 15), 0, 0, 360, (213, 21, 157), -1)
        cv2.rectangle(frame, (528, 48), (535, 65), (213, 21, 157), -1)
        frame[71:80, 526:529] = 240
        frame[71:80, 533:536] = 240

        with patch("phone_trophies._read_number", return_value="11") as ocr:
            self.assertEqual(read_lobby_power_level(frame), 11)
            self.assertEqual(np.count_nonzero(np.all(ocr.call_args.args[0] == 240, axis=2)), 54)

    def test_power_reader_uses_the_high_contrast_card_badge(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        with patch("phone_trophies._recognize_mask", return_value="7") as ocr:
            self.assertIsNone(read_brawler_card_power_level(frame))
            ocr.assert_not_called()
            cv2.circle(frame, (746, 204), 18, (213, 21, 157), -1)
            frame[195:200, 740:753] = 241
            self.assertEqual(read_brawler_card_power_level(frame), 7)
            self.assertEqual(ocr.call_args.kwargs, {"dark_text": True, "horizontal_scale": 4})

    def test_card_power_bar_can_confirm_a_level_without_reading_the_digit(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        cv2.circle(frame, (746, 204), 18, (213, 21, 157), -1)
        for index in range(7):
            left = 770 + round(index * 169 / 11)
            frame[212:220, left + 1:left + 14] = (235, 27, 206)
        with patch("phone_trophies._recognize_mask", return_value="") as ocr:
            level = read_brawler_card_power_level(frame)
            self.assertIs(type(level), int)
            self.assertEqual(level, 7)
            ocr.assert_not_called()
            frame[212:220, 832:845] = 0
            self.assertIsNone(read_brawler_card_power_level(frame))
            ocr.assert_called_once()

    def test_statistics_button_is_distinguished_from_the_trophy_page(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        frame[11:39, 796:875] = (41, 120, 242)
        self.assertFalse(result_shows_statistics(frame))
        frame[17:25, 808:868] = (240, 240, 240)
        self.assertTrue(result_shows_statistics(frame))

    def test_trio_statistics_are_read_from_the_confirmed_player_card(self):
        frame = np.full((456, 960, 3), (41, 120, 242), dtype=np.uint8)
        frame[10:43, 693:782] = (25, 25, 25)
        frame[16:29, 709:761] = 240
        self.assertFalse(result_shows_statistics(frame))
        frame[270:326, 442:568] = (21, 47, 80)
        frame[274:285, 446:490] = 240
        frame[340:347, 477:492] = 240
        frame[347:350, 479:490] = 240
        frame[350:353, 482:487] = 240
        texts = ([{"text": "Test Player", "confidence": 0.9}], [{"text": "38298", "confidence": 0.95}])
        with (patch("phone_trophies.extract_all_text_boxes", side_effect=texts),
              patch("phone_trophies._read_number", side_effect=("2", "3")),
              patch("phone_trophies._recognize_mask", return_value="38298")):
            self.assertEqual(read_battle_statistics(frame, "testplayer"),
                             {"eliminations": 2, "deaths": 3, "healing": 38298})

    @patch("state_finder.extract_text_strings")
    def test_milestone_requires_a_matching_title_and_continue_button(self, ocr):
        screen = np.zeros((540, 960, 3), dtype=np.uint8)
        screen[8:60, 130:333] = (245, 245, 245)
        screen[17:73, 63:124] = (25, 170, 250)
        screen[465:519, 807:951] = (25, 215, 65)

        ocr.side_effect = [["TROFÉUS"], ["VAMOS LÁ"], ["TROFÉUS"], ["SAIR"]]

        self.assertEqual(get_trophy_milestone_button(screen), (879, 492))
        self.assertIsNone(get_trophy_milestone_button(screen))

    def test_portuguese_title_accounts_for_ocr_punctuation(self):
        self.assertEqual(parse_portuguese_result(["Classificação: 3!"]), "trio_showdown_2")
        self.assertEqual(parse_portuguese_result(["classificacaoz3!"]), "trio_showdown_2")
        self.assertEqual(parse_portuguese_result(["classificacao33!"]), "trio_showdown_2")
        self.assertEqual(parse_portuguese_result(["classificacao331"]), "trio_showdown_2")
        self.assertEqual(parse_portuguese_result(["classificacao: 3l"]), "trio_showdown_2")
        self.assertEqual(parse_portuguese_result(["classificacao41!"]), "trio_showdown_3")
        self.assertFalse(parse_portuguese_result(["Classificação: 1!"]))
        self.assertEqual(parse_portuguese_result(["Sua equipe é a número 1!"]), "trio_showdown_0")
        self.assertEqual(parse_portuguese_result(["sua equipeea numero 1!"]), "trio_showdown_0")
        self.assertFalse(parse_portuguese_result(["sua equipe ea numero 14"]))
        self.assertEqual(parse_portuguese_result(["VITÓRIA!"]), "victory")
        self.assertEqual(parse_portuguese_result(["vitoriai"]), "victory")
        self.assertEqual(parse_portuguese_result(["vitorial"]), "victory")
        self.assertEqual(parse_portuguese_result(["Derrota"]), "defeat")
        self.assertFalse(parse_portuguese_result(["Equipes restantes: 4"]))

    @patch("state_finder._result_ocr_cache", None)
    @patch("state_finder.extract_text_strings", return_value=["DERROTA"])
    def test_orange_defeat_title_is_read_on_phone(self, _):
        screen = np.zeros((540, 960, 3), dtype=np.uint8)
        screen[12:60, 60:245] = (25, 140, 245)
        screen[489:519, 804:936] = (250, 105, 30)

        self.assertEqual(_phone_result_from_title(screen), "defeat")

    @patch("state_finder._result_ocr_cache", None)
    @patch("state_finder.extract_text_strings",
           side_effect=(["sua equipec", "a numero ]l"], ["sua equipeea numerozl"], ["Sua equipe é a número 1!"]))
    def test_first_place_is_read_after_removing_color_from_the_headline(self, ocr):
        screen = np.zeros((540, 960, 3), dtype=np.uint8)
        screen[12:60, 60:410] = (225, 225, 225)
        screen[489:519, 804:936] = (250, 105, 30)

        self.assertEqual(_phone_result_from_title(screen), "trio_showdown_0")
        self.assertEqual(ocr.call_args.args[0].ndim, 2)

    @patch("state_finder._result_ocr_cache", None)
    @patch("state_finder.extract_text_strings", side_effect=(["Classificação: 2"], ["Classificação: 3"]))
    def test_result_cache_requires_the_rank_area_to_match(self, _):
        second = np.zeros((540, 960, 3), dtype=np.uint8)
        second[12:60, 60:245] = 225
        second[489:519, 804:936] = (250, 105, 30)
        third = second.copy()
        third[12:37, 340:352] = 225

        self.assertEqual(_phone_result_from_title(second), "trio_showdown_1")
        self.assertEqual(_phone_result_from_title(third), "trio_showdown_2")

    @patch.object(TrophyObserver, "save_history")
    @patch.object(TrophyObserver, "send_results_to_api")
    def test_phone_result_reconciles_wrong_start_and_records_signed_loss(self, *_):
        observer = TrophyObserver()
        observer.current_trophies = 185
        playstyle = {"name": "Brawl Ball", "gamemodes": ["brawlball"], "brawlers": ["all"]}

        observer.add_trophies("defeat", "shelly", playstyle, reading=TrophyReading(412, _parse_signed("-3")))

        self.assertEqual(observer.current_trophies, 412)
        self.assertEqual(observer.last_match_record["started_trophies"], 415)
        self.assertEqual(observer.last_match_record["trophy_delta"], -3)
        self.assertEqual(observer.session_losses, 1)

    @patch.object(TrophyObserver, "save_history")
    @patch.object(TrophyObserver, "send_results_to_api")
    def test_first_place_does_not_accept_a_negative_ocr_delta(self, *_):
        observer = TrophyObserver()
        observer.current_trophies = 33
        playstyle = {"name": "Showdown Trio", "gamemodes": ["showdown"], "brawlers": ["all"]}

        observer.add_trophies("trio_showdown_0", "shelly", playstyle, reading=TrophyReading(None, -6))

        self.assertEqual(observer.last_match_record["result"], "1st")
        self.assertFalse(observer.last_match_record["trophies_observed"])
        self.assertGreaterEqual(observer.last_match_record["trophy_delta"], 0)

    @patch.object(TrophyObserver, "save_history")
    @patch.object(TrophyObserver, "send_results_to_api")
    def test_observed_loss_accounts_for_milestone_animation(self, *_):
        observer = TrophyObserver()
        observer.current_trophies = 520
        observer.last_screen_trophies = ("shelly", 520)
        playstyle = {"name": "Brawl Ball", "gamemodes": ["brawlball"], "brawlers": ["all"]}

        observer.add_trophies("defeat", "shelly", playstyle, reading=TrophyReading(519, -2))

        self.assertEqual(observer.current_trophies, 518)
        self.assertEqual(observer.last_match_record["trophy_delta"], -2)

    @patch.object(TrophyObserver, "save_history")
    @patch.object(TrophyObserver, "send_results_to_api")
    def test_confirmed_total_and_visible_loss_reconcile_a_misread_digit(self, *_):
        playstyle = {"name": "Brawl Ball", "gamemodes": ["brawlball"], "brawlers": ["all"]}
        for shown in (591, None):
            with self.subTest(shown=shown):
                observer = TrophyObserver()
                observer.current_trophies = 599
                observer.last_screen_trophies = ("shelly", 599)

                observer.add_trophies("defeat", "shelly", playstyle, reading=TrophyReading(shown, -2))

                self.assertEqual(observer.current_trophies, 597)
                self.assertEqual(observer.last_match_record["started_trophies"], 599)

    @patch.object(TrophyObserver, "save_history")
    @patch.object(TrophyObserver, "send_results_to_api")
    def test_rejects_partial_bar_that_would_drop_hundreds_in_one_match(self, *_):
        playstyle = {"name": "Brawl Ball", "gamemodes": ["brawlball"], "brawlers": ["all"]}
        for delta in (-3, None):
            with self.subTest(delta=delta):
                observer = TrophyObserver()
                observer.current_trophies = 774
                observer.last_screen_trophies = ("shelly", 774)

                observer.add_trophies("defeat", "shelly", playstyle, reading=TrophyReading(1, delta))

                self.assertEqual(observer.current_trophies, 771)
                self.assertEqual(observer.last_match_record["started_trophies"], 774)


class BallStrategyTests(unittest.TestCase):
    def setUp(self):
        self.strategy = BrawlBallStrategy()
        self.frame = np.zeros((456, 960, 3), dtype=np.uint8)

    @patch("brawl_ball.locate_away_goal", return_value=None)
    @patch("brawl_ball.locate_ball", return_value=(475, 239))
    @patch("brawl_ball.shows_own_possession", return_value=True)
    def test_carrier_exits_own_goal_through_confirmed_blue_posts(self, *_):
        grass, blue = cv2.cvtColor(np.uint8([[[66, 150, 155], [110, 185, 175]]]), cv2.COLOR_HSV2RGB)[0]
        self.frame[:] = grass
        self.frame[198:205, 320:640] = blue
        self.frame[205:285, 320:337] = blue
        self.frame[205:285, 623:640] = blue
        plan = self.strategy.decide(self.frame, (475, 245), [], [], lambda *_: True, 1.)
        self.assertTrue(plan.holding)
        self.assertEqual(plan.label, "Saindo pela abertura do próprio gol com a bola")
        self.assertLess(plan.target[1], 198)

    @patch("brawl_ball.read_own_health", return_value=1.0)
    @patch("brawl_ball.locate_ball", return_value=(480, 230))
    def test_support_occupies_the_other_lane_when_a_teammate_covers_nearby(self, *_):
        plan = self.strategy.decide(self.frame, (445, 298), [(398, 251), (510, 303)], [(480, 232)],
                                    lambda *_: True, 1.0)
        self.assertEqual(plan.objective, "support")
        self.assertGreater(plan.target[0], 480)

    @patch("brawl_ball.locate_ball", return_value=(460, 218))
    def test_enemy_with_ball_moves_defender_toward_own_goal(self, _):
        plan = self.strategy.decide(self.frame, (475, 205), [], [(450, 225)], lambda *_: True, 1.0)

        self.assertEqual(plan.label, "Cobrindo o gol")
        self.assertGreater(plan.target[1], 218)
        self.assertFalse(plan.kick)

    @patch("brawl_ball.locate_away_goal", return_value=(480, 115))
    @patch("brawl_ball.locate_ball", return_value=(480, 244))
    def test_goal_shot_requires_repeated_possession_and_clear_lane(self, *_):
        args = self.frame, (480, 250), [], [(570, 212)], lambda *_: True

        self.assertFalse(self.strategy.decide(*args, 1.0).kick)
        plan = self.strategy.decide(*args, 1.2)

        self.assertTrue(plan.kick)
        self.assertEqual(plan.target, (480, 115))

    @patch("brawl_ball.locate_away_goal", return_value=(480, 115))
    @patch("brawl_ball.shows_own_possession", return_value=False)
    @patch("brawl_ball.locate_ball", return_value=(480, 244))
    def test_overlapping_rival_prevents_false_possession_from_the_nearby_ball(self, *_):
        args = self.frame, (480, 250), [], [], lambda *_: True
        with (patch("brawl_ball_vision.read_enemy_super", return_value="unready"),
              patch("brawl_ball_vision.read_fighter_hud", return_value=SimpleNamespace(health=.75))):
            self.strategy.decide(*args, 1.0)
            plan = self.strategy.decide(*args, 1.2)
        self.assertFalse(plan.holding)
        self.assertFalse(plan.kick)

    @patch("brawl_ball.shows_own_possession", return_value=False)
    @patch("brawl_ball.locate_ball", side_effect=((298, 68), (372, 226), (372, 226)))
    def test_muzzle_flash_does_not_override_the_observed_faraway_ball(self, *_):
        args = self.frame, (372, 236), [], [(298, 68)], lambda *_: True
        self.strategy.decide(*args, 1.0)
        self.strategy.decide(*args, 1.1, recent_shot=True)
        plan = self.strategy.decide(*args, 1.2, recent_shot=True)
        self.assertTrue(plan is None or not plan.holding)
        self.assertEqual(self.strategy._last_ball, (298, 68))

    @patch("brawl_ball.locate_away_goal", return_value=(480, 115))
    @patch("brawl_ball.shows_own_possession", return_value=True)
    @patch("brawl_ball.locate_ball", return_value=(510, 245))
    def test_hud_and_visible_ball_allow_a_first_frame_shot(self, *_):
        result = self.strategy.decide(self.frame, (480, 250), [], [], lambda *_: True, 1.0)

        self.assertTrue(result.kick)
        self.assertEqual(result.target, (480, 115))

    def test_goal_shot_uses_the_visible_opening_beyond_the_defender(self):
        player = (626.5, 226.0)
        defenders = [(532, 173), (508, 159), (480, 77)]
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(479.5, 148, 209))):
            plan = self.strategy.decide(self.frame, player, [], defenders, lambda *_: True, 1.0)
        self.assertEqual(plan.objective, "goal")
        self.assertAlmostEqual(plan.target[0], 561.5)
        self.assertEqual(plan.target[1], 148)

    def test_cross_goal_shot_uses_an_intermediate_lane_when_goal_aims_are_blocked(self):
        player = (370, 224)
        goal = (480, 110, 218)

        def wide_lane(_, target):
            return 498 <= target[0] <= 504

        def clear(origin, target):
            return target[1] > goal[1] or wide_lane(origin, target)

        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=goal)):
            plan = self.strategy.decide(self.frame, player, [], [], clear, 4, wide_shot_clear=wide_lane)
        self.assertTrue(plan.kick)
        self.assertEqual(plan.target, (500.5, 110))

    @patch("brawl_ball.read_own_health", return_value=0.50)
    @patch("brawl_ball.locate_ball", return_value=(480, 282))
    def test_recovering_brawler_picks_up_nearby_loose_ball_with_a_clear_lane(self, *_):
        safe = self.strategy.decide(self.frame, (475, 250), [], [(650, 180)], lambda *_: True, 1.0)
        contested = self.strategy.decide(self.frame, (475, 250), [], [(505, 285)], lambda *_: True, 1.2)

        self.assertEqual(safe.target, (480, 282))
        self.assertEqual(safe.objective, "collect")
        self.assertEqual(contested.objective, "defend")

    @patch("brawl_ball.read_own_health", return_value=0.50)
    @patch("brawl_ball.locate_ball", return_value=(480, 255))
    def test_last_defender_intercepts_carrier_before_retreating_to_heal(self, *_):
        defender = (480, 310)
        enemies = [(485, 257)]
        alone = self.strategy.decide(self.frame, defender, [], enemies, lambda *_: True, 1.0)
        backed_up = self.strategy.decide(self.frame, defender, [(535, 304)], enemies, lambda *_: True, 1.2)

        self.assertEqual(alone.objective, "defend")
        self.assertTrue(alone.defensive)
        self.assertEqual(backed_up.objective, "recover")

    @patch("brawl_ball.read_own_health", return_value=1.0)
    @patch("brawl_ball.locate_ball", return_value=(480, 218))
    def test_advances_on_visible_carrier_upfield_when_an_ally_already_covers(self, *_):
        own = (444, 321)
        rival = (477, 222)
        teammate = (510, 278)
        plan = self.strategy.decide(self.frame, own, [teammate], [rival], lambda *_: True, 1.0)

        self.assertEqual(plan.objective, "support")
        self.assertEqual(plan.carrier, rival)
        self.assertLess(plan.target[1], own[1])

    @patch("brawl_ball.locate_away_goal", return_value=(480, 115))
    @patch("brawl_ball.shows_own_possession", return_value=True)
    @patch("brawl_ball.locate_ball", return_value=None)
    def test_possession_glow_allows_shot_when_ball_is_hidden_by_brawler(self, *_):
        args = self.frame, (480, 250), [], [], lambda *_: True

        self.assertEqual(self.strategy.decide(*args, 1.0).label, "Confirmando posse")
        self.assertEqual(self.strategy.decide(*args, 1.2).label, "Chute ao gol")

    @patch("brawl_ball.locate_ball", side_effect=[(480, 247), None, None])
    def test_brief_ball_detection_gap_keeps_target_without_granting_possession(self, _):
        args = self.frame, (480, 258), [], [], lambda *_: True

        self.assertEqual(self.strategy.decide(*args, 1.0).label, "Confirmando posse")
        self.assertEqual(self.strategy.decide(*args, 1.2).label, "Buscando a bola")
        self.assertIsNone(self.strategy.decide(*args, 1.5))

    @patch("brawl_ball.locate_away_goal", return_value=None)
    @patch("brawl_ball.shows_own_possession", return_value=True)
    def test_relief_pass_prefers_open_ally_outside_enemy_reach(self, *_):
        args = self.frame, (480, 250), [(615, 266)], [(443, 211)], lambda *_: True
        self.strategy.decide(*args, 1.0)
        plan = self.strategy.decide(*args, 1.2)

        self.assertEqual(plan.label, "Passe para aliado")
        self.assertEqual(plan.target, (615, 266))
        blocked = self.strategy.decide(
            self.frame, (480, 250), [(615, 266)], [(443, 211), (580, 253)], lambda *_: True, 1.3,
        )
        self.assertEqual(blocked.label, "Aliviando pela lateral")
        self.assertNotEqual(blocked.target, plan.target)

    @patch("brawl_ball.locate_ball", return_value=(475, 186))
    @patch("brawl_ball.read_own_health", side_effect=[0.48, 0.65, 0.87])
    def test_recovery_stops_attacking_until_health_has_returned(self, *_):
        args = self.frame, (480, 247), [(590, 291)], [(475, 165)], lambda *_: True

        first = self.strategy.decide(*args, 1.0)
        self.assertEqual(first.label, "Recuando para curar")
        self.assertTrue(first.suppress_combat)
        self.assertGreater(first.target[1], 247)
        self.assertTrue(self.strategy.decide(*args, 1.2).suppress_combat)
        self.assertEqual(self.strategy.decide(*args, 1.4).label, "Cobrindo o gol")

    @patch("brawl_ball.locate_ball", return_value=(475, 312))
    @patch("brawl_ball.read_own_health", return_value=0.40)
    def test_enemy_carrier_near_own_goal_overrides_recovery(self, *_):
        plan = self.strategy.decide(self.frame, (480, 253), [], [(475, 316)], lambda *_: True, 1.0)

        self.assertEqual(plan.label, "Cobrindo o gol")
        self.assertTrue(plan.defensive)
        self.assertFalse(plan.suppress_combat)
        self.assertGreater(plan.target[1], 312)

    @patch("brawl_ball.locate_ball", return_value=(480, 190))
    @patch("brawl_ball.read_own_health", return_value=1.0)
    def test_two_exposed_opponents_deter_an_unsupported_first_touch(self, *_):
        plan = self.strategy.decide(
            self.frame, (480, 250), [], [(407, 183), (554, 181)], lambda *_: True, 1.0,
        )

        self.assertTrue(plan.defensive)
        self.assertGreater(plan.target[1], 250)

    @patch("brawl_ball.locate_ball", return_value=(498, 157))
    def test_thrower_attacks_from_cover_instead_of_chasing_the_ball(self, _):
        player, enemy = (480, 250), (540, 144)
        plan = self.strategy.decide(
            self.frame, player, [(442, 282)], [enemy],
            lambda start, end: (start, end) != (player, enemy),
            1.0, attacks_over_walls=True,
        )

        self.assertEqual(plan.label, "Arremessando por cima da parede")
        self.assertEqual(plan.target, player)
        self.assertFalse(plan.suppress_combat)

    def test_barley_uses_native_ground_targeting_for_regular_attacks(self):
        play = object.__new__(Play)
        play.brawl_ball = self.strategy
        play.window_controller = Mock()
        play._combat_target = {"pos": (550, 170), "player_pos": (480, 230), "brawler": "barley"}

        play.attack()

        play.window_controller.aim_attack_angle.assert_not_called()
        play.window_controller.press.assert_called_once_with("attack", touch_up=True, touch_down=True)

    @patch("brawl_ball.locate_forward_ball_hint", return_value=(430, 48))
    @patch("brawl_ball.locate_ball", return_value=None)
    def test_follows_offscreen_ball_only_without_nearby_threat(self, *_):
        args = self.frame, (480, 290), []
        plan = self.strategy.decide(*args, [], lambda *_: True, 1.0)

        self.assertEqual(plan.label, "Voltando à jogada")
        self.assertEqual(plan.target, (430, 48))
        self.assertIsNone(self.strategy.decide(*args, [(479, 245)], lambda *_: True, 1.2))

    def test_offscreen_ball_hint_recognizes_each_possession_color(self):
        for rim in ((225, 44, 61), (26, 127, 232), (245, 245, 245)):
            with self.subTest(rim=rim):
                frame = np.zeros((456, 960, 3), dtype=np.uint8)
                cv2.rectangle(frame, (570, 34), (599, 62), (170, 106, 37), -1)
                self.assertIsNone(locate_forward_ball_hint(frame))
                cv2.circle(frame, (474, 47), 21, rim, -1)
                cv2.circle(frame, (474, 47), 18, (32, 23, 20), -1)
                cv2.circle(frame, (474, 47), 15, (170, 106, 37), -1)
                self.assertEqual(locate_forward_ball_hint(frame), (474, 47))
                self.assertEqual(locate_rear_ball_hint(frame[::-1]), (474, 408))

    @patch("brawl_ball.locate_ball", return_value=(484, 121))
    def test_ball_behind_the_screen_overrides_a_false_possession_at_the_goal(self, _):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        cv2.circle(frame, (415, 407), 21, (245, 245, 245), -1)
        cv2.circle(frame, (415, 407), 18, (32, 23, 20), -1)
        cv2.circle(frame, (415, 407), 15, (170, 106, 37), -1)
        walls = [(440, 155, 469, 201), (405, 390, 434, 425)]
        clear = lambda origin, target: not Play.walls_block_swept_circle(origin, target, 12, walls)
        for now in (1.0, 1.2):
            plan = self.strategy.decide(frame, (484, 126), [], [], clear, now)
            self.assertGreater(plan.target[1], 198)
            self.assertTrue(clear((484, 126), plan.target))
            self.assertEqual(plan.objective, "hint")
            self.assertFalse(plan.holding)

    def test_red_offscreen_marker_overrides_the_glow_of_a_nearby_ally(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        red = (227, 25, 34)
        cv2.fillConvexPoly(frame, np.array(((548, 443), (531, 420), (565, 420)), dtype=np.int32), red)
        cv2.circle(frame, (548, 408), 20, red, -1)
        cv2.circle(frame, (548, 408), 15, (170, 106, 37), -1)
        player = (548, 232)
        with (patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            plan = self.strategy.decide(frame, player, [], [], lambda *_: True, 1.0)

        self.assertEqual(locate_rear_ball_hint(frame), (548, 408))
        self.assertEqual(plan.objective, "hint")
        self.assertGreater(plan.target[1], player[1])
        self.assertFalse(plan.holding)

    def test_loose_ball_behind_wall_uses_clear_side_route(self):
        player, ball = (459, 274), (480, 155)
        walls = [(403, 180, 460, 234), (460, 180, 524, 255)]

        def blocked(origin, target, obstacles):
            return Play.walls_block_swept_circle(origin, target, 14, obstacles)

        waypoint = ball_waypoint(player, ball, walls, blocked, (540, 960, 3), 23)

        self.assertTrue(blocked(player, ball, walls))
        self.assertNotEqual(waypoint, ball)
        self.assertFalse(blocked(player, waypoint, walls))

    def test_route_keeps_separate_wall_corners_when_the_combined_box_is_blocked(self):
        player, ball = (434, 275), (480, 73.4)
        walls = [(433, 250, 452, 271), (429, 160, 504, 199)]

        def blocked(origin, target, obstacles):
            return Play.walls_block_swept_circle(origin, target, 13, obstacles)

        first = ball_waypoint(player, ball, walls, blocked, (540, 960), 23)
        second = ball_waypoint(first, ball, walls, blocked, (540, 960), 23)

        self.assertEqual(first, (410, 294))
        self.assertFalse(blocked(first, second, walls))
        self.assertFalse(blocked(second, ball, walls))

    def test_goal_cover_can_reach_the_side_of_a_wide_wall(self):
        player, cover = (465, 280), (570, 280)
        walls = [(525, 210, 655, 365)]

        def blocked(origin, target, obstacles):
            return Play.walls_block_swept_circle(origin, target, 13, obstacles)

        self.assertTrue(blocked(cover, cover, walls))
        waypoint = ball_waypoint(player, cover, walls, blocked, (540, 960), 23)
        self.assertEqual(waypoint, (490, 280))
        self.assertFalse(blocked(player, waypoint, walls))

    def test_adaptive_movement_stops_when_the_reachable_waypoint_is_underfoot(self):
        play = object.__new__(Play)
        play.frame = self.frame
        play.window_controller = Mock(scale_factor=0.5)
        with patch("play.ball_waypoint", return_value=(490, 280)):
            movement = play.adaptive_ball_movement((486, 280), (570, 280), {"wall": []})
        self.assertIsNone(movement)
        play.window_controller.stop_joystick.assert_called_once()

    def test_ball_movement_uses_the_planned_clearance_in_a_narrow_lane(self):
        play = object.__new__(Play)
        play.frame = self.frame
        play.TILE_SIZE = 32
        play.window_controller = Mock(scale_factor=0.5)
        walls = [(430, 100, 450, 320), (510, 100, 530, 320)]
        data = {"player": [(460, 190, 500, 255)], "ball_walls": walls}

        movement = play._ball_movement(BallPlan("Buscando a bola", (480, 150)), data, (0, 0), 1.0)

        self.assertAlmostEqual(movement[0], 0)
        self.assertLess(movement[1], 0)

    @patch("play.Detect")
    def test_match_loop_keeps_cover_without_firing_or_dodging(self, _):
        controller = Mock(width_ratio=0.5, height_ratio=0.5, scale_factor=0.5)
        play = Play("main.onnx", "walls.onnx", "close.onnx", controller, "")
        play.frame = self.frame
        play._ball_plan = Mock(return_value=BallPlan(
            "Recuando para curar", (480, 235), defensive=True, suppress_combat=True,
        ))
        play.get_movement = Mock()
        play.apply_los_evasion_movement = Mock()
        data = {"player": [(460, 190, 500, 255)], "teammate": [], "enemy": [],
                "wall": [], "bushes": [], "ball_walls": []}

        self.assertIsNone(play.loop("shelly", data, 12.0))

        controller.release_movement.assert_called_once()
        play.get_movement.assert_not_called()
        play.apply_los_evasion_movement.assert_not_called()
