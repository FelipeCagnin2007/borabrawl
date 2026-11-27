import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from borabrawl_web.battery import BatterySample, parse_battery_dump
from borabrawl_web.session import Conflict, GameRun, Session
from lobby_automation import LobbyAutomation


class BatteryTests(unittest.TestCase):
    def session(self, percent, live=("active", 125)):
        phone = Mock()
        phone.read_battery.return_value = BatterySample(percent, "charging", True)
        phone.latest.return_value = None
        service = Mock()
        service.inspect.return_value = live
        service.stop.return_value = True
        return Session(phone, live_service=service), phone, service

    def test_battery_reads_percentage_and_charging_independently(self):
        self.assertEqual(parse_battery_dump("USB powered: true\nstatus: 4\nlevel: 9\nscale: 200"),
                         BatterySample(4, "not-charging", True))
        self.assertEqual(parse_battery_dump("level: 0\nscale: 100\nstatus: 3"),
                         BatterySample(0, "discharging", False))
        self.assertIsNone(parse_battery_dump("level: 9\nscale: 0"))
        self.assertIsNone(parse_battery_dump("present: false\nlevel: 0\nscale: 100"))

    def test_threshold_and_battery_without_a_running_live(self):
        for percent, current in ((10, ("active", 125)), (9, ("inactive", 0))):
            with self.subTest(percent=percent, current=current):
                session, _, service = self.session(percent, current)
                session.refresh_battery()
                self.assertIsNone(session._shutdown)
                service.stop.assert_not_called()
                self.assertEqual(session.status()["battery"]["percent"], percent)

    def test_relaunch_temporarily_blocks_input_before_restoring_bot_control(self):
        session, phone, _ = self.session(24, ("inactive", 0))
        phone.usb_state.return_value = "device"
        phone.capture_ready.return_value = True
        phone.ensure_display_dark.return_value = True
        phone.is_locked.return_value = False
        session._game_opened = True
        session.available.set()
        run = session.run = GameRun(phone, [], session.available)
        run.mark_running()

        with patch("borabrawl_web.session.time.monotonic", return_value=100) as clock:
            run.recover_game_connection("phone_connecting")
            clock.return_value = 190
            run.recover_game_connection("phone_connecting")
            phone.restart_brawl_stars.assert_called_once()
            session._unavailable("connecting", "Conectando o vídeo do Samsung.")
            self.assertFalse(run.should_stop())
            self.assertFalse(session.available.is_set())
            phone.set_input_mode.assert_called_with("blocked")

            session.refresh_phone()
            self.assertTrue(session.available.is_set())
            self.assertEqual(run.phase, "running")
            phone.set_input_mode.assert_called_with("bot")

            session._unavailable("offline", "Samsung desconectado.")
            self.assertTrue(run.should_stop())
            phone.set_input_mode.assert_called_with("blocked")

    def test_local_validation_holds_the_lobby_until_eighty_percent(self):
        session, phone, service = self.session(9, ("inactive", 0))
        session.validation = True
        session.available.set()
        run = session.run = GameRun(phone, [], session.available, validation=True)
        run.mark_running()
        with TemporaryDirectory() as directory:
            session._charge_path = Path(directory) / "charge.json"
            session.refresh_battery()
            self.assertTrue(run.finishing_for_battery)
            self.assertFalse(run.should_stop())
            self.assertTrue(session._charge_path.exists())
            self.assertFalse(run.launch_if_allowed(Mock()))
            run.battery_lobby = True
            session.refresh_battery()
            self.assertTrue(run.should_stop())
            self.assertTrue(session._standby)
            phone.close_game.assert_called_once()
            for percent, ready in ((79, False), (80, True)):
                with self.subTest(percent=percent):
                    session._next_battery_at = 0
                    phone.read_battery.return_value = BatterySample(percent, "charging", True)
                    session.refresh_battery()
                    self.assertEqual(session.status()["battery_wait"]["ready"], ready)
                    self.assertEqual(session._standby, not ready)
            service.stop.assert_not_called()

    def test_validation_paused_at_low_battery_resumes_only_on_result_frames(self):
        session, phone, _ = self.session(9, ("inactive", 0))
        session.validation = True
        session.available.set()
        run = session.run = GameRun(phone, [], session.available, validation=True)
        run.mark_running()
        run.pause()
        run.mark_paused()
        frame = phone.latest.return_value = SimpleNamespace(number=1, game=object(), timestamp=time.time())
        with TemporaryDirectory() as directory, patch("state_finder.get_state", return_value="match") as state:
            session._charge_path = Path(directory) / "charge.json"
            session.refresh_battery()
            state.return_value = "end_victory"
            frame.number = 2
            session.refresh_battery()
            session.refresh_battery()
            self.assertEqual(run.phase, "paused")
            frame.number = 3
            session.refresh_battery()
            self.assertEqual(run.phase, "running")
            self.assertFalse(run.launch_if_allowed(Mock()))

    def test_allows_current_match_to_finish_then_stops_and_keeps_battery_reading(self):
        session, phone, service = self.session(9)
        session.available.set()
        run = session.run = GameRun(phone, [], session.available)
        run.mark_running()
        phone.latest.return_value = SimpleNamespace(game=object(), timestamp=time.time(), number=10)
        session.refresh_battery()
        self.assertTrue(run.finishing_for_battery)
        self.assertFalse(run.should_stop())
        start = Mock(return_value=True)
        self.assertFalse(run.launch_if_allowed(start))
        start.assert_not_called()
        service.stop.assert_not_called()
        self.assertEqual(session.status()["battery_shutdown"], "finishing")

        run.battery_lobby = True
        session.refresh_battery()
        service.stop.assert_called_once()
        phone.close_game.assert_not_called()
        self.assertEqual(session.status()["battery_shutdown"], "stopping")

        service.inspect.return_value = ("deactivating", 0)
        session.refresh_battery()
        phone.close_game.assert_not_called()

        service.inspect.return_value = ("inactive", 0)
        session.refresh_battery()
        phone.close_game.assert_called_once()
        self.assertTrue(run.should_stop())
        self.assertEqual(session.status()["phone"], "standby")
        self.assertEqual(session.status()["battery"]["percent"], 9)
        session.refresh_battery()
        service.stop.assert_called_once()

    def test_validation_can_start_while_the_encoder_is_running(self):
        session, _, service = self.session(21)
        session.validation = True
        session.available.set()
        session.refresh_battery()
        with patch.object(session, "_start_run") as start_run:
            session.command("start")
        start_run.assert_called_once_with()
        service.stop.assert_not_called()

    def test_validation_with_live_finishes_before_stopping_the_encoder_and_waiting_for_charge(self):
        session, phone, service = self.session(9)
        session.validation = True
        session.available.set()
        run = session.run = GameRun(phone, [], session.available, validation=True)
        run.mark_running()
        phone.latest.return_value = SimpleNamespace(game=object(), timestamp=time.time(), number=10)
        with TemporaryDirectory() as directory:
            session._charge_path = Path(directory) / "charge.json"
            session.refresh_battery()
            self.assertTrue(run.finishing_for_battery)
            self.assertFalse(run.should_stop())
            self.assertFalse(run.launch_if_allowed(Mock()))
            self.assertTrue(session.status()["battery_wait"]["resume"])
            self.assertEqual(session.status()["battery_shutdown"], "finishing")
            service.stop.assert_not_called()

            run.battery_lobby = True
            session.refresh_battery()
            service.stop.assert_called_once()
            phone.close_game.assert_not_called()

            service.inspect.return_value = ("inactive", 0)
            session.refresh_battery()
            phone.close_game.assert_called_once()
            self.assertTrue(session._standby)
            self.assertEqual(session.status()["battery_shutdown"], "ended")
            self.assertTrue(session._charge_path.exists())

            run._phase = "stopped"
            phone.usb_state.return_value = "device"
            phone.is_locked.return_value = False
            phone.capture_ready.return_value = True
            phone.ensure_display_dark.return_value = True
            with patch.object(session, "_start_run") as resume:
                for level in (79, 80):
                    session._next_battery_at = 0
                    phone.read_battery.return_value = BatterySample(level, "charging", True)
                    session.refresh_battery()
                    session.refresh_phone()
                    self.assertEqual(resume.call_count, int(level >= 80))
                resume.assert_called_once_with(resume_charge=True)
            self.assertFalse(session._charge_path.exists())

    def test_manual_game_stops_only_after_two_distinct_lobby_frames(self):
        session, phone, service = self.session(9)
        phone.latest.return_value = SimpleNamespace(game=object(), timestamp=time.time(), number=10)
        with patch("state_finder.get_state", return_value="end_victory") as state:
            session.refresh_battery()
            state.return_value = "lobby"
            phone.latest.return_value.number = 11
            session.refresh_battery()
            session.refresh_battery()
            service.stop.assert_not_called()
            phone.latest.return_value.number = 12
            session.refresh_battery()
        service.stop.assert_called_once()
        with self.assertRaises(Conflict):
            session.show_game({})

    def test_encoder_that_exits_during_match_preserves_the_game_until_lobby(self):
        session, phone, service = self.session(9)
        session.available.set()
        run = session.run = GameRun(phone, [], session.available)
        run.mark_running()
        phone.latest.return_value = SimpleNamespace(game=object(), timestamp=time.time(), number=10)
        session.refresh_battery()
        service.inspect.return_value = ("failed", 0)
        session.refresh_battery()
        phone.close_game.assert_not_called()
        run.battery_lobby = True
        session.refresh_battery()
        service.stop.assert_not_called()
        phone.close_game.assert_called_once()

    def test_loss_of_video_does_not_leave_already_draining_live_running(self):
        session, _, service = self.session(9)
        with patch("borabrawl_web.session.time.monotonic", return_value=100):
            session.refresh_battery()
        service.stop.assert_not_called()
        with patch("borabrawl_web.session.time.monotonic", return_value=131):
            session.refresh_battery()
        service.stop.assert_called_once()


class PhoneSelectionIdentityTests(unittest.TestCase):
    def test_slow_ocr_cannot_hold_selection_or_start_a_second_read(self):
        picker = LobbyAutomation(Mock())
        release = threading.Event()
        decoder = Mock(side_effect=lambda image: release.wait(2))
        picker._selection_deadline = time.monotonic() + 0.05
        try:
            self.assertEqual(picker._read_selection(decoder, None), [])
            picker._selection_deadline = time.monotonic() + 1
            self.assertEqual(picker._read_selection(decoder, None), [])
            decoder.assert_called_once()
        finally:
            release.set()
            picker._selection_job.result(timeout=1)

    def test_accepts_vamprimo_and_rejects_wrong_or_ambiguous_card(self):
        picker = LobbyAutomation(Mock())
        picker.phone_grid_vertical_scale = 16 / 19
        picker.known_brawler_names.update({"elprimo", "edgar", "shelly"})
        for texts, accepted in (
            (["EL VAMPRIMO", "TANQUE"], True),
            (["VAMPRIMO"], True),
            (["EDGAR", "ASSASSINO"], False),
            (["ELVAMPRIMO", "SHELLY"], False),
            (["VAMPIRA"], False),
        ):
            with self.subTest(texts=texts), patch.object(picker, "_detail_card_texts", return_value=texts):
                self.assertEqual(picker._verify_brawler_detail_card(None, "elprimo"), accepted)
