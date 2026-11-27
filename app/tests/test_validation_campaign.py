from collections import Counter
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from brawl_ball_catalog import load_catalog
from borabrawl_web.session import GameRun
from brawler_tactics import tactics_for
from gameplay_review import BALL, TRIO, MatchReview, MatchSlot, validation_results
from lobby_automation import LobbyAutomation, RosterReadError, has_owned_trophy_chip, unlocked_count
from phone_skins import TABLES, SkinCache, build_skin_index, identify_card, label_key
from phone_trophies import BallScoreReading
from usb_events import Event
from usb_rotation import UsbRotation
from utils import write_state_json
from validation_campaign import ValidationCampaign, strategy_versions


class ValidationCampaignTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.history = Path(directory.name) / "matches.jsonl"
        self.ball, self.trio = MatchSlot("elprimo", BALL), MatchSlot("elprimo", TRIO)

    def campaign(self, names=("El Primo", "Shelly")):
        return ValidationCampaign(MatchReview(self.history), names, game_build="70.648")

    def test_najia_secondary_attack_only_changes_its_own_strategy_versions(self):
        najia_ball = MatchSlot("najia", BALL)
        najia_trio = MatchSlot("najia", TRIO)
        slots = (self.ball, self.trio, najia_ball, najia_trio)
        current = strategy_versions(slots, "70.888")
        with patch("validation_campaign.secondary_attack_timing", return_value=None):
            previous = strategy_versions(slots, "70.888")
        self.assertEqual([slot for slot in slots if current[slot] != previous[slot]], [najia_ball, najia_trio])

    @staticmethod
    def record(campaign, slot, result):
        campaign.begin(slot, Event(slot.mode, "Teste", 15_000_001), "El Vamprimo")
        return campaign.settle({"confirmed": True, "result": result})

    def test_fute_is_first_and_a_series_has_three_distinct_attempts(self):
        campaign = self.campaign()
        self.assertEqual(campaign.choose((BALL, TRIO)), self.ball)
        results = [self.record(campaign, self.ball, "victory") for _ in range(2)]
        self.assertEqual(campaign.choose((BALL, TRIO)), self.ball)
        results.append(self.record(campaign, self.ball, "victory"))
        self.assertEqual(campaign.choose((BALL, TRIO)), MatchSlot("shelly", BALL))
        self.assertEqual(campaign.choose((TRIO,)), self.trio)
        proof = campaign.results[self.ball]["proof"]
        self.assertEqual([item["id"] for item in proof], [row["attempt_id"] for row in results])
        self.assertEqual(self.campaign().results[self.ball]["proof"], proof)

    def test_deliberate_charge_pause_preserves_only_the_qualified_series(self):
        def open_campaign(**options):
            return ValidationCampaign(MatchReview(self.history), ("El Primo",), game_build="70.888", quality=True, **options)

        loadout = {"power": 9, "game": "70.888"}
        campaign = open_campaign()
        for _ in range(2):
            campaign.begin(self.ball, Event(BALL), loadout=loadout)
            campaign.settle({"confirmed": True, "result": "victory", "own_goals": 1})
        campaign.save_charge_progress()
        resumed = open_campaign(resume_charge=True)
        self.assertEqual(resumed.active, self.ball)
        self.assertEqual(resumed.results[self.ball]["current"], 2)
        self.assertIsNone(resumed.choose((TRIO,)))
        resumed.begin(self.ball, Event(BALL), loadout=loadout)
        resumed.settle({"confirmed": True, "result": "victory", "own_goals": 1})
        self.assertEqual(resumed.results[self.ball]["best"], 3)
        self.assertEqual(resumed.choose((BALL, TRIO)), self.trio)
        self.assertIsNone(open_campaign().active)

    def test_swapping_mode_and_second_place_break_the_current_series(self):
        campaign = self.campaign(("El Primo",))
        for _ in range(2):
            self.record(campaign, self.ball, "victory")
        self.record(campaign, self.trio, "1st")
        self.record(campaign, self.ball, "victory")
        self.assertEqual(campaign.results[self.ball]["current"], 1)
        self.assertEqual(campaign.results[self.ball]["best"], 2)
        self.record(campaign, self.trio, "1st")
        self.record(campaign, self.trio, "2nd")
        self.assertFalse(campaign.results[self.trio]["proof"])
        self.assertEqual(campaign.results[self.trio]["current"], 0)

    def test_starting_another_brawler_resets_active_streak_before_its_result(self):
        campaign = self.campaign(("Carl", "Darryl"))
        carl = MatchSlot("carl", TRIO)
        darryl = MatchSlot("darryl", TRIO)
        self.record(campaign, carl, "1st")
        campaign.begin(darryl, Event(TRIO))

        self.assertIsNone(campaign.active)
        self.assertEqual(campaign.results[carl]["current"], 0)
        self.assertEqual(campaign.results[carl]["best"], 1)

    def test_slow_fute_block_gives_trio_a_turn_without_breaking_a_live_streak(self):
        campaign = self.campaign(("El Primo",))
        for _ in range(5):
            self.record(campaign, self.ball, "defeat")
        self.assertEqual(campaign.choose((BALL, TRIO)), self.ball)
        self.record(campaign, self.ball, "victory")
        self.assertEqual(campaign.choose((BALL, TRIO)), self.ball)
        self.record(campaign, self.ball, "defeat")
        self.assertEqual(campaign.choose((BALL, TRIO)), self.trio)
        self.assertEqual(campaign.choose((BALL,)), self.ball)
        self.assertEqual(self.campaign(("El Primo",)).choose((BALL, TRIO)), self.trio)
        self.record(campaign, self.trio, "1st")
        self.assertEqual(campaign.choose((BALL, TRIO)), self.trio)
        self.record(campaign, self.trio, "2nd")
        self.assertEqual(campaign.choose((BALL, TRIO)), self.ball)

    def test_recover_pending_attempt_once_and_keep_verified_proof_by_revision(self):
        first = self.campaign(("El Primo",))
        for _ in range(3):
            self.record(first, self.ball, "victory")
        first.begin(self.trio, Event(TRIO))
        pending = first.pending["attempt_id"]
        resumed = self.campaign(("El Primo",))
        self.assertEqual(resumed.results[self.trio]["unknown"], 1)
        self.assertEqual(resumed.review.rows[-1]["attempt_id"], pending)
        self.assertEqual(len(self.campaign(("El Primo",)).review.rows), 4)
        other_revision = {**resumed.versions, self.ball: "changed"}
        updated = validation_results(resumed.review.rows, resumed.slots, other_revision)[self.ball]
        self.assertEqual(updated["best"], 0)
        self.assertEqual((updated["confirmed_games"], updated["confirmed_wins"]), (3, 3))

    def test_restart_continues_at_the_next_trio_brawler(self):
        names = ("Ash", "Barley", "El Primo")
        campaign = self.campaign(names)
        for name in ("elprimo", "ash"):
            self.record(campaign, MatchSlot(name, TRIO), "2nd")

        resumed = self.campaign(names)
        self.assertEqual(resumed.choose((TRIO,)), MatchSlot("barley", TRIO))

    def test_individual_parameters_differ_by_kit_and_mode(self):
        catalog = load_catalog()
        elprimo, piper = (catalog.get(name) for name in ("El Primo", "Piper"))
        self.assertGreater(tactics_for(piper, BALL).preferred_range, tactics_for(elprimo, BALL).preferred_range)
        self.assertLess(tactics_for(elprimo, TRIO).danger_limit, tactics_for(elprimo, BALL).danger_limit)
        self.assertEqual(tactics_for(elprimo, BALL).team_spacing, 2.35)
        self.assertEqual(tactics_for(elprimo, TRIO).team_spacing, 1.85)
        self.assertNotEqual(*strategy_versions((self.ball, self.trio), "70.648").values())

    def test_validation_blocks_the_next_match_to_reserve_battery(self):
        available = threading.Event()
        available.set()
        run = GameRun(Mock(), [], available, validation=True)
        run.mark_running()
        launch = Mock(return_value=True)
        run.arm_battery_finish()
        self.assertFalse(run.launch_if_allowed(launch))
        launch.assert_not_called()
        run.cancel_battery_finish()
        self.assertTrue(run.launch_if_allowed(launch))
        launch.assert_called_once()

    def test_validation_worker_scans_and_enters_the_match_loop(self):
        available = threading.Event()
        available.set()
        phone = Mock()
        phone.get_latest_frame.return_value = (object(), 0)
        run = GameRun(phone, [], available, validation=True)
        with (patch.object(run, "scan_validation_roster") as scan,
              patch("main.pyla_main") as play):
            run._play()
        scan.assert_called_once_with()
        play.assert_called_once_with([], managed=run)
        self.assertEqual(run.error, "")

    def test_recovery_reuses_a_result_already_synced_to_disk(self):
        campaign = self.campaign(("El Primo",))
        campaign.begin(self.ball, Event(BALL))
        entry = {**campaign.pending, "confirmed": True, "result": "victory"}
        campaign.review.append(entry)
        recovered = self.campaign(("El Primo",))
        self.assertEqual(len(recovered.review.rows), 1)
        self.assertEqual(recovered.results[self.ball]["wins"], 1)
        self.assertEqual(recovered.results[self.ball]["current"], 0)
        self.assertFalse(recovered.path.exists())

    def test_stopping_at_the_lobby_blocks_only_the_next_match(self):
        available = threading.Event()
        available.set()
        run = GameRun(Mock(), [], available, validation=True)
        run.mark_running()
        launch = Mock(return_value=True)

        run.request_stop_at_lobby()

        self.assertFalse(run.should_stop())
        self.assertFalse(run.launch_if_allowed(launch))
        launch.assert_not_called()

    def test_validation_retries_roster_after_more_cards_than_the_account_counter(self):
        run = GameRun(Mock(game_build="70.888"), [], threading.Event(), validation=True)
        run.mark_running()
        lobby = Mock()
        lobby.scan_owned_brawlers.side_effect = (RosterReadError("Identifiquei 11 de 10"), ("ash", "elprimo"))

        with (self.assertLogs("borabrawl_web.session", level="WARNING"),
              patch("borabrawl_web.session.save_queue_data"),
              patch("borabrawl_web.session.write_state_json") as save_roster):
            queue = run.scan_validation_roster(lobby)

        self.assertEqual(lobby.scan_owned_brawlers.call_count, 2)
        self.assertEqual([row["brawler"] for row in queue], ["ash", "elprimo"])
        self.assertEqual(save_roster.call_args.args[1]["brawlers"], ["ash", "elprimo"])

    def test_result_must_appear_on_distinct_frames_of_the_expected_mode(self):
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.campaign = self.campaign(("El Primo",))
        rotation.schedule = SimpleNamespace(in_flight=self.trio)
        rotation.runtime = SimpleNamespace(manual_epoch=0)
        rotation.manual_epoch, rotation.result_frame, rotation.unmatched_result = 0, None, None
        rotation.controller = Mock()
        rotation.controller.get_latest_frame_id.side_effect = (50, 50, 51)
        self.assertFalse(rotation.may_record("end_victory"))
        self.assertFalse(rotation.may_record("end_trio_showdown_0"))
        self.assertFalse(rotation.may_record("end_trio_showdown_0"))
        self.assertTrue(rotation.may_record("end_trio_showdown_0"))

    def test_settled_ball_result_preserves_official_goal_evidence_and_continues(self):
        image = np.zeros((32, 64, 3), np.uint8)
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.review = MatchReview(self.history)
        rotation.campaign = ValidationCampaign(rotation.review, ("El Primo",), game_build="70.888", quality=True)
        rotation.event = Event(BALL, "Teste", 15_000_001)
        rotation.campaign.begin(self.ball, rotation.event, loadout={"power": 7, "game": "70.888"})
        rotation.schedule = Mock()
        rotation.schedule.accept.return_value = self.ball
        rotation.controller = SimpleNamespace(brawler_power_level=7, game_build="70.888")
        rotation.stage = SimpleNamespace(match_goal_statistics=(BallScoreReading(1, (2, 0), 0), image),
                                         match_statistics={"damage": 10808}, match_statistics_confirmed=True,
                                         match_statistics_frame=None)
        rotation.runtime = Mock(gameplay={})
        rotation.runtime.should_stop.return_value = rotation.runtime.should_pause.return_value = False
        rotation.result_image, rotation.match_started_at, rotation.policy = image, None, "candidate"
        rotation.worker = Mock()
        rotation._play_again = Mock(return_value=True)
        adaptive = Mock(examples={}, mode="active")
        adaptive.review.return_value = {"combat": {}, "supers": {}}

        with patch("usb_rotation.runtime_log.finish_combat_count", return_value=Counter()):
            rotation.result({"brawler": self.ball.brawler, "result": "victory", "started_trophies": 100,
                             "trophy_delta": 11}, adaptive)

        row, = rotation.review.rows
        rotation.review.replay_write.result(timeout=3)
        archive = self.history.parent / "gameplay_replays" / str(round(row["completed_at"] * 1000))
        evidence = json.loads((archive / "match.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["scenes"]["goal-statistics"], {"own_goals": 1, "score": [2, 0]})
        self.assertTrue((archive / "goal-statistics.jpg").is_file())
        self.assertEqual(rotation.campaign.results[self.ball]["current"], 1)
        rotation._play_again.assert_called_once_with(self.ball, row)

    def test_replay_that_never_leaves_the_previous_result_requeues_from_the_lobby(self):
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.schedule = SimpleNamespace(in_flight=self.ball)
        rotation.runtime = SimpleNamespace(manual_epoch=0)
        rotation.worker = SimpleNamespace(lobby_start_retry_interval=8, match_launch_pending=True)
        rotation.manual_epoch, rotation.replayed, rotation.match_started_at = 0, True, None
        rotation.launch_at = 20
        rotation.stage = Mock()
        rotation._record_unconfirmed = Mock()

        with patch("usb_rotation.time.monotonic", side_effect=(22, 29)):
            self.assertFalse(rotation.may_record("end_victory"))
            rotation.stage.dismiss_end_screen.assert_not_called()
            self.assertFalse(rotation.may_record("end_victory"))

        self.assertIsNone(rotation.in_flight)
        self.assertFalse(rotation.worker.match_launch_pending)
        rotation._record_unconfirmed.assert_called_once()
        rotation.stage.dismiss_end_screen.assert_called_once_with(use_play_again=False)

    def test_replay_confirms_the_button_on_the_native_frame_before_reserving_a_match(self):
        rotation = UsbRotation.__new__(UsbRotation)
        native_frame = object()
        rotation.controller = Mock(brawler_power_level=7, game_build="70.888")
        rotation.controller.capture_frame.return_value.raw = native_frame
        rotation.worker = Mock()
        rotation.stage = Mock()
        rotation.campaign = Mock()
        event = Event(BALL, "Teste", 15_000_001)
        rotation.stage.is_play_again_button_visually_available.side_effect = (False, True)
        rotation.stage.click_play_again_button.return_value = True

        self.assertFalse(rotation._tap_play(self.ball, event, replay=True))
        rotation.campaign.begin.assert_not_called()
        self.assertTrue(rotation._tap_play(self.ball, event, replay=True))

        self.assertEqual(rotation.stage.is_play_again_button_visually_available.call_args_list,
                         [call(native_frame), call(native_frame)])
        rotation.campaign.begin.assert_called_once()
        rotation.stage.click_play_again_button.assert_called_once()
        rotation.controller.screenshot.assert_not_called()

    def test_exact_lobby_balance_releases_a_trophy_queue_after_a_replay_cancel(self):
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.runtime = SimpleNamespace(gameplay={})
        goal = {"goal_id": "trial", "goal_kind": "trophies-earned"}
        history = [{**goal, "mode": BALL, "attempt_id": "pending", "verified_start": 185, "confirmed": False}]
        rotation.review = SimpleNamespace(rows=history, append=history.append)
        rotation.lobby_trophies = (self.ball.brawler, 188)
        self.assertFalse(rotation._reconcile_trophies(goal, self.ball))
        rotation.lobby_trophies = (self.ball.brawler, 185)
        self.assertTrue(rotation._reconcile_trophies(goal, self.ball))
        self.assertEqual((history[-1]["trophy_adjusts"], history[-1]["trophy_delta"]), ("pending", 0))

    def test_a_single_inconsistent_trophy_reading_does_not_interrupt_the_series(self):
        rotation = UsbRotation.__new__(UsbRotation)
        row = {"brawler": "carl", "trophies": 44}
        rotation.worker = SimpleNamespace(active_lobby_brawler="carl")
        rotation.runtime = SimpleNamespace(manual_epoch=0)
        rotation.manual_epoch = 0
        rotation.stage = SimpleNamespace(reward_brawler_check=False, pending_brawler_reselection=False,
                                         brawlers_pick_data=[row], Trophy_observer=SimpleNamespace(current_trophies=44))
        rotation.controller = Mock(lobby_player="verified")
        rotation.controller.read_lobby_trophies.side_effect = (110, 44)
        rotation.publish = Mock()

        self.assertTrue(rotation._verify_brawler(row, MatchSlot("carl", TRIO)))
        self.assertFalse(rotation.stage.reward_brawler_check)
        self.assertEqual(row["trophies"], 44)
        rotation.publish.assert_not_called()


class SkinInventoryTests(unittest.TestCase):
    def test_cached_roster_requires_same_account_and_game_build(self):
        lobby = LobbyAutomation(Mock(game_build="70.888"))
        lobby.known_brawler_names = {"ash", "barley"}
        with TemporaryDirectory() as directory:
            saved = Path(directory) / "validation_roster.json"
            write_state_json(saved, {"player": "account", "game_build": "70.888", "brawlers": ["ash", "barley"]})
            with patch("lobby_automation.resolve_project_path", return_value=str(saved)):
                self.assertEqual(lobby._read_verified_inventory("account"), ("ash", "barley"))
                self.assertEqual(lobby._read_verified_inventory("someone-else"), ())
                lobby.window_controller.game_build = "70.889"
                self.assertEqual(lobby._read_verified_inventory("account"), ())

    def test_inventory_can_return_from_the_detail_for_a_locked_brawler(self):
        controller = Mock()
        controller.screenshot.return_value = np.zeros((540, 960, 3), dtype=np.uint8)
        lobby = LobbyAutomation(controller)
        with (patch.object(lobby, "_read_state", side_effect=("shop", "lobby")),
              patch.object(lobby, "is_probably_brawler_selection_screen", return_value=False),
              patch.object(lobby, "_phone_detail_visible", return_value=True)):
            self.assertTrue(lobby._wait_for_inventory_lobby(2, close_grid=True))
        controller.click.assert_called_once_with(926, 25)

    def test_inventory_settles_confirmed_trophy_and_reward_pages_before_scanning(self):
        controller = Mock()
        controller.screenshot.return_value = np.zeros((456, 960, 3), np.uint8)
        lobby = LobbyAutomation(controller)
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._read_state = Mock(side_effect=("trophy_milestone", "resource_reward", "resource_reward", "lobby"))

        with (patch("lobby_automation.get_trophy_milestone_button", return_value=(880, 415)),
              patch("lobby_automation.get_resource_reward_button", side_effect=(None, (480, 287))),
              patch("lobby_automation.time.monotonic", side_effect=range(10)), patch("lobby_automation.time.sleep")):
            self.assertTrue(lobby._wait_for_inventory_lobby(10, close_grid=True))

        self.assertEqual(controller.click.call_args_list, [call(880, 415), call(480, 287)])

    def test_inventory_opens_a_confirmed_daily_drop_after_reconnecting(self):
        controller = Mock()
        controller.screenshot.return_value = np.zeros((456, 960, 3), np.uint8)
        runtime = Mock(finishing_for_battery=False)
        runtime.should_stop.return_value = runtime.should_pause.return_value = False
        lobby = LobbyAutomation(controller, runtime)
        lobby._read_state = Mock(side_effect=("phone_connecting", "daily_star_drop", "lobby"))
        with (patch("lobby_automation.get_star_drop_type", return_value="standard"),
              patch("lobby_automation.time.sleep")):
            self.assertTrue(lobby._wait_for_inventory_lobby(5, close_grid=True))
        controller.click.assert_called_once_with(483, 222)

    def test_inventory_waits_through_the_loading_gap_after_login_recovery(self):
        controller = Mock()
        runtime = Mock(finishing_for_battery=False)
        runtime.should_stop.return_value = runtime.should_pause.return_value = False
        lobby = LobbyAutomation(controller, runtime)
        lobby._read_state = Mock(side_effect=("phone_connecting", ConnectionError("portrait"), "match", "lobby"))

        with (patch("lobby_automation.time.monotonic", side_effect=(0, 0, 0, 33, 38, 44)),
              patch("lobby_automation.time.sleep")):
            self.assertTrue(lobby._wait_for_inventory_lobby(30, close_grid=True))

        self.assertEqual(runtime.recover_game_connection.call_args_list, [call("phone_connecting"), call("lobby")])
        controller.screenshot.assert_not_called()

    @staticmethod
    def fixture():
        data = (
            {"skin": {"Conf": "vamp", "TID": "VAMP"}},
            {"vamp": {"Character": "Luchador"}},
            {"Luchador": {"id": 16000010}},
            {"VAMP": {"PT": "El Vamprimo"}, "P": {"PT": "Campo de Teste"}},
            {"VAMP": {"EN": "Vamprimo"}, "P": {"EN": "Test Field"}},
            {"map": {"id": 15_000_001, "TID": "P", "GameModeVariation": "BrawlBall"}},
        )
        return {path: {"metadata": {"file": path + ".csv", "generatedAt": "2026-10-03", "rowCount": len(rows)},
                       "data": rows} for path, rows in zip(TABLES, data)}

    def test_localized_skin_and_map_have_verified_ids(self):
        index = build_skin_index(self.fixture())
        self.assertEqual(index["aliases"], {"elvamprimo": ["elprimo"], "vamprimo": ["elprimo"]})
        self.assertEqual(index["maps"][BALL]["campodeteste"], [15_000_001])
        aliases = {**index["aliases"], "vamp": ["elprimo", "shelly"]}
        self.assertEqual(identify_card(["Vamp"], "elprimo", {"elprimo", "shelly"}, aliases, label_key), (False, None))
        self.assertTrue(identify_card(["Vamp", "EL PRIMO"], "elprimo", {"elprimo", "shelly"}, aliases, label_key)[0])
        self.assertFalse(identify_card(["El Vamprimo", "Shelly"], "elprimo", {"elprimo", "shelly"}, aliases, label_key)[0])

    def test_unavailable_api_keeps_the_last_complete_cache(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "skins.json"
            data = build_skin_index(self.fixture())
            write_state_json(path, data)
            cache = SkinCache(path)
            cache.job = Future()
            cache.job.set_exception(OSError("offline"))
            cache.refresh_in_lobby()
            self.assertEqual(cache.aliases["elvamprimo"], ("elprimo",))
            self.assertEqual(cache.map_id(BALL, "Campo de teste"), 15_000_001)
            self.assertEqual(cache.map_id(BALL, "Campo de tiste"), 15_000_001)
            cache.maps[BALL]["campodetaste"] = [15_000_002]
            self.assertIsNone(cache.map_id(BALL, "Campo de tiste"))
            self.assertIsNone(cache.map_id(TRIO, "Campo de teste"))
            cache.maps[TRIO]["cogumelodacorrupcao"] = [15_001_283]
            self.assertEqual(cache.map_id(TRIO, "Cogumclo da corrupcio"), 15_001_283)
            inconsistent = self.fixture()
            inconsistent[TABLES[1]]["metadata"]["generatedAt"] = "other"
            with self.assertRaises(ValueError):
                build_skin_index(inconsistent)

    def test_grid_count_survives_ocr_bracket_error(self):
        self.assertEqual(unlocked_count(["BRAWLERS", "(10/1091"]), 10)
        self.assertIsNone(unlocked_count(["Como liberar brawlers", "80 / 430"]))

    def test_purple_prestige_badge_counts_as_an_owned_brawler(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        entry = {"box": {"center": (235, 191), "top_right": (258, 181)}}
        frame[195:215, 112:130] = cv2.cvtColor(np.uint8([[[134, 230, 105]]]), cv2.COLOR_HSV2RGB)[0, 0]
        self.assertFalse(has_owned_trophy_chip(frame, entry))
        frame[200:212, 118:123] = 240
        self.assertTrue(has_owned_trophy_chip(frame, entry))
        frame[201:211, 132:142] = cv2.cvtColor(np.uint8([[[55, 220, 210]]]), cv2.COLOR_HSV2RGB)[0, 0]
        self.assertFalse(has_owned_trophy_chip(frame, entry))

    def test_android_cards_resolve_observed_edgar_and_najia_ocr_typos(self):
        lobby = LobbyAutomation(Mock())
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._detail_card_texts = Mock(return_value=["edcar", "algoz"])
        self.assertTrue(lobby._verify_brawler_detail_card(None, "edgar"))
        self.assertFalse(lobby._verify_brawler_detail_card(None, "ash"))
        self.assertEqual(lobby._normalize_grid_label("MAJIA"), "najia")

    def test_fuzzy_inventory_alias_also_resolves_to_one_brawler(self):
        lobby = LobbyAutomation(Mock())
        lobby.known_brawler_names = {"majia", "najia"}
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        entries = [{"text": label, "confidence": 0.95} for label in ("NAJIA", "MAJIA G")]
        with patch("lobby_automation.has_owned_trophy_chip", return_value=True):
            self.assertEqual(lobby.owned_brawlers_on_page(frame, entries), {"najia"})

    def test_open_grid_can_be_confirmed_by_its_counter_when_other_labels_are_unreadable(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        controller = Mock()
        controller.screenshot.return_value = frame
        lobby = LobbyAutomation(controller)
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._read_grid_count = Mock(return_value=10)
        lobby._read_state = Mock(side_effect=("shop", "lobby"))

        self.assertTrue(lobby.is_probably_brawler_selection_screen(frame))
        with patch("lobby_automation.time.sleep"):
            self.assertTrue(lobby._wait_for_inventory_lobby(2, close_grid=True))
        controller.click.assert_called_once_with(84, 23)

    def test_rechecking_same_account_and_count_preserves_verified_roster(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        controller = Mock()
        controller.screenshot.return_value = frame
        lobby = LobbyAutomation(controller)
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._read_state = Mock(return_value="lobby")
        lobby.open_brawler_selection = Mock(return_value=True)
        lobby._read_grid_count = Mock(return_value=2)
        lobby._run_easyocr_on_brawler_grid = Mock()

        with patch("lobby_automation.time.sleep"):
            self.assertEqual(lobby.scan_owned_brawlers(previous=("elprimo", "najia")), ("elprimo", "najia"))
        self.assertEqual(lobby._read_grid_count.call_count, 2)
        lobby._run_easyocr_on_brawler_grid.assert_not_called()

    def test_roster_rechecks_the_account_while_the_lobby_finishes_loading(self):
        class Phone(Mock):
            brawl_ball_vision = True

        controller = Phone()
        controller.screenshot.return_value = np.zeros((540, 960, 3), dtype=np.uint8)
        lobby = LobbyAutomation(controller)
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._wait_for_inventory_lobby = Mock(return_value=True)
        lobby.open_brawler_selection = Mock(return_value=True)
        lobby._read_grid_count = Mock(return_value=2)
        lobby._read_verified_inventory = Mock(side_effect=((), ("ash", "elprimo")))
        lobby._run_easyocr_on_brawler_grid = Mock()

        with patch("phone_trophies.read_lobby_player", side_effect=("", "account7", "account2")), patch(
            "lobby_automation.time.sleep"
        ):
            self.assertEqual(lobby.scan_owned_brawlers(), ("ash", "elprimo"))

        self.assertEqual(controller.lobby_player, "account2")
        self.assertEqual(lobby._read_grid_count.call_count, 2)
        lobby._run_easyocr_on_brawler_grid.assert_not_called()

    def test_roster_waits_for_the_lobby_and_recovers_a_name_at_another_scale(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        controller = Mock(width_ratio=0.5, height_ratio=0.5)
        controller.screenshot.return_value = frame
        lobby = LobbyAutomation(controller)
        lobby.phone_grid_vertical_scale = 16 / 19
        lobby._read_state = Mock(side_effect=(None, "lobby", "lobby"))
        lobby.open_brawler_selection = Mock(return_value=True)
        lobby._read_selection = Mock(return_value=["BRAWLERS", "(2/109)"])
        main_entries = [{"text": "EL PRIMO"}, {"text": "MAJIA"}]
        alternate_entries = [{"text": "NAJIA"}]
        lobby._run_easyocr_on_brawler_grid = Mock(side_effect=(main_entries, alternate_entries))
        lobby.owned_brawlers_on_page = Mock(side_effect=({"elprimo"}, {"najia"}))
        lobby._dismiss_phone_dialog = Mock(side_effect=(True, False))
        lobby._scroll_brawler_grid = Mock()
        with patch("lobby_automation.has_owned_trophy_chip", return_value=True), patch("lobby_automation.time.sleep"):
            self.assertEqual(lobby.scan_owned_brawlers(), ("elprimo", "najia"))
        self.assertEqual(lobby._run_easyocr_on_brawler_grid.call_args_list,
                         [call(frame, 1.75, include_left=True), call(frame, 1.25, include_left=True)])
        self.assertEqual(lobby._dismiss_phone_dialog.call_count, 2)
        lobby._scroll_brawler_grid.assert_not_called()


if __name__ == "__main__":
    unittest.main()
