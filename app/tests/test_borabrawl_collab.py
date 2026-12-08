import asyncio
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event as Flag, RLock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
import numpy as np

from borabrawl_web.operations import TELEGRAM_LOCAL_HEADER, telegram_local_key
from borabrawl_web.server import Panel
from borabrawl_web.session import Conflict, Session
from borabrawl_web.telegram_panel import COLLAB_REQUEST, TelegramPanel
from borabrawl_web.watchdog import observe
from circuit_policy import read_json, save_json
from collab_control import CollabControl
from collab_rotation import ChatVisit, CollabRotation, HOST_REPLAY_WINDOW, PostMatch
from gameplay_review import MatchSlot
from phone_collab import ChatSuggestion, TeamJoinView, TeamLobby, TeamRequest, TeamResult, TeamVision, player_tag
from state_finder import get_phone_power_bonus_button
from usb_events import Event
from usb_rotation import UsbRotation


TAG = "#2G8YRP9"
IMAGE = np.zeros((90, 160, 3), dtype=np.uint8)
INVITE = TeamRequest("invite", "BOT 1", TAG, button=(96, 56), decline=(71, 56))


class CollabVisionTests(unittest.TestCase):
    def test_chat_uses_recent_native_card_of_the_verified_host_in_both_locales(self):
        image = np.zeros((456, 960, 3), dtype=np.uint8)
        vision = TeamVision(("barley",))
        rows = {"chat-author-0": (("BOT 1 Agora", (195, 280)),),
                "chat-title-0": (("Veja s0 este Brawler]", (194, 300)),)}
        with patch.object(vision, "chat_close", return_value=(380, 39)), \
                patch.object(vision, "_chat_cards", return_value=[(274, 123, 104)]), \
                patch.object(vision, "_chat_host_badge", return_value=False), \
                patch.object(vision, "_read", side_effect=lambda _, key, area, **params: rows.get(key, ())):
            self.assertEqual(vision.chat_suggestion(image, host_tag=TAG, two_players=True).point, (160, 342))
            self.assertIsNone(vision.chat_suggestion(image, host_tag=TAG, two_players=False))
            rows["chat-author-0"] = (("BOT 1 #Q8Q2JY Agora", (195, 280)),)
            self.assertIsNone(vision.chat_suggestion(image, host_tag=TAG, two_players=True))
            rows["chat-author-0"] = (("BOT 1 12 minutos atrás", (195, 280)),)
            self.assertIsNone(vision.chat_suggestion(image, host_tag=TAG, two_players=True))
            rows["chat-author-0"] = (("BOT 1 Just now", (195, 280)),)
            rows["chat-title-0"] = (("Check out this Brawler!", (194, 300)),)
            self.assertIsNotNone(vision.chat_suggestion(image, host_tag=TAG, two_players=True))

    def test_known_result_with_only_exit_still_uses_the_native_button(self):
        image = np.zeros((456, 960, 3), dtype=np.uint8)
        image[405:436, 806:928] = (224, 114, 28)
        vision = TeamVision(())
        with patch.object(vision, "_read", return_value=(("Sair", (864, 420)),)), \
                patch("phone_collab.find_game_result", return_value="defeat") as result:
            self.assertEqual(vision.result_controls(image, 2), TeamResult("receipt", (864, 420)))
            result.return_value = False
            self.assertIsNone(vision.result_controls(image, 2))

    def test_replay_gesture_is_read_only_from_the_hosts_portrait(self):
        image = np.zeros((456, 960, 3), dtype=np.uint8)
        image[438:446, 693:700] = 255
        image[380:391, 678:689] = (124, 75, 220)
        image[383:393, 741:751] = (20, 10, 215)
        self.assertEqual(TeamVision._result_vote(image, 1), "replay")
        self.assertEqual(TeamVision._result_vote(image, 2), "leave")
        self.assertIsNone(TeamVision._result_vote(image, 0))
        image[438:446, 693:700] = 0
        self.assertIsNone(TeamVision._result_vote(image, 1))

    def test_native_controls_find_use_with_only_the_dialog_title_read(self):
        vision = TeamVision(())
        with patch.object(vision, "suggestion_dialog_visible", return_value=True), \
                patch.object(vision, "suggestion_close", return_value=(116, 24)), \
                patch("phone_collab.mask_ratio", side_effect=(.88, .07)), \
                patch.object(vision, "_read", return_value=(("Sugestão de brawler", (84, 25)),)) as read:
            accept, decline = vision.suggestion_controls(IMAGE)
        self.assertGreater(accept[0], decline[0])
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args[1], "suggestion-title")

    def test_native_suggestion_reads_a_brawler_from_a_wrapped_question(self):
        vision = TeamVision(("larrylawrie",))
        rows = {
            "suggestion-title": (("Sugestão de brawler", (150, 25)),),
            "suggestion-question": (("Você gostaria de usar LARRY E LAWRIE como seu", (150, 42)),
                                    ("Brawler?", (150, 49))),
            "suggestion-use": (("USAR", (90, 61)),),
            "suggestion-no": (("NÃO", (60, 61)),),
        }
        with patch.object(vision, "suggestion_dialog_visible", return_value=True), \
                patch.object(vision, "_read", side_effect=lambda image, key, *args, **kwargs: rows[key]):
            suggestion = vision.suggestion_dialog(IMAGE)
        self.assertEqual((suggestion.brawler, suggestion.button), ("larrylawrie", (90, 61)))

    def test_native_suggestion_recovers_the_highlight_when_ocr_drops_the_first_glyph(self):
        vision = TeamVision(("8bit",))
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[252:264, 492:535] = (40, 200, 40)
        rows = {
            "suggestion-title": (("Sugestão de brawler", (505, 152)),),
            "suggestion-question": (("Você gostaria de usar BIT como seu Brawler?", (505, 259)),),
            "suggestion-use": (("USAR", (590, 355)),),
            "suggestion-no": (("NÃO", (420, 355)),),
        }
        with patch.object(vision, "suggestion_dialog_visible", return_value=True), \
                patch.object(vision, "_read", side_effect=lambda image, key, *args, **kwargs: rows[key]), \
                patch("phone_collab.extract_all_text_boxes", return_value=[{"text": "8-BIT", "confidence": .93}]):
            suggestion = vision.suggestion_dialog(image)
        self.assertEqual((suggestion.brawler, suggestion.button), ("8bit", (590, 355)))

    def test_native_suggestion_reads_a_new_target_when_only_one_letter_changes(self):
        vision = TeamVision(("bolt", "colt"))
        first = np.zeros((540, 960, 3), dtype=np.uint8)
        second = first.copy()
        second[253:265, 483:489] = 185
        read = vision._read
        rows = {
            "suggestion-title": (("Sugestão de brawler", (505, 152)),),
            "suggestion-use": (("USAR", (590, 355)),),
            "suggestion-no": (("NÃO", (420, 355)),),
        }

        def read_dialog(image, key, *args, **kwargs):
            if key == "suggestion-question":
                return read(image, key, *args, **kwargs)
            return rows[key]

        questions = [[{"text": f"Você gostaria de usar {name} como seu Brawler?",
                       "box": {"center": (150, 35)}, "confidence": .95}] for name in ("BOLT", "COLT")]
        with patch.object(vision, "suggestion_dialog_visible", return_value=True), \
                patch.object(vision, "_read", side_effect=read_dialog), \
                patch("phone_collab.extract_all_text_boxes", side_effect=questions):
            self.assertEqual(vision.suggestion_dialog(first).brawler, "bolt")
            self.assertEqual(vision.suggestion_dialog(second).brawler, "colt")

    def test_known_dialog_distinguishes_a_matching_name_from_a_matching_tag(self):
        vision = TeamVision(())
        with patch("phone_collab.get_phone_team_decline_button", return_value=(71, 56)), \
                patch.object(vision, "_read", return_value=(("BOT", (60, 40)), ("1", (75, 40)))) as read:
            self.assertEqual(vision.invite(IMAGE).identity(TAG), "unverified")
            read.return_value += (("#Q8Q2JY", (62, 44)),)
            self.assertEqual(vision.invite(IMAGE).identity(TAG), "other")
            read.return_value = (("BOT 1", (62, 40)), (TAG, (62, 44)))
            self.assertEqual(vision.invite(IMAGE).identity(TAG), "verified")
        self.assertEqual(player_tag(" 2g8yrp9 "), TAG)
        with self.assertRaises(ValueError):
            player_tag("BOT 1")

    def test_suggestion_tag_is_taken_from_its_author(self):
        vision = TeamVision(("colt", "shelly"))
        labels = (("BOT 1", (20, 28)), (TAG, (20, 31)), ("Outro sugeriu Colt", (72, 41)))
        with patch.object(vision, "_read", return_value=labels) as read:
            self.assertEqual(vision.suggestion(IMAGE).identity(TAG), "other")
            read.return_value = (((f"BOT 1 {TAG} sugeriu Colt", (72, 41)),))
            self.assertEqual(vision.suggestion(IMAGE).identity(TAG), "verified")
            read.return_value = (("Sugestão de brawler: Shelly", (72, 41)),)
            suggestion = vision.suggestion(IMAGE)
            self.assertEqual((suggestion.identity(TAG), suggestion.brawler), ("unverified", "shelly"))

    def test_only_the_matching_seat_supplies_the_ready_badge(self):
        vision = TeamVision(())
        rows = {"controls": (("Estou pronto", (138, 73)),), "team-left-name": (("BOT 1", (40, 17)),),
                "team-right-name": (("Amigo", (112, 17)),), "team-right-ready": (("Pronto", (113, 50)),)}
        with patch("phone_collab.is_lobby_hud_visible", return_value=True), \
                patch("phone_collab.mask_ratio", return_value=.4), \
                patch.object(vision, "_read", side_effect=lambda _, key, region, **kwargs: rows.get(key, ())):
            self.assertFalse(vision.lobby(IMAGE, TAG).host_ready)
            rows["team-left-ready"] = (("PRONTO", (42, 49)),)
            self.assertTrue(vision.lobby(IMAGE, TAG).host_ready)
            rows["team-left-name"] += (("#Q8Q2JY", (40, 21)),)
            self.assertFalse(vision.lobby(IMAGE, TAG).host)

    def test_empty_team_with_play_still_exposes_its_leave_button(self):
        vision = TeamVision(())
        rows = {"controls": (("Jogar", (138, 73)),), "team-code": (("X222R", (99, 5)),)}
        with patch("phone_collab.is_lobby_hud_visible", return_value=True), \
                patch("phone_collab.mask_ratio", return_value=.4), \
                patch.object(vision, "_read", side_effect=lambda _, key, region, **kwargs: rows.get(key, ())):
            lobby = vision.lobby(IMAGE, TAG, read_seats=False)
        self.assertTrue(lobby.party)
        self.assertEqual(lobby.code, "x222r")
        self.assertIsNotNone(lobby.leave_button)

    def test_room_join_only_submits_the_code_visible_in_the_field(self):
        vision = TeamVision(())
        rows = {"join-value": (("X222R", (54, 23)),),
                "join-submit": (("Entrar", (60, 43)),)}
        with patch("phone_collab.mask_ratio", side_effect=(.98, .98, .52, .01, .09) * 2), \
                patch.object(vision, "_read", side_effect=lambda _, key, region, **kwargs: rows.get(key, ())):
            self.assertEqual(vision.team_join(IMAGE, "x229r").stage, "edit")
            self.assertEqual(vision.team_join(IMAGE, "x222r").stage, "submit")

    def test_power_bonus_receipt_uses_continue_instead_of_starting_a_match(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[181:326, 1060:1610] = (180, 35, 160)
        image[934:1007, 1128:1367] = (230, 125, 35)
        image[934:1007, 1450:1735] = (35, 240, 55)
        with patch("state_finder._confirm_phone_text", side_effect=(True, True)) as read:
            self.assertEqual(get_phone_power_bonus_button(image), (1248, 972))
            self.assertEqual(read.call_args.args[2], {"continuar", "continue"})
        with patch("state_finder._confirm_phone_text", return_value=False):
            self.assertIsNone(get_phone_power_bonus_button(image))


class CollabControlTests(unittest.TestCase):
    def test_telegram_confirms_admissions_without_asking_for_suggestions(self):
        control = CollabControl(TAG)
        suggestion = TeamRequest("suggestion", "BOT 1", brawler="colt")
        self.assertEqual(control.request(suggestion, 1, "verified"), "ignore")
        self.assertEqual(control.request(INVITE, 1, "verified"), "ignore")
        self.assertNotIn("pending", control.status(private=True))
        self.assertIsNone(control.request(INVITE, 1, None))

    def test_explicit_code_is_scoped_and_consumed_once(self):
        control = CollabControl(TAG)
        control.expect_room("xother")
        old = control.room_request()
        control.expect_room("xyydvggb")
        self.assertFalse(control.consume_room(old))
        self.assertEqual(control.expected_room(), "xyydvggb")
        self.assertTrue(control.consume_room(control.room_request()))
        self.assertIsNone(control.expected_room())

    def test_a_changed_request_or_geometry_needs_a_new_single_use_confirmation(self):
        control = CollabControl(TAG)
        self.assertIsNone(control.request(INVITE, 1, None))
        first = control.status(private=True)["pending"]["id"]
        self.assertNotIn("pending", control.status())
        self.assertTrue(control.decide(first, "accept"))
        self.assertIsNone(control.request(INVITE, 2, None))
        second = control.status(private=True)["pending"]["id"]
        self.assertFalse(control.decide(first, "accept"))
        self.assertTrue(control.decide(second, "accept"))
        self.assertEqual(control.request(INVITE, 2, None), "accept")
        self.assertEqual(control.request(INVITE, 2, None), "ignore")

    def test_timeout_and_end_of_run_clear_authority(self):
        control = CollabControl(TAG)
        with patch("collab_control.time.time", return_value=100) as clock:
            control.request(INVITE, 1, None)
            pending = control.status(private=True)["pending"]
            clock.return_value = 131
            self.assertFalse(control.decide(pending["id"], "accept"))
            self.assertEqual(control.request(INVITE, 1, None), "ignore")
            control.clear()
            self.assertNotIn("pending", control.status(private=True))


class CollabGameTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"BORABRAWL_STATE_DIR": str(directory)}))
        self.controller = Mock(game_build="fixture")
        self.runtime = SimpleNamespace(should_stop=lambda: False, should_pause=lambda: False,
                                       finishing_for_battery=False, stopping_at_lobby=False, manual_epoch=0,
                                       launch_if_allowed=lambda action: action(), finish_at_lobby=Mock(),
                                       collab_control=CollabControl(TAG), preferred_mode="brawl-ball",
                                       training_session="fixture", gameplay={})
        queue = [{"brawler": "shelly", "push_until": 1000, "type": "trophies"}]
        stage = SimpleNamespace(states={}, brawlers_pick_data=queue, reward_brawler_check=False,
                                pending_brawler_reselection=False)
        worker = SimpleNamespace(window_controller=self.controller, Stage_manager=stage, lobby_automator=Mock(),
                                 Play=Mock(), match_launch_pending=False)
        self.collab = CollabRotation(worker, self.runtime, queue)
        self.collab.vision = Mock()
        self.collab.vision.invite.return_value = self.collab.vision.suggestion.return_value = None
        self.collab.vision.suggestion_bubble.return_value = self.collab.vision.suggestion_dialog.return_value = None
        self.collab.vision.room_signature.return_value = np.zeros((12, 48), dtype=np.uint8)
        self.collab.vision.crowned_neighbor.return_value = None
        self.collab.vision.room_code.return_value = None
        self.collab.vision.chat_button.return_value = self.collab.vision.chat_close.return_value = None
        self.collab.vision.empty_teammate_seat.return_value = False
        self.collab.vision.confirmed_lobby.return_value = self.collab.vision.result_controls.return_value = None
        self.collab.vision.invited_team_side.return_value = None
        self.collab.vision.ready_seat.return_value = False
        self.collab.vision.leave_prompt.return_value = None
        self.collab.vision.team_join.return_value = self.collab.vision.team_menu_entry.return_value = None
        self.frame_number = 0
        self.solo = TeamLobby(False)
        self.team = TeamLobby(True, host=True, host_ready=True, ready_button=(138, 78),
                              leave_button=(133, 6), code="x222r", host_side="left")

    def frame(self, *, lobby=None, invite=None, suggestion=None, geometry=1, image=IMAGE):
        self.frame_number += 1
        self.controller.latest.return_value = SimpleNamespace(game=image, raw=image, number=self.frame_number,
                                                              geometry=geometry, timestamp=time.time())
        self.collab.vision.invite.return_value = invite
        self.collab.vision.suggestion.return_value = suggestion
        self.collab.vision.lobby.return_value = lobby

    def poll(self, **fields):
        self.frame(**fields)
        return self.collab.launch_next()

    def overlay(self, **fields):
        self.frame(**fields)
        return self.collab.handle_overlay("phone_dialog")

    def test_guest_waits_in_solo_lobby_and_joins_only_on_stable_verified_invite(self):
        self.poll(lobby=self.solo)
        self.poll(lobby=self.solo)
        self.assertEqual(self.runtime.collab_control.status()["phase"], "waiting_invite")
        self.assertFalse(self.collab.stage.queue_persistent)
        self.overlay(invite=INVITE)
        self.controller.click.assert_not_called()
        self.overlay(invite=INVITE)
        self.controller.click.assert_called_once_with(*INVITE.button, delay=.07)
        self.assertGreater(self.collab.join_until, time.monotonic())

    def test_identical_name_with_a_different_tag_uses_mute_and_decline(self):
        stranger = TeamRequest("invite", "BOT 1", "#Q8Q2JY", button=INVITE.button)
        with patch("collab_rotation.dismiss_phone_dialog", return_value=True) as decline:
            self.overlay(invite=stranger)
            self.overlay(invite=stranger)
        decline.assert_called_once()
        self.controller.click.assert_not_called()
        self.assertNotIn("pending", self.runtime.collab_control.status(private=True))

    def test_ocr_name_without_a_tag_never_mutes_the_sender(self):
        worn = TeamRequest("invite", "B0T ?", button=INVITE.button, decline=INVITE.decline)
        with patch("collab_rotation.dismiss_phone_dialog") as mute:
            self.overlay(invite=worn)
            self.overlay(invite=worn)
            self.controller.click.assert_not_called()
            control = self.runtime.collab_control
            pending = control.status(private=True)["pending"]
            self.assertTrue(control.decide(pending["id"], "ignore"))
            self.overlay(invite=worn)
        mute.assert_not_called()
        self.controller.click.assert_called_once_with(*INVITE.decline, delay=.07)

    def test_authorized_code_opens_form_and_types_only_in_the_verified_keyboard(self):
        self.collab.vision.team_menu_entry.return_value = TeamJoinView("open", (54, 33), ())
        for _ in range(3):
            self.poll(lobby=self.solo)
        self.controller.click.assert_not_called()

        self.runtime.collab_control.expect_room("x222r")
        self.poll(lobby=self.solo)
        self.poll(lobby=self.solo)
        self.controller.click.assert_called_once_with(54, 33, delay=.07)
        self.controller.submit_lobby_search.assert_not_called()

        self.collab._room_next_touch = 0
        self.collab.vision.team_join.return_value = TeamJoinView("type", None, ())
        self.overlay()
        self.overlay()
        self.controller.submit_lobby_search.assert_called_once_with("X222R", replace=True)

        self.collab._room_next_touch = 0
        self.collab.vision.team_join.return_value = TeamJoinView("submit", (60, 43), ())
        self.overlay()
        self.overlay()
        self.controller.click.assert_called_with(60, 43, delay=.07)
        self.assertGreater(self.collab._room_submitted_at, 0)

        self.collab.vision.team_join.return_value = None
        self.collab.vision.invited_team_side.return_value = "left"
        self.collab.vision.crowned_neighbor.return_value = "left"
        lobby = replace(self.team, code="x229r", host=False, host_side=None)
        with patch.object(self.collab, "_read_event", return_value=Event("brawl-ball", "Fixture")), \
                patch.object(self.collab, "_select", return_value=False) as select:
            self.poll(lobby=lobby)
            self.poll(lobby=lobby)
        select.assert_called()
        self.assertEqual(self.collab.team_code, self.team.code)

    def test_telegram_approval_does_not_follow_a_dialog_to_a_new_capture(self):
        ambiguous = TeamRequest("invite", "BOT 1", button=INVITE.button, decline=INVITE.decline)
        self.overlay(invite=ambiguous)
        self.overlay(invite=ambiguous)
        pending = self.runtime.collab_control.status(private=True)["pending"]
        self.assertTrue(self.runtime.collab_control.decide(pending["id"], "accept"))
        self.overlay(invite=ambiguous, geometry=2)
        self.overlay(invite=ambiguous, geometry=2)
        new = self.runtime.collab_control.status(private=True)["pending"]
        self.assertNotEqual(pending["id"], new["id"])
        self.controller.click.assert_not_called()

    def test_invited_lobby_keeps_the_verified_join_if_the_host_label_is_unreadable(self):
        self.collab.join_until = time.monotonic() + 15
        self.collab.vision.invited_team_side.return_value = "left"
        self.collab.vision.crowned_neighbor.return_value = "left"
        partial = replace(self.team, host=False, host_side=None, host_ready=False)
        foreign = replace(partial, host_tag="#DIFFERENT")
        self.poll(lobby=foreign)
        self.poll(lobby=foreign)
        self.assertIsNone(self.collab.party)
        with patch.object(self.collab, "_read_event", return_value=Event("knockout", "Fixture")), \
                patch.object(self.collab, "_select") as select:
            self.poll(lobby=partial)
            self.poll(lobby=partial)
        select.assert_called_once()
        self.assertEqual(self.collab.team_code, partial.code)
        self.controller.click.assert_not_called()

    def test_waits_for_supported_event_and_host_readiness_then_reserves_once(self):
        self.collab.join_until = time.monotonic() + 15
        self.collab.selected = "shelly"
        unready = TeamLobby(True, host=True, ready_button=self.team.ready_button, code=self.team.code, host_side="left")
        with patch.object(self.collab, "_read_event", return_value=None) as reader:
            self.poll(lobby=unready)
            self.poll(lobby=unready)
            self.assertEqual(self.runtime.collab_control.status()["phase"], "unsupported_event")
            reader.return_value = Event("brawl-ball", "Fixture")
            self.poll(lobby=unready)
            self.poll(lobby=unready)
            self.controller.click.assert_not_called()
            self.poll(lobby=self.team)
            self.assertTrue(self.poll(lobby=self.team))
            self.assertFalse(self.poll(lobby=self.team))
        self.assertEqual(self.collab.queue_attempt["profile"], "collab")
        self.assertNotIn("training_round", self.collab.queue_attempt)
        self.assertEqual(self.collab.in_flight.mode, "brawl-ball")
        self.controller.click.assert_called_once_with(*self.team.ready_button, delay=.07)
        self.assertFalse(self.collab._play_again(self.collab.in_flight, {}))

    def test_stop_must_see_the_solo_lobby_after_leaving_party(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.runtime.stopping_at_lobby = True
        self.poll(lobby=self.team)
        self.poll(lobby=self.team)
        self.controller.click.assert_called_once_with(*self.team.leave_button, delay=.07)
        self.runtime.finish_at_lobby.assert_not_called()
        self.poll(lobby=self.solo)
        self.poll(lobby=self.solo)
        self.runtime.finish_at_lobby.assert_called_once()

    def test_missing_host_ocr_during_switch_retains_authorized_room(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab.host_seen_at = time.monotonic() - 30
        cropped = replace(self.team, code=None, host=False, host_side=None, host_ready=False)
        for lobby in (cropped, cropped, cropped):
            self.assertFalse(self.poll(lobby=lobby))
        self.assertEqual(self.collab.party, "party")
        self.controller.click.assert_not_called()
        self.assertNotIn("pending", self.runtime.collab_control.status(private=True))

    def test_confirmed_host_remains_actionable_when_two_seat_room_has_an_occluded_name(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab._host_side = "left"
        self.collab._host_label = np.zeros((12, 36), dtype=np.uint8)
        self.collab._checked_room = 1, self.collab.vision.room_signature.return_value, None
        self.collab.vision.crowned_neighbor.return_value = "left"
        self.collab.vision.empty_teammate_seat.return_value = True
        obscured = replace(self.team, host=False, host_side=None)
        self.frame(lobby=obscured)
        frame = self.controller.latest()
        self.collab._team_seen = "party", frame.geometry, frame.timestamp
        self.assertEqual(self.collab._suggestion_host_side(frame, obscured), "left")
        self.collab.vision.empty_teammate_seat.return_value = False
        self.assertIsNone(self.collab._suggestion_host_side(frame, obscured))

    def test_game_ready_is_never_canceled_on_missing_event_or_host_reading(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab.schedule.launch(MatchSlot("shelly", "brawl-ball"))
        ready = replace(self.team, ready_button=None, unready_button=(138, 78), host=False, host_side=None)
        self.frame(lobby=ready)
        with patch.object(self.collab, "_read_event", return_value=None) as read_event:
            self.assertFalse(self.collab._lobby_after_ready(self.controller.latest(), ready))
        read_event.assert_not_called()
        self.controller.click.assert_not_called()
        self.assertIsNotNone(self.collab.in_flight)

    def test_team_chat_clicks_native_suggestion_before_using_the_modal(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab.selected = "shelly"
        self.frame(lobby=self.team)
        self.collab._chat = ChatVisit("party", 1, time.monotonic(), (), True)
        self.collab.vision.chat_close.return_value = (60, 9)
        self.collab.vision.chat_suggestion.return_value = ChatSuggestion((28, 62), IMAGE)
        self.collab.vision.chat_portrait_brawler.return_value = "barley"
        self.assertTrue(self.collab._handle_team_chat(self.controller.latest()))
        self.controller.click.assert_called_once_with(28, 62, delay=.045)
        self.assertTrue(self.collab._chat.card_tapped)
        self.assertEqual(self.collab._opened_suggestion[0], "party")

    def test_host_can_switch_events_after_a_result_without_recreating_the_party(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab.selected = "shelly"
        self.frame(lobby=self.team)

        def settle(record, _adaptive):
            slot = self.collab.schedule.accept(record)
            self.assertEqual(slot.mode, "brawl-ball")
            saved = self.collab._settle_queue({**record, "confirmed": True, "trophies_observed": True, "trophy_delta": 8})
            self.collab.publish(last_attempt=saved["attempt_id"])

        with patch.object(self.collab, "_read_event", return_value=Event("brawl-ball", "Fixture")) as reader:
            self.assertTrue(self.collab._ready(self.controller.latest(), reader.return_value, "left", self.team.ready_button))
            with patch.object(UsbRotation, "result", side_effect=settle):
                self.collab.result({"brawler": "shelly", "result": "victory"}, None)
            self.assertEqual(self.collab.review.rows[-1]["trophy_delta"], 8)
            reader.return_value = Event("knockout", "Outro mapa")
            self.poll(lobby=self.team)
            self.assertTrue(self.poll(lobby=self.team))
        self.assertEqual(self.collab.party, "party")
        self.assertEqual(self.collab.in_flight.mode, "knockout")

    def test_replay_vote_reserves_new_attempt_and_previous_result_cannot_settle_it(self):
        self.collab.party, self.collab.selected = "verified", "shelly"
        self.collab.event = Event("brawl-ball", "Fixture")
        slot = MatchSlot("shelly", "brawl-ball")
        self.frame(lobby=self.team)
        now = time.monotonic()
        self.collab._post_match = PostMatch(1, "verified", now, host_seat=2, receipt_at=now)
        self.collab.vision.result_controls.return_value = TeamResult("receipt", (146, 80), (115, 80), "replay")
        self.assertTrue(self.collab._play_again(slot, {}))
        self.controller.click.assert_called_once_with(115, 80, delay=.04)
        self.assertEqual(self.collab.in_flight, slot)
        self.assertTrue(self.collab.replayed)
        self.assertFalse(self.collab.match_visible)
        self.assertFalse(self.collab.queue_attempt["started"])
        self.collab.handle_overlay("end_victory")
        self.controller.click.assert_called_once()

    def test_receipt_leaves_immediately_after_host_declines(self):
        self.collab.party, self.collab.selected = "verified", "shelly"
        self.frame(lobby=self.team)
        self.collab._post_match = PostMatch(1, "verified", time.monotonic(), host_seat=2)
        self.collab.vision.result_controls.return_value = TeamResult("receipt", (146, 80), (115, 80), "leave")
        self.collab._play_again(MatchSlot("shelly", "brawl-ball"), {})
        self.controller.click.assert_called_once_with(146, 80, delay=.04)
        self.assertIsNone(self.collab.in_flight)

    def test_receipt_waits_briefly_and_leaves_if_only_a_teammate_votes(self):
        self.collab.party, self.collab.selected = "verified", "shelly"
        self.frame(lobby=self.team)
        post = PostMatch(1, "verified", time.monotonic(), host_seat=2)
        self.collab._post_match = post
        self.collab.vision.result_controls.return_value = TeamResult("receipt", (146, 80), (115, 80))
        self.collab._play_again(MatchSlot("shelly", "brawl-ball"), {})
        self.controller.click.assert_not_called()
        post.receipt_at -= HOST_REPLAY_WINDOW + .1
        self.collab.handle_overlay("end_victory")
        self.controller.click.assert_called_once_with(146, 80, delay=.04)

    def test_unknown_suggestion_never_opens_a_confirmation_in_a_team(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        suggestion = TeamRequest("suggestion", "BOT 1", brawler="colt", decline=(65, 57))
        self.overlay(lobby=self.team, suggestion=suggestion)
        self.overlay(lobby=self.team, suggestion=suggestion)
        self.assertNotIn("pending", self.runtime.collab_control.status(private=True))
        self.controller.click.assert_called_once_with(65, 57, delay=.07)

    def test_suggestion_from_a_guest_is_not_applied(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        guest = TeamRequest("suggestion", "Outro", "#Q8Q2JY", brawler="colt")
        with patch.object(self.collab, "_select_suggestion") as select:
            self.overlay(lobby=self.team, suggestion=guest)
            self.overlay(lobby=self.team, suggestion=guest)
            select.assert_not_called()
            self.collab._retry_dialog_at = 0
            host = TeamRequest("suggestion", "BOT 1", TAG, brawler="colt")
            self.overlay(lobby=self.team, suggestion=host)
            self.overlay(lobby=self.team, suggestion=host)
            self.assertEqual(select.call_args.args[1], host)

    def test_native_suggestion_retries_a_touch_without_losing_its_author(self):
        self.collab.party = "verified-party"
        self.collab.selected = "shelly"
        self.collab.vision.suggestion_dialog_visible.return_value = True
        self.collab.vision.suggestion_controls.return_value = ((90, 70), (60, 70))
        self.collab.vision.suggestion_brawler.return_value = "poco"
        self.collab._opened_suggestion = (self.collab.party, 1, time.monotonic() + 20,
                                          np.zeros((26, 18, 3), dtype=np.uint8), False)
        self.assertEqual(self.collab.classify("match", IMAGE), "phone_dialog")
        self.controller.click.side_effect = (False, True)
        self.overlay()
        self.overlay()
        self.assertIsNone(self.collab._handled)
        self.collab.vision.suggestion_brawler.assert_not_called()
        self.collab._retry_dialog_at = 0
        self.overlay()
        self.assertEqual(self.collab._native_selection[0], "poco")
        self.assertIsNotNone(self.collab._opened_suggestion)
        self.assertEqual(self.collab.classify("match", IMAGE), "phone_dialog")
        self.collab.vision.suggestion_dialog_visible.return_value = False
        self.overlay()
        self.assertIsNone(self.collab._opened_suggestion)
        self.assertIsNone(self.collab.classify("match", IMAGE))

    def test_native_suggestion_uses_the_button_before_trying_to_read_the_name(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.collab.selected = "shelly"
        self.collab.vision.suggestion_controls.return_value = ((90, 70), (60, 70))
        self.collab.vision.suggestion_dialog_visible.return_value = True
        self.frame(lobby=self.team)
        before = self.collab._lobby_brawler_preview(self.controller.latest())
        self.collab._opened_suggestion = (self.collab.party, 1, time.monotonic() + 20, before, False)

        def unreadable(_image):
            self.controller.click.assert_called_once_with(90, 70, delay=.07)
            return None

        self.collab.vision.suggestion_brawler.side_effect = unreadable
        self.assertTrue(self.overlay())
        self.assertIsNone(self.collab._native_selection[0])
        self.collab.vision.suggestion_dialog_visible.return_value = False
        self.overlay()
        switched = IMAGE.copy()
        switched[23:66, 76:97] = (197, 135, 30)
        with patch.object(self.collab, "_select") as select, patch.object(self.collab, "_ready") as ready:
            for _ in range(4):
                self.poll(lobby=self.team, image=switched)
            select.assert_not_called()
            ready.assert_not_called()
        self.assertIsNone(self.collab.selected)
        self.assertEqual(self.runtime.collab_control.status()["phase"], "brawler_unavailable")

    def test_expired_native_suggestion_closes_without_changing_brawlers(self):
        self.collab.party = "verified-party"
        self.collab.selected = "shelly"
        self.collab.vision.suggestion_dialog_visible.return_value = True
        self.collab.vision.suggestion_close.return_value = (115, 25)
        self.collab._opened_suggestion = (self.collab.party, 1, time.monotonic() - 1,
                                          np.zeros((26, 18, 3), dtype=np.uint8), True)
        self.assertTrue(self.overlay())
        self.controller.click.assert_called_once_with(115, 25, delay=.07)
        self.assertIsNone(self.collab._opened_suggestion)
        self.assertEqual(self.collab.selected, "shelly")

    def test_native_suggestion_checks_the_center_brawler_before_using_the_picker(self):
        self.collab.party, self.collab.team_code = "party", self.team.code
        self.frame(lobby=self.team)
        before = self.collab._lobby_brawler_preview(self.controller.latest())
        self.collab._native_selection = "bolt", before, time.monotonic() + 5
        switched = IMAGE.copy()
        switched[23:66, 76:97] = (197, 135, 30)
        with patch.object(self.collab, "_select") as select:
            self.poll(lobby=self.team)
            self.poll(lobby=self.team)
            self.poll(lobby=self.team, image=switched)
            select.assert_not_called()
            self.poll(lobby=self.team, image=switched)
            select.assert_called_once_with("bolt", suggested=True, confirmed_lobby=self.controller.latest())

    def test_manual_team_requires_confirmation_bound_to_its_code(self):
        team = TeamLobby(True, host=True, ready_button=(138, 78), leave_button=(133, 6), code="x222r",
                         host_side="left", host_has_crown=True)
        for _ in range(2):
            self.frame(lobby=team)
            self.assertTrue(self.collab.handle_overlay("lobby"))
        request = self.runtime.collab_control.status(private=True)["pending"]
        self.assertEqual(request["room_code"], "X222R")
        self.assertIsNone(self.collab.party)
        self.assertTrue(self.runtime.collab_control.decide(request["id"], "accept"))
        self.frame(lobby=team)
        self.collab.handle_overlay("lobby")
        self.assertEqual(self.collab.team_code, "x222r")
        self.controller.click.assert_not_called()

    def test_failed_suggestion_keeps_previous_target_and_notifies_the_owner(self):
        self.collab.selected = "shelly"
        with patch.object(self.collab, "_verify_brawler", return_value=False):
            self.assertFalse(self.collab._select("colt", suggested=True))
        self.assertEqual(self.collab.preferred_brawler, "shelly")
        self.assertEqual([row["brawler"] for row in self.collab.stage.brawlers_pick_data], ["shelly"])
        self.assertIn("Colt", self.runtime.collab_control.status(private=True)["notification"]["text"])


class CollabPanelTests(unittest.TestCase):
    def test_local_request_credentials_are_required(self):
        pair = {"token": "1234:" + "Z" * 24, "chat": 42}
        request = SimpleNamespace(headers={})
        with patch("circuit_policy.read_json", return_value=pair):
            with self.assertRaises(web.HTTPForbidden):
                Panel.require_telegram(request)
            request.headers[TELEGRAM_LOCAL_HEADER] = telegram_local_key(pair)
            Panel.require_telegram(request)
            pair["chat"] = 43
            with self.assertRaises(web.HTTPForbidden):
                Panel.require_telegram(request)

    def test_switch_before_configuration_leaves_current_match_running(self):
        session = object.__new__(Session)
        session._lock, session.closing = RLock(), Flag()
        session._selection_pending = session._charge_wait = False
        session.dashboard, session._collab_tag = True, None
        session._control_revision = "test"
        session.run = Mock(phase="running")
        with self.assertRaisesRegex(Conflict, "Vincule"):
            session.select_gameplay({"profile": "collab", "revision": session.control_revision()})
        session.run.request_stop_at_lobby.assert_not_called()

    def test_configuration_persists_tag_and_invalidates_old_buttons(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        session = object.__new__(Session)
        session._lock, session.closing = RLock(), Flag()
        session._selection_pending = session._charge_wait = False
        session.dashboard, session._collab_tag = True, None
        session._control_revision, session._profile = "test", "queue"
        session._collab_path, session.run = root / "collab.json", None
        revision = session.control_revision()
        self.assertEqual(session.configure_collab({"tag": TAG.lower(), "revision": revision}), {"configured": True})
        self.assertEqual(read_json(session._collab_path), {"tag": TAG})
        with self.assertRaises(Conflict):
            session.configure_collab({"tag": "#AAA", "revision": revision})

    def test_fresh_expected_lobby_wait_does_not_trigger_watchdog(self):
        status = {"phase": "running", "profile": "collab", "phone": "ready",
                  "gameplay": {"collab": {"phase": "waiting_host", "observed_at": 100}}}
        frame = {"body": "0a", "clock": "0a"}
        self.assertFalse(observe(status, {}, frame, 102))
        self.assertTrue(observe(status, {}, frame, 105))
        self.assertTrue(observe(status, {}, None, 102))

    def test_collab_reopens_a_dead_game_even_if_usb_capture_stays_connected(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"BORABRAWL_STATE_DIR": root}))
        phone = Mock(usb_state=Mock(return_value="device"), capture_ready=Mock(return_value=True),
                     ensure_display_dark=Mock(side_effect=[False, True]), is_locked=Mock(return_value=False),
                     game_process_exists=Mock(return_value=False), open_game=Mock(return_value=True))
        session = Session(phone, dashboard=True)
        session._profile, session._collab_tag, session._game_opened = "collab", TAG, True
        session._start_run = Mock()
        session._circuit_can_queue = Mock(return_value=True)
        session.run = Mock(phase="running", stopping_at_lobby=False, waiting_for_relaunch_video=False,
                           should_stop=Mock(return_value=False))

        session.refresh_phone()
        self.assertTrue(session._circuit_start)
        session.run.request_stop.assert_called_once()
        phone.open_game.assert_not_called()

        session.run.phase = "stopped"
        session.refresh_phone()
        phone.open_game.assert_called_once()
        phone.wake.assert_not_called()
        session._start_run.assert_called_once()
        self.assertFalse(session._circuit_start)


class CollabTelegramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.bot = TelegramPanel(None, root, root, None)
        self.bot.pair = {"token": "1234:" + "Z" * 24, "chat": 42}
        save_json(root / "telegram.json", self.bot.pair)
        self.bot.telegram = AsyncMock()
        self.bot.send = AsyncMock()
        self.bot.panel = AsyncMock()
        self.bot.status = AsyncMock(return_value={"phase": "stopped", "control_revision": "rev", "collab_configured": True})

    @staticmethod
    def callback(data, sender=42):
        return {"callback_query": {"id": "clicked", "data": data, "from": {"id": sender},
                                   "message": {"chat": {"id": 42, "type": "private"}}}}

    async def test_jogo_starts_collab_in_one_tap_when_stopped(self):
        await self.bot.show("game")
        buttons = self.bot.send.call_args.args[1][0]
        self.assertEqual([item["text"] for item in buttons], ["Prestígio 1", "Collab", "Circuito Top 3"])
        self.bot.panel.return_value = {"phase": "starting"}
        await self.bot.handle(self.callback(buttons[1]["callback_data"]))
        await asyncio.wait_for(self.bot.action, 1)
        self.bot.panel.assert_awaited_once_with("/api/bot/selection", body={"profile": "collab", "selection": "collab",
                                                                          "revision": "rev"}, timeout=315)

    async def test_room_code_queues_an_automatic_join_in_the_running_game(self):
        self.bot.status.return_value = {"phase": "running", "control_revision": "rev"}
        await self.bot.collab_command(["equipe", "X222R"])
        self.bot.panel.assert_awaited_once_with("/api/telegram/collab/team", body={"code": "X222R", "revision": "rev"})
        self.assertIn("vai entrar pelo jogo", self.bot.send.call_args.args[0])

    async def test_private_approval_notifies_once_and_rejects_another_sender(self):
        pending = {"id": "request123", "kind": "invite", "expires_at": time.time() + 30}
        self.bot.panel.return_value = {"pending": pending, "revision": "rev"}
        await self.bot.notify_collab()
        await self.bot.notify_collab()
        self.bot.send.assert_awaited_once()
        self.bot.panel.reset_mock()
        await self.bot.handle(self.callback("cb:request123:accept", sender=17))
        self.bot.panel.assert_not_awaited()
        await self.bot.handle(self.callback("cb:request123:accept"))
        self.bot.panel.assert_awaited_once_with(COLLAB_REQUEST, body={"id": "request123", "decision": "accept", "revision": "rev"})
        await self.bot.handle(self.callback("cb:request123:accept"))
        self.bot.panel.assert_awaited_once()
