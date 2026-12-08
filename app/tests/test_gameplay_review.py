from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from brawl_ball_catalog import load_catalog
from brawl_ball_combat import APPROACH_FOR_ATTACK
from brawl_ball_vision import CombatFrame, Fighter
from circuit_rules import BOUNTY, GEMS, HEIST, KNOCKOUT
from gameplay_review import BALL, CANDIDATE, QUALITY_CAMPAIGN, TRIO, MatchReview, MatchSlot, Rotation, comparison, validation_results
from phone_super import CHARGING, READY, UNKNOWN, SuperCharge, read_super_button, read_super_charges
from showdown_trio import decide_trio, visible_cubes
from tools.review_gameplay import summary
from usb_events import Event, EventMenu


class SuperChargeTests(unittest.TestCase):
    def test_visible_charge_confirms_once_after_two_distinct_charging_frames(self):
        charge = SuperCharge()
        charge.observe(READY, 10)
        self.assertTrue(charge.may_cast(10, 0.6))
        charge.sent(10.1, "jump", True)
        self.assertIsNone(charge.observe(UNKNOWN, 10.3))
        self.assertFalse(charge.may_cast(10.3, 0.6))
        self.assertIsNone(charge.observe(CHARGING, 10.4))
        self.assertIsNone(charge.observe(CHARGING, 10.4))
        self.assertEqual(charge.observe(CHARGING, 10.7), "jump")
        self.assertIsNone(charge.observe(CHARGING, 11))
        self.assertEqual(charge.counts["consumed"], 1)

    def test_still_ready_can_retry_once_and_becomes_unconfirmed(self):
        charge = SuperCharge()
        charge.observe(READY, 10)
        charge.sent(10, "intercept", True)
        self.assertFalse(charge.may_cast(10.99, 0.5))
        charge.observe(READY, 11)
        self.assertTrue(charge.may_cast(11, 0.5))
        charge.sent(11, "intercept", True)
        charge.observe(READY, 14)
        self.assertFalse(charge.may_cast(14, 0.5))
        self.assertEqual(charge.counts["opportunities"], 1)
        self.assertEqual(charge.counts["retries"], 1)
        self.assertEqual(charge.counts["unconfirmed"], 1)

    def test_two_charge_super_confirms_first_use_without_emptying_button(self):
        charge = SuperCharge()
        charge.observe(READY, 10.0, stocks=2)
        charge.observe(READY, 10.1, stocks=2)
        charge.sent(10.2, "first roll", True)
        self.assertIsNone(charge.observe(READY, 10.5, stocks=1))
        self.assertIsNone(charge.observe(READY, 10.5, stocks=1))
        self.assertEqual(charge.observe(READY, 10.6, stocks=1), "first roll")
        self.assertFalse(charge.may_cast(10.7, 0.6))
        self.assertTrue(charge.may_cast(10.9, 0.6))
        charge.sent(10.9, "second roll", True)
        self.assertIsNone(charge.observe(CHARGING, 11.0))
        self.assertEqual(charge.observe(CHARGING, 11.1), "second roll")
        self.assertEqual(charge.counts["consumed"], 2)
        self.assertEqual(charge.counts["charges"], 2)

    def test_numeric_super_badge_uses_capacity_from_catalog(self):
        capacity = load_catalog().get("Darryl").super_charges
        self.assertEqual(capacity, 2)
        view = np.zeros((456, 960, 3), np.uint8)
        view[348:352, 662:669] = 249
        view[352:361, 665:669] = 249
        self.assertEqual(read_super_charges(view, capacity), 1)
        view[348:361, 662:669] = 0
        view[348:352, 662:670] = 249
        view[352:355, 667:670] = 249
        view[355:358, 662:669] = 249
        view[358:361, 662:670] = 249
        self.assertEqual(read_super_charges(view, capacity), 2)
        self.assertIsNone(read_super_charges(view, load_catalog().get("Shelly").super_charges))

    def test_button_requires_center_and_rim(self):
        blank = np.zeros((540, 960, 3), np.uint8)
        warm = blank.copy()
        cv2.ellipse(warm, (666, 389), (33, 39), 0, 0, 360, (146, 32, 9), -1)
        cv2.ellipse(warm, (666, 389), (26, 32), 0, 0, 360, (254, 180, 10), -1)
        cv2.ellipse(warm, (666, 389), (10, 12), 0, 0, 360, (255, 241, 222), -1)
        cv2.circle(warm, (662, 389), 4, (150, 14, 5), -1)
        cv2.circle(warm, (671, 389), 4, (150, 14, 5), -1)
        blue = blank.copy()
        cv2.ellipse(blue, (666, 389), (33, 39), 0, 0, 360, (25, 35, 54), -1)
        cv2.ellipse(blue, (666, 389), (26, 32), 0, 0, 360, (49, 88, 164), -1)
        cv2.ellipse(blue, (666, 389), (10, 12), 0, 0, 360, (170, 212, 247), -1)
        cv2.ellipse(blue, (666, 389), (31, 36), 0, 20, 125, (250, 188, 15), 4)
        for frame, state in [(warm, READY), (blue, CHARGING), (blank, UNKNOWN),
                             (np.full_like(blank, (244, 181, 13)), UNKNOWN)]:
            self.assertEqual(read_super_button(cv2.resize(frame, (960, 456))), state)


class RotationAndReviewTests(unittest.TestCase):
    def test_verified_trophy_adjustment_changes_the_balance_without_adding_a_game(self):
        match = {"mode": BALL, "brawler": "edgar", "result": "victory", "confirmed": True,
                 "criteria": QUALITY_CAMPAIGN, "validation": True, "attempt_id": "played", "own_goals": 0,
                 "revision": CANDIDATE, "policy": "candidate", "trophies_observed": True, "trophy_delta": 10}
        adjustment = {"mode": BALL, "brawler": "edgar", "trophy_adjusts": "played", "trophy_delta": 13}
        rows = [match, adjustment]
        report = validation_results(rows, quality=True)[MatchSlot("edgar", BALL)]
        self.assertEqual((report["confirmed_games"], report["trophy_delta"], report["qualifying"]), (1, 13, 0))
        review = Mock(rows=rows)
        self.assertEqual((summary(review)[BALL]["games"], summary(review)[BALL]["signed_trophies"]), (1, 13))

    def test_validation_counts_only_confirmed_wins_for_each_brawler_and_mode(self):
        ball = MatchSlot("elprimo", BALL)
        trio = MatchSlot("elprimo", TRIO)
        untouched = MatchSlot("poco", TRIO)
        win = {**self.record("victory", "candidate"), "validation": True}
        first = {**win, "mode": TRIO, "result": "1st"}
        second = {**first, "result": "2nd", "trophy_delta": -2}
        unknown = {**win, "result": None, "confirmed": False, "trophies_observed": False}
        rows = [
            win, win, unknown, {**win, "result": "draw"},
            {**win, "revision": "older"}, {**win, "policy": "reference"},
            {**win, "validation": False},
            first, first, second, first,
            win, win, win, {**win, "result": "defeat", "trophy_delta": -4},
        ]

        reports = validation_results(rows, (ball, trio, untouched))

        self.assertEqual((reports[ball]["best"], reports[ball]["current"], reports[ball]["wins"]), (3, 0, 5))
        self.assertEqual((reports[ball]["matches"], reports[ball]["unknown"], reports[ball]["trophy_delta"]), (8, 1, 20))
        self.assertEqual((reports[trio]["best"], reports[trio]["current"], reports[trio]["losses"]), (2, 0, 1))
        self.assertEqual(reports[trio]["trophy_delta"], 10)
        self.assertEqual(reports[untouched]["matches"], 0)

    def test_rotation_counts_only_matching_results_and_preserves_order(self):
        rotation = Rotation(("shelly", "elprimo"), BALL)
        roster = {"shelly", "elprimo"}
        sequence = []
        for _ in range(4):
            slot = rotation.choose(roster)
            sequence.append(slot)
            for index in range(3):
                rotation.launch(slot)
                self.assertEqual(rotation.accept({"brawler": slot.brawler,
                                                  "result": "victory" if slot.mode == BALL else "1st"}), slot)
                self.assertIsNone(rotation.accept({"brawler": slot.brawler, "result": "victory"}))
        self.assertEqual(sequence, [MatchSlot(name, mode) for name in ("shelly", "elprimo") for mode in (BALL, TRIO)])

    def test_unavailable_mode_never_increments_the_other_modes_block(self):
        rotation = Rotation(("elprimo", "poco"), BALL)
        missing = rotation.choose({"elprimo", "poco"})
        for _ in range(3):
            rotation.launch(MatchSlot("elprimo", TRIO))
            rotation.accept({"brawler": "elprimo", "result": "2nd"})
        self.assertNotIn(missing, rotation.completed)
        self.assertEqual(rotation.choose({"elprimo", "poco"}), MatchSlot("poco", BALL))

    @staticmethod
    def record(result, policy, mode=BALL, **metadata):
        return {"mode": mode, "brawler": "elprimo", "power": 3, "map": "Futebol ensolarado",
                "started_trophies": 215, "trophy_delta": 4, "trophies_observed": True, "confirmed": True,
                "result": result, "revision": CANDIDATE, "policy": policy, "useful_actions": 2, **metadata}

    def test_rollback_is_per_mode_and_survives_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matches.jsonl"
            review = MatchReview(path)
            review.append(self.record("3rd", "candidate", TRIO))
            review.append(self.record("defeat", "candidate"))
            review.append(self.record("4th", "candidate", TRIO))
            review = MatchReview(path)
            self.assertTrue(review.rolled_back(TRIO))
            self.assertFalse(review.rolled_back(BALL))
            self.assertEqual(review.policy(MatchSlot("elprimo", TRIO), "Futebol ensolarado"), "reference")

    def test_promotion_needs_fifteen_comparable_confirmed_matches(self):
        reference = self.record("defeat", "reference")
        candidate = self.record("victory", "candidate", useful_actions=4)
        self.assertFalse(comparison([reference, candidate] * 14, BALL)["promote"])
        self.assertTrue(comparison([reference, candidate] * 15, BALL)["promote"])
        self.assertFalse(comparison([reference, {**candidate, "power": 4}] * 15, BALL)["promote"])
        self.assertFalse(comparison([reference, {**candidate, "trophies_observed": False}] * 15, BALL)["promote"])

    def test_result_without_starting_trophies_is_saved_without_a_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matches.jsonl"
            review = MatchReview(path)
            row = self.record("victory", "candidate", started_trophies=None)
            self.assertEqual(review.append(row)["matches_per_policy"], 0)
            self.assertEqual(MatchReview(path).rows, [row])

    def test_validation_preserves_recent_win_loss_and_qualifying_replays_for_each_slot(self):
        review = MatchReview(Path("unused/matches.jsonl"))
        older = self.record("victory", "candidate", completed_at=1, criteria=QUALITY_CAMPAIGN, own_goals=1)
        win = {**older, "completed_at": 2, "own_goals": 0}
        loss = {**older, "completed_at": 3, "result": "defeat"}
        third = {**older, "completed_at": 4, "mode": TRIO, "result": "3rd"}
        review.rows = [older, win, loss, third]
        with patch("gameplay_review._REPLAY_WORKER.submit") as submit:
            review.save_replay(third, {"result": (None, {})}, proof_times=(8,))
        self.assertEqual(submit.call_args.args[-1], {"1000", "2000", "3000", "4000", "8000"})

    def test_event_selection_verifies_trio_in_lobby_after_group_choice(self):
        screenshot = np.zeros((540, 960, 3), np.uint8)
        phone = Mock()
        phone.screenshot.return_value = screenshot
        menu = EventMenu(phone, lambda: False)
        menu._wait = Mock(return_value=True)
        choice = lambda name: [{"text": name, "confidence": 0.90, "box": {"center": (420, 250)}}]
        trophy_tab = [{"text": "TROFÉUS", "confidence": 0.96, "box": {"center": (882, 49)}}]
        with (patch("usb_events.is_in_lobby", side_effect=[True, False, False, True]),
              patch("usb_events.extract_all_text_boxes", side_effect=[trophy_tab, choice("COMBATE"), choice("TRzO")]),
              patch("usb_events.lobby_event", return_value=Event(TRIO, "Cruzando a costa"))):
            event = menu.select(TRIO, Event(BALL))
        self.assertEqual(event, Event(TRIO, "Cruzando a costa"))
        self.assertEqual(phone.click.call_count, 4)
        self.assertEqual(phone.click.call_args_list[1].args, (504, 514))
        phone.android_back.assert_not_called()

    def test_compact_ball_card_still_requires_lobby_confirmation(self):
        screenshot = np.zeros((540, 960, 3), np.uint8)
        phone = Mock()
        phone.screenshot.return_value = screenshot
        menu = EventMenu(phone, lambda: False)
        menu._wait = Mock(return_value=True)
        card = [{"text": "FUwe-BRAWL", "confidence": 0.23, "box": {"center": (832, 150)}}]
        for current in (TRIO, BALL):
            with (patch("usb_events.is_in_lobby", side_effect=[True, False, True]),
                  patch("usb_events._trophy_tab", return_value=(504, 514)),
                  patch("usb_events.extract_all_text_boxes", return_value=card),
                  patch("usb_events.lobby_event", return_value=Event(current))):
                result = menu.select(BALL, Event(TRIO))
            self.assertEqual(result, Event(BALL) if current == BALL else None)

    def test_event_search_reuses_verified_lobby_after_absent_variants(self):
        screenshot = np.zeros((456, 960, 3), np.uint8)
        phone = Mock()
        phone.screenshot.return_value = screenshot
        menu = EventMenu(phone, lambda: False)
        menu._wait = Mock(return_value=True)
        card = [{"text": "Nocaute 5x5", "confidence": .98, "box": {"center": (160, 120)}}]
        with (patch("usb_events.is_in_lobby", side_effect=[True, False, False, False, False]),
              patch("usb_events._trophy_tab", return_value=(428, 435)),
              patch("usb_events.extract_all_text_boxes", return_value=card),
              patch("usb_events.lobby_event", side_effect=[None, Event(BALL)])):
            result = menu.select_any(("knockout", "bounty", BALL), Event(BALL))
        self.assertEqual(result, Event(BALL))
        self.assertEqual(menu.unavailable, {"knockout", "bounty"})
        self.assertEqual(phone.swipe.call_count, 2)
        phone.android_back.assert_called_once()

    def test_ranked_event_search_chooses_the_best_visible_fallback_without_reopening(self):
        lobby, earlier, last = [np.full((456, 960, 3), color, np.uint8) for color in (0, 60, 120)]
        phone = Mock()
        phone.screenshot.side_effect = [lobby, earlier, earlier, last, last, last, last, earlier, lobby]
        menu = EventMenu(phone, lambda: False)
        menu._transition = Mock(return_value=True)

        def cards(frame):
            text = "CAÇA-ESTRELAS" if frame is earlier else "FUTE-BRAWL"
            return [{"text": text, "confidence": .98, "box": {"center": (420, 220)}}]

        with (patch("usb_events.is_in_lobby", side_effect=lambda frame: not frame.any()),
              patch("usb_events._trophy_tab", return_value=None),
              patch("usb_events._carousel_text", side_effect=cards),
              patch("usb_events.lobby_event", return_value=Event(BOUNTY, "Caverna Seca"))):
            event = menu.select_any((GEMS, BOUNTY, BALL, KNOCKOUT), Event(KNOCKOUT), ranked=True)
        self.assertEqual(event, Event(BOUNTY, "Caverna Seca"))
        self.assertEqual(menu.unavailable, {GEMS})
        self.assertEqual(phone.click.call_count, 2)
        self.assertEqual(phone.click.call_args.args, (420, 220))
        self.assertLess(phone.swipe.call_args.args[0], phone.swipe.call_args.args[2])
        phone.android_back.assert_not_called()

    def test_ranked_event_search_skips_a_mode_with_a_countdown(self):
        lobby = np.zeros((456, 960, 3), np.uint8)
        carousel = np.full_like(lobby, 60)
        phone = Mock()
        phone.screenshot.side_effect = [lobby, carousel, carousel, lobby]
        menu = EventMenu(phone, lambda: False)
        menu._transition = Mock(return_value=True)
        cards = [{"text": "ROUBO cm: I7h 59m", "confidence": .69, "box": {"center": (751, 257)}},
                 {"text": "PIQUE-GEMA", "confidence": .98, "box": {"center": (460, 284)}}]
        with (patch("usb_events.is_in_lobby", side_effect=lambda frame: not frame.any()),
              patch("usb_events._trophy_tab", return_value=None),
              patch("usb_events._ranked_carousel_text", return_value=cards),
              patch("usb_events.lobby_event", return_value=Event(GEMS))):
            event = menu.select_any((HEIST, GEMS, KNOCKOUT), Event(KNOCKOUT), ranked=True)
        self.assertEqual(event, Event(GEMS))
        self.assertEqual(menu.unavailable, {HEIST})
        self.assertEqual(phone.click.call_count, 2)
        phone.swipe.assert_not_called()


class TrioDecisionsTests(unittest.TestCase):
    def setUp(self):
        profile = load_catalog().get("El Primo")
        self.own = Fighter((470, 260), (profile,), (3,), (3600, 3800), 0.48, (2, 2), "ready")

    def test_use_jump_to_escape_gas_only_when_landing_is_clear(self):
        field = CombatFrame(self.own, (), (), None, None)
        clear = lambda *args: True
        choice = decide_trio(field, 32, clear, clear, escape=(470, 110))
        self.assertEqual(choice.action, "super")
        self.assertEqual(choice.target, (470, 110))
        choice = decide_trio(field, 32, clear, lambda origin, target: origin != target, escape=(470, 110))
        self.assertEqual(choice.action, "hold")
        self.assertTrue(choice.retreat)

    def test_el_primo_jumps_when_retreat_on_foot_stays_in_crossfire(self):
        own = replace(self.own, fraction=0.65, ammo=(0, 0))
        rivals = Fighter((550, 265)), Fighter((540, 230))
        field = CombatFrame(own, rivals, (), None, None)
        clear = lambda *args: True

        jump = decide_trio(field, 32, clear, clear)
        self.assertEqual(jump.action, "super")
        self.assertTrue(jump.retreat)
        self.assertTrue(all(math.dist(jump.target, rival.position) >= 3.25 * 32 for rival in rivals))

        blocked = decide_trio(field, 32, clear, lambda origin, target: origin != target)
        self.assertEqual(blocked.action, "hold")
        self.assertTrue(blocked.retreat)

    def test_el_primo_keeps_a_safe_advance_with_a_healthy_ally_nearby(self):
        own = replace(self.own, health=(10881, 11700), fraction=0.97, ammo=(3, 3), super="unready")
        ally = Fighter((528, 298), fraction=0.82)
        rival = Fighter((602, 275), super="unknown")
        field = CombatFrame(own, (rival,), (ally,), None, None)
        clear = lambda *args: True

        advance = decide_trio(field, 32, clear, clear)
        self.assertEqual(advance.reason, APPROACH_FOR_ATTACK)
        self.assertLess(math.dist(advance.move, rival.position), math.dist(own.position, rival.position))

        weak_ally = replace(field, allies=(replace(ally, fraction=0.22),))
        low_ammo = replace(field, own=replace(own, ammo=(1, 1)))
        charged_rival = replace(field, enemies=(replace(rival, super="ready"),))
        for view in (weak_ally, low_ammo, charged_rival):
            self.assertNotEqual(decide_trio(view, 32, clear, clear).reason, APPROACH_FOR_ATTACK)

    def test_opening_a_cube_box_requires_safe_shot_and_spare_ammo(self):
        own = replace(self.own, fraction=0.90, super="unready")
        field = CombatFrame(own, (), (), None, None)
        box = (530, 260)
        cubes = {"drops": (), "boxes": (box,)}

        def unobstructed(origin, target):
            return target != box

        choice = decide_trio(field, 32, unobstructed, unobstructed, cubes=cubes)
        self.assertEqual((choice.action, choice.target), ("attack", box))
        blocked = decide_trio(field, 32, lambda *args: False, lambda *args: False, cubes=cubes)
        self.assertEqual(blocked.action, "hold")
        low_ammo = replace(field, own=replace(own, ammo=(1, 1)))
        self.assertEqual(decide_trio(low_ammo, 32, unobstructed, unobstructed, cubes=cubes).action, "hold")
        enemy = Fighter((558, 272), super="ready")
        contested = replace(field, enemies=(enemy,))
        self.assertNotEqual(decide_trio(contested, 32, unobstructed, unobstructed, cubes=cubes).target, box)

    def test_light_cube_requires_the_gold_stripe_and_green_face(self):
        hsv = np.full((540, 960, 3), (110, 140, 130), dtype=np.uint8)
        hsv[168:200, 400:425] = (58, 145, 216)
        hsv[173:194, 405:413] = (68, 175, 216)
        hsv[175:194, 415:422] = (43, 178, 220)
        hsv[171:201, 496:520] = (54, 112, 237)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        self.assertEqual(visible_cubes(frame)["drops"], ())
        drops = visible_cubes(frame, light_drops=True)["drops"]
        self.assertEqual(len(drops), 1)
        self.assertAlmostEqual(drops[0][0], 412.5)
        self.assertAlmostEqual(drops[0][1], 168 + 32 * 0.78)
