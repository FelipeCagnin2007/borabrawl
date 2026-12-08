from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from circuit_rules import BALL, GEMS, HEIST, TRIO
from lobby_automation import has_grid_prestige_badge
from prestige_mode import (
    PrestigeCampaign, PrestigeRanking, lobby_trophy_receipt, prestige_api_repairs,
    trophy_events, underperforming_trophy_events, valid_prestige_total,
)
from usb_events import Event
from usb_rotation import UsbRotation
from utils import resolve_brawler_name_alias


class PrestigeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "prestige.json"
        self.campaign = PrestigeCampaign(self.path)
        self.campaign.bind("Conta", ("carl", "shelly"), [])

    def row(self, match, start, result="victory", **fields):
        return {"brawler": "carl", "mode": BALL, "source": "device", "confirmed": True,
                "result": result, "verified_start": start, "attempt_id": str(match),
                "completed_at": match, **fields}

    def test_crossing_and_promotion_are_distinct(self):
        self.campaign.result(self.row(1, 995), 1000)
        self.campaign.result(self.row(2, 1000, "defeat"), 995)
        self.campaign.observe("carl", 1000)
        self.assertEqual(self.campaign.next_brawler(), "carl")
        self.assertNotIn("promotion", self.campaign.progress("carl"))

        self.campaign.result(self.row(3, 1000), None)
        self.assertEqual(self.campaign.next_brawler(), "carl")
        resumed = PrestigeCampaign(self.path)
        resumed.bind("CONTA", ("carl", "shelly"), [])
        resumed.observe("carl", 0)
        self.assertEqual(resumed.next_brawler(), "shelly")
        self.assertEqual(resumed.progress("carl")["proof"], {"source": "trophy-reset", "match": "3"})

    def test_observed_reset_on_the_win_that_crosses_the_threshold(self):
        win = self.row(1, 999, trophies_observed=True, trophy_delta=10)
        self.campaign.result(win, 1)
        self.assertEqual(self.campaign.next_brawler(), "shelly")

    def test_replays_only_confirmed_receipts_for_the_same_account(self):
        rows = [self.row(1, 1000, profile="prestige", prestige_account="outra", prestige_trophies_seen=0),
                {**self.row(2, 1000, profile="prestige", prestige_account="conta", prestige_trophies_seen=0),
                 "confirmed": False}]
        self.campaign.bind("conta", ("carl", "shelly"), rows)
        self.assertEqual(self.campaign.next_brawler(), "carl")
        rows.append(self.row(3, 1000, profile="prestige", prestige_account="conta", prestige_trophies_seen=0))
        self.campaign.bind("conta", ("carl", "shelly"), rows)
        self.assertEqual(self.campaign.next_brawler(), "shelly")
        self.campaign.bind("terceira", ("carl", "shelly"), rows)
        self.assertEqual(self.campaign.next_brawler(), "carl")

    def test_explicit_badge_skips_an_already_promoted_brawler(self):
        self.campaign.observe("carl", 85, level=1)
        self.assertEqual(self.campaign.next_brawler(), "shelly")

    def test_periodic_lobby_scan_adds_unlocked_brawlers_and_preserves_progress(self):
        self.campaign.observe("carl", 85, level=1)
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.prestige = self.campaign
        rotation.stage = Mock(validation_roster_changed=False)
        rotation.worker = Mock()
        rotation.runtime = Mock()
        rotation.prestige_roster_check_at = 100

        def scan(_):
            roster = ("carl", "shelly", "barley", "brock")
            self.campaign.bind("Conta", roster, [])
            return [{"brawler": name} for name in roster]

        rotation.runtime.scan_prestige_roster.side_effect = scan
        with patch("usb_rotation.time.monotonic", return_value=100):
            self.assertFalse(rotation._launch_prestige(100))
        self.assertEqual(rotation.prestige_roster_check_at, 1900)
        self.assertEqual(self.campaign.summary()["total"], 4)
        self.assertEqual(self.campaign.summary()["done"], 1)
        self.assertEqual(self.campaign.next_brawler(), "shelly")

    def test_prestige_replays_same_event_with_fresh_trophy_evidence(self):
        from gameplay_review import MatchSlot

        rotation = UsbRotation.__new__(UsbRotation)
        rotation.prestige = self.campaign
        rotation.event = Event(BALL)
        rotation.runtime = Mock(stopping_at_lobby=False, manual_epoch=1)
        rotation.manual_epoch = 1
        rotation.stage = Mock(validation_roster_changed=False, last_match_crossed_1000=False)
        rotation.stage.requires_brawler_reselection.return_value = False
        rotation.interrupted = lambda: False
        rotation.prestige_roster_check_at = 100
        rotation._launch = Mock(return_value=True)
        rotation.review = Mock(rows=[])
        slot = MatchSlot("carl", BALL)
        entry = {"confirmed": True, "prestige_trophies_seen": 65}
        self.campaign.observe("carl", 65)
        with patch("usb_rotation.time.monotonic", return_value=50):
            self.assertTrue(rotation._play_again(slot, entry))
            rotation._launch.assert_called_once_with(slot, rotation.event, replay=True)
            self.assertFalse(rotation._play_again(slot, {**entry, "prestige_trophies_seen": None}))
            self.campaign.observe("carl", 970)
            self.assertFalse(rotation._play_again(slot, {**entry, "prestige_trophies_seen": 970}))
            self.campaign.observe("carl", 65)
            rotation.prestige_replays = 3
            self.assertFalse(rotation._play_again(slot, entry))

    def test_localized_wattson_matches_the_existing_surge_profile(self):
        self.assertEqual(resolve_brawler_name_alias("WATTSON"), "surge")
        self.assertEqual(resolve_brawler_name_alias("WATUsON"), "surge")

    def test_prestige_chip_uses_the_trophy_slot_and_light_level(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[163:183, 115:134] = (65, 23, 115)
        self.assertFalse(has_grid_prestige_badge(frame, 125, 171))
        frame[168:179, 124:127] = (240, 240, 240)
        self.assertTrue(has_grid_prestige_badge(frame, 125, 171))
        self.assertFalse(has_grid_prestige_badge(frame, 190, 171))

    def test_rank_modes_by_observed_net_trophies_per_hour(self):
        evidence = {"trophies_observed": True, "started": True}
        rows = [self.row(1, 490, started_at=-79, trophy_delta=8, **evidence),
                self.row(2, 498, "defeat", started_at=-78, trophy_delta=-5, **evidence),
                {**self.row(3, 500, started_at=-37, trophy_delta=5, **evidence), "mode": GEMS},
                {**self.row(4, 505, started_at=-116, trophy_delta=8, **evidence), "mode": TRIO},
                {**self.row(5, 505, started_at=-35, trophy_delta=35, **evidence), "source": "sim"},
                self.row(6, 505, started_at=-34, trophy_delta=30, trophies_observed=False)]
        ranked, rates = trophy_events(rows, "carl", 500, (BALL, GEMS, TRIO))
        self.assertEqual(ranked, [GEMS, TRIO, BALL])
        self.assertEqual(rates, {BALL: 67.5, GEMS: 450., TRIO: 240.})

    def test_recent_losses_without_receipts_deprioritize_estimated_best_event(self):
        history = [{**self.row(100, 700, started_at=30, trophies_observed=True, trophy_delta=10), "mode": HEIST}]
        for index in range(101, 105):
            history.append({**self.row(index, 710, "defeat"), "mode": HEIST, "trophy_delta": -3})
        self.assertEqual(underperforming_trophy_events(history, "carl", now=110), {HEIST})
        self.assertEqual(underperforming_trophy_events(history, "shelly", now=110), set())
        self.assertEqual(underperforming_trophy_events(history, "carl", now=4000), set())
        with patch("prestige_mode.time.time", return_value=110):
            ranked, rates = trophy_events(history, "carl", 710, (HEIST, BALL))
        self.assertGreater(rates[HEIST], rates[BALL])
        self.assertEqual(ranked, [BALL, HEIST])
        latest = [{**self.row(i, 710, "defeat"), "mode": HEIST} for i in range(200, 218)]
        latest.extend({**self.row(218+i, 710, result), "mode": HEIST}
                      for i, result in enumerate(("defeat", "victory") * 3))
        self.assertEqual(underperforming_trophy_events(latest, "carl", now=224), {HEIST})


    def test_personal_ranking_uses_cycle_time_and_does_not_borrow_another_brawler(self):
        rows = []
        for i in range(10):
            for mode, seconds in ((BALL, 50), (HEIST, 100)):
                rows.append({**self.row(100+i, 710, trophies_observed=True, trophy_delta=8,
                                        attempt_id=f"{mode}-{i}", prestige_cycle_seconds=seconds),
                             "profile": "prestige", "mode": mode, "prestige_account": "conta"})
        ranking = PrestigeRanking(rows, "conta", "carl", 710, (BALL, HEIST), now=120)
        self.assertEqual(ranking.order(HEIST)[0][0], BALL)
        self.assertEqual(ranking.details[BALL]["rate"], 576)
        self.assertEqual(ranking.details[HEIST]["rate"], 288)
        self.assertIsNone(PrestigeRanking(rows, "conta", "piper", 710, (BALL,), now=120).details[BALL]["rate"])
        self.assertIsNone(PrestigeRanking(rows, "outra", "carl", 710, (BALL,), now=120).details[BALL]["rate"])

    def test_recent_unreadable_losses_deprioritize_without_inventing_trophies(self):
        rows = [{**self.row(i, 710, "defeat"), "profile": "prestige", "mode": HEIST,
                 "prestige_account": "conta", "trophy_delta": -3} for i in range(100, 104)]
        ranking = PrestigeRanking(rows, "conta", "carl", 710, (HEIST, BALL), now=120)
        self.assertEqual(ranking.order(HEIST)[0][0], BALL)
        self.assertEqual(ranking.order(HEIST, blocked=(BALL,))[0][0], HEIST)
        self.assertIsNone(ranking.details[HEIST]["observed_balance"])

    def test_bad_run_never_prefers_a_known_negative_mode_to_positive_return(self):
        rows = []
        for i in range(15):
            rows.append(self.row(100+i, 780, profile="prestige", prestige_account="conta", trophies_observed=True,
                                 trophy_delta=10, prestige_cycle_seconds=60))
        for i in range(4):
            for mode in (BALL, HEIST):
                rows.append({**self.row(120+i, 780, "defeat", profile="prestige", prestige_account="conta",
                                        trophies_observed=True, trophy_delta=-3, prestige_cycle_seconds=60),
                             "mode": mode, "attempt_id": f"{mode}-{i}"})
        ranking = PrestigeRanking(rows, "conta", "carl", 780, (BALL, HEIST), now=130)
        self.assertIn(BALL, ranking.bad)
        self.assertGreater(ranking.details[BALL]["rate"], 0)
        self.assertEqual(ranking.order(HEIST)[0][0], BALL)

    def test_second_place_with_confirmed_positive_trophies_is_not_a_loss(self):
        rows = [{**self.row(i, 710, "2nd", trophies_observed=True, trophy_delta=3, prestige_cycle_seconds=60),
                 "profile": "prestige", "mode": TRIO, "prestige_account": "conta"} for i in range(100, 112)]
        ranking = PrestigeRanking(rows, "conta", "carl", 710, (TRIO,), now=120)
        self.assertEqual(ranking.bad, set())
        self.assertEqual(ranking.details[TRIO]["rate"], 180)

    def test_exploration_budget_survives_restart_and_an_unconfirmed_test(self):
        rows = [self.row(i, 710, profile="prestige", prestige_account="conta", started=True,
                         trophies_observed=True, trophy_delta=8, prestige_cycle_seconds=65)
                for i in range(100, 107)]
        ranking = PrestigeRanking(rows, "conta", "carl", 710, (BALL, HEIST), now=120)
        self.assertEqual(ranking.order(BALL, explore=True)[1], HEIST)
        unpromising = {**self.row(98, 710, "defeat", profile="prestige", prestige_account="conta",
                                    started=True, trophies_observed=True, trophy_delta=-3,
                                    prestige_cycle_seconds=60), "mode": HEIST}
        ranking = PrestigeRanking([unpromising, *rows], "conta", "carl", 710, (BALL, HEIST), now=120)
        self.assertIsNone(ranking.order(BALL, explore=True)[1])
        self.assertEqual(ranking.order(HEIST)[0][0], BALL)

        rows.append({**self.row(110, 710, None, profile="prestige", prestige_account="conta",
                                started=True, prestige_choice="test"), "confirmed": False, "mode": HEIST})
        ranking = PrestigeRanking(rows, "conta", "carl", 710, (BALL, HEIST), now=120)
        self.assertIsNone(ranking.order(BALL, explore=True)[1])

    def test_official_evidence_requires_two_anchors_and_unique_receipt(self):
        history = [self.row(i, 710, "victory", profile="prestige", prestige_account="conta",
                            started_at=i-10, started=True, map_id=9) for i in (100, 120, 140)]
        history[-1].update(confirmed=False, result=None)
        receipts = [{"time": i-2, "id": 9, "mode": BALL, "brawler": "carl", "result": "victory", "delta": 8}
                    for i in (100, 120, 140)]
        self.assertFalse(prestige_api_repairs(history, "outra", receipts, now=160))
        self.assertFalse(prestige_api_repairs(history, "conta", receipts[1:], now=160))
        repairs = prestige_api_repairs(history, "conta", receipts, now=160)
        self.assertEqual(len(repairs), 4)
        self.assertEqual(sum(row.get("trophy_adjusts") == "140" for row in repairs), 1)
        self.assertEqual(sum(row.get("reconciles_attempt") == "140" for row in repairs), 1)
        self.assertFalse(prestige_api_repairs(history + repairs, "conta", receipts, now=161))

    def test_api_retains_valid_battlelog_when_rotation_fails(self):
        import requests
        from circuit_api import fetch_prestige_snapshot

        tag = "#P0Y"
        battle = {"event": {"id": 42, "mode": "trioShowdown", "map": "Arena"},
                  "battleTime": "20261203T153000.000Z",
                  "battle": {"rank": 2, "trophyChange": 3,
                             "teams": [[{"tag": tag, "brawler": {"name": "Carl"}}]]}}
        with (patch("circuit_api._credentials", return_value=("fake", tag)),
              patch("circuit_api._get", side_effect=[{"items": [battle]}, {"tag": tag}, requests.Timeout()])):
            snapshot, _ = fetch_prestige_snapshot({"account_tag": "#Y0P", "rotation": ["stale"]})
        self.assertEqual(snapshot["status"], "partial")
        self.assertNotIn("rotation", snapshot)
        self.assertEqual(snapshot["matches"][0]["result"], "2nd")
        self.assertEqual(snapshot["matches"][0]["delta"], 3)

    def test_implausible_total_cannot_be_a_loss_or_fake_a_promotion(self):
        loss = self.row(120, 725, "defeat")
        self.assertIsNone(lobby_trophy_receipt(loss, 122))
        self.assertIsNone(valid_prestige_total(loss, 122))
        self.assertEqual(lobby_trophy_receipt(loss, 722), -3)
        win = self.row(121, 998, "victory", trophies_observed=True, trophy_delta=10)
        self.assertEqual(valid_prestige_total(win, 8), 8)

    def test_remembers_last_verified_total_if_lobby_ocr_is_unreadable(self):
        self.campaign.result(self.row(1, None, prestige_trophies_before=1000), None)
        self.assertEqual(self.campaign.next_brawler(), "carl")
        self.campaign.observe("carl", 0)
        self.assertEqual(self.campaign.next_brawler(), "shelly")

    def test_checks_higher_ranked_modes_before_using_current_event(self):
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.controller = Mock()
        rotation.interrupted = lambda: False
        rotation.circuit = False
        rotation.state = None
        rotation.mode_retry = {}
        rotation.event_menu = Mock(unavailable=set())
        current = Event(BALL)
        rotation.event_menu.select.side_effect = [None, Event(TRIO)]
        with patch("usb_rotation.lobby_event", return_value=current):
            chosen = rotation._verified_event(GEMS, (GEMS, TRIO, BALL), order=(GEMS, TRIO, BALL))
        self.assertEqual(chosen, Event(TRIO))
        self.assertEqual(rotation.event_menu.select.call_args_list, [call(GEMS, current), call(TRIO, current)])

    def test_adaptive_prestige_passes_ranked_options_to_one_carousel_visit(self):
        rotation = UsbRotation.__new__(UsbRotation)
        rotation.prestige_adaptive = True
        rotation.interrupted = lambda: False
        rotation.mode_retry = {}
        current = Event(BALL, map_id=1)
        next_event = Event(TRIO, map_id=2)
        rotation._visible_prestige_event = Mock(return_value=current)
        rotation.event_menu = Mock(unavailable={GEMS})
        rotation.event_menu.select_any.return_value = next_event
        order = (GEMS, TRIO, BALL)
        with patch("usb_rotation.time.monotonic", return_value=10):
            self.assertEqual(rotation._verified_event(GEMS, order, order=order), next_event)
        rotation.event_menu.select_any.assert_called_once_with(order, current, ranked=True)
        rotation.event_menu.select.assert_not_called()
        self.assertEqual(rotation.mode_retry, {GEMS: 190})
