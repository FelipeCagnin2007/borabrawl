from dataclasses import asdict
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from brawl_ball_catalog import load_catalog
from brawl_ball_combat import APPROACH_FOR_ATTACK, Decision
from brawl_ball_vision import CombatFrame, Fighter
from circuit_arena import Arena, simulate_match as simulate_reactive
from circuit_campaign import CircuitCampaign, SLOTS, engine_revision, reports
from circuit_episodes import ACTION_SIZE, KINDS, OBSERVATION_SIZE, EpisodeRecorder
from circuit_field import active_policy, automatic_trial, promote_candidate, rollback
from circuit_policy import DEFAULT, effective, matches_tuning, revision, save_json
from circuit_rules import BALL, BOUNTY, CIRCUIT, EVENTS, GEMS, HEIST, KNOCKOUT, TRIO, ZONE, qualifying_failure
from circuit_simulator import simulate_match
from circuit_api import CircuitApi
from circuit_venue import CircuitVenue
from circuit_vision import CircuitVision, _find_blue_safe_by_lock, _read_hud
from borabrawl_web.circuit_training import CircuitTraining
from gameplay_review import MatchReview, MatchSlot, read_records, result_matches
from tools.train_circuit import custom_cycle, extra_cycle, run_cycle
from showdown_trio import _supported_finish
from usb_events import _is_mode, _new_trophy_card
from usb_rotation import UsbRotation


def record(slot, attempt, *, result=None, **fields):
    return {"attempt_id": attempt, "circuit": CIRCUIT, "mode": slot.mode, "brawler": slot.brawler,
            "result": result or ("1st" if slot.mode == TRIO else "victory"), "started": True, "confirmed": True,
            "source": "device", "game_build": "test", "venue": "test-venue", "engine": engine_revision(),
            "strategy": "stable", "loadout": {"power": 9}, "own_goals": 1, "gems_confirmed": True,
            "own_gems_collected": 1, "gem_support": True, "statistics_confirmed": True,
            "statistics": {"eliminations": 1, "deaths": 0}, **fields}


def simulated_score(score):
    return SimpleNamespace(won=True, qualified=True, score=score, deaths=0, blocked=0, turns=0,
                           reaction_ms=100, goals=0, gems=0, kills=0)


class CircuitTests(unittest.TestCase):
    def test_goal_angle_tuning_is_isolated_to_ball_and_reads_older_evidence(self):
        previous = asdict(DEFAULT)
        del previous["extra_goal_lanes"]
        settings = {"shared": {"extra_goal_lanes": 1}, "modes": {}, "kits": {}, "pairs": {}}
        self.assertEqual(effective(settings, BALL, "darryl").extra_goal_lanes, 1)
        self.assertFalse(matches_tuning(effective(settings, BALL, "darryl"), previous))
        self.assertTrue(matches_tuning(effective(settings, KNOCKOUT, "darryl"), previous))

    def test_roster_modes_and_only_matching_variants(self):
        self.assertEqual(len(SLOTS), 21)
        self.assertEqual(SLOTS[0], MatchSlot("darryl", BALL))
        self.assertEqual(SLOTS[3], MatchSlot("shelly", TRIO))
        self.assertTrue(_is_mode("Caça-Estrelas", BOUNTY))
        self.assertTrue(_is_mode("Zona Estratégica", ZONE))
        self.assertFalse(_is_mode("Nocaute 5v5", KNOCKOUT))
        self.assertFalse(result_matches(HEIST, "1st"))

    def test_only_reveals_full_yellow_event_cards_in_the_active_trophy_tab(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        tab = (430, 434)
        candidate = (441, 173)
        label = {"text": "NOVO!", "box": {"center": candidate}}
        frame[135:214, 380:501] = (253, 209, 32)
        self.assertIsNone(_new_trophy_card(frame, tab, [label]))
        frame[431:437, 405:452] = (252, 203, 39)
        self.assertEqual(_new_trophy_card(frame, tab, [label]), candidate)
        frame[135:214, 380:501] = 0
        frame[168:177, 419:464] = (253, 209, 32)
        self.assertIsNone(_new_trophy_card(frame, tab, [label]))

    def test_heist_percentages_are_read_at_the_outer_health_bars(self):
        game = np.zeros((540, 960, 3), dtype=np.uint8)
        game[19:32, 55:81] = 95
        game[19:32, 872:899] = 94

        def number(crop, _alphabet):
            value = crop.max()
            return str(value) if value else "2:14"

        with patch("circuit_vision._read_number", side_effect=number):
            self.assertEqual(_read_hud(game, HEIST, (380, 245)), ((95, 94), 134, None))

    def test_blue_safe_fallback_needs_the_lock_and_health_text(self):
        hsv = np.zeros((540, 960, 3), dtype=np.uint8)
        bounds = (170, 60, 790, 490)
        hsv[194:236, 459:502] = (110, 165, 180)
        hsv[178:184, 461:496] = (105, 135, 218)
        self.assertIsNone(_find_blue_safe_by_lock(hsv, bounds))
        hsv[220:234, 472:490] = (25, 180, 190)
        self.assertIsNotNone(_find_blue_safe_by_lock(hsv, bounds))
        hsv[178:184, 461:496] = 0
        self.assertIsNone(_find_blue_safe_by_lock(hsv, bounds))

    def test_gem_vision_distinguishes_a_ground_pickup_from_a_carried_badge(self):
        game = np.zeros((540, 960, 3), dtype=np.uint8)
        purple = (196, 54, 240)
        cv2.ellipse(game, (430, 201), (8, 10), 0, 0, 360, purple, -1)
        cv2.ellipse(game, (490, 310), (11, 13), 0, 0, 360, purple, -1)
        frame = SimpleNamespace(timestamp=1.0, game=game, raw=game)
        vision = CircuitVision()
        vision._ocr_at = frame.timestamp
        current = vision.observe(GEMS, frame, (410, 330), ((430, 283),), ())
        self.assertEqual(len(current.pickups), 1)
        self.assertAlmostEqual(current.pickups[0][0], 490, delta=1)
        self.assertAlmostEqual(current.pickups[0][1], 310, delta=1)

    def test_gem_pickup_after_respawn_counts_even_below_the_old_badge(self):
        from concurrent.futures import Future

        game = np.zeros((540, 960, 3), dtype=np.uint8)
        vision = CircuitVision()

        def show_badge(number, now):
            scanned = Future()
            scanned.set_result(((4, 3), 60, number))
            vision._pending = (now - 0.1, scanned, game)
            vision._ocr_at = now
            frame = SimpleNamespace(timestamp=now, game=game, raw=game)
            return vision.observe(GEMS, frame, (410, 330), (), ())

        show_badge(3, 1)
        self.assertEqual(show_badge(3, 2).gems, 3)
        outdated = Future()
        vision._pending = (2.1, outdated, game)
        vision.support = True
        vision.gem_carrier_respawned()
        self.assertTrue(outdated.cancelled())
        self.assertIsNone(vision.frame.gems)
        self.assertEqual(vision.collected, 3)
        show_badge(1, 3)
        self.assertEqual(show_badge(1, 4).gems, 1)
        self.assertEqual(vision.collected, 4)
        self.assertTrue(vision.support)

    def test_gem_vision_ignores_the_mine_face_and_magenta_combat_effects(self):
        hsv = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.ellipse(hsv, (400, 240), (8, 11), 0, 0, 360, (146, 190, 244), -1)
        cv2.ellipse(hsv, (450, 270), (9, 11), 0, 0, 360, (165, 170, 220), -1)
        cv2.ellipse(hsv, (500, 280), (12, 7), 0, 0, 360, (146, 190, 245), -1)
        game = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        frame = SimpleNamespace(timestamp=1.0, game=game, raw=game)
        vision = CircuitVision()
        vision._ocr_at = frame.timestamp
        pickups = vision.observe(GEMS, frame, (440, 365), (), ()).pickups
        self.assertEqual(len(pickups), 1)
        self.assertAlmostEqual(pickups[0][0], 400, delta=1)
        self.assertAlmostEqual(pickups[0][1], 240, delta=1)

    def test_individual_evidence_and_both_modes_that_only_require_winning(self):
        by_mode = dict((mode, MatchSlot(spec.brawlers[0], mode)) for mode, spec in EVENTS.items())
        for mode, slot in by_mode.items():
            self.assertFalse(qualifying_failure(mode, record(slot, mode)))
        self.assertTrue(qualifying_failure(BALL, record(by_mode[BALL], "a", own_goals=None)))
        self.assertTrue(qualifying_failure(GEMS, record(by_mode[GEMS], "a", own_gems_collected=0)))
        self.assertTrue(qualifying_failure(GEMS, record(by_mode[GEMS], "b", gem_support=False)))
        for mode in (TRIO, KNOCKOUT, BOUNTY):
            self.assertTrue(qualifying_failure(mode, record(by_mode[mode], "a", respawns_seen=1)))
            self.assertTrue(qualifying_failure(mode, record(by_mode[mode], "b", statistics_confirmed=False)))
        for mode in (ZONE, HEIST):
            self.assertFalse(qualifying_failure(mode, record(by_mode[mode], "c", statistics_confirmed=False)))

    def test_rotation_restart_and_retries_preserve_independent_partial_series(self):
        active, alternate = SLOTS[0], SLOTS[3]
        event = SimpleNamespace(map_name="Teste", map_id=17)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "matches.jsonl"
            settings = Path(folder) / "policy.json"
            review = MatchReview(path)
            campaign = CircuitCampaign(review, game_build="test", venue="test-venue", policy_path=settings)
            campaign.begin(active, event, loadout={"power": 9})
            campaign.sent()
            campaign.started()
            campaign.settle({"confirmed": True, "result": "victory", "own_goals": 1})
            self.assertEqual(campaign.choose({TRIO}), alternate)
            self.assertEqual(campaign.choose({BALL, TRIO}), active)
            campaign.begin(active, event, loadout={"power": 9})
            campaign.unknown("Botão sem efeito", no_match=True)
            campaign = CircuitCampaign(MatchReview(path), game_build="test", venue="test-venue", policy_path=settings)
            self.assertEqual(campaign.results[active]["current"], 1)
            campaign.begin(active, event, loadout={"power": 9})
            campaign.sent()
            campaign.started()
            campaign.settle({"confirmed": True, "result": "victory", "own_goals": 1})
            self.assertEqual(campaign.progress()["done"], 1)
            self.assertEqual(len(campaign.results[active]["proof"]), 2)
            self.assertEqual(campaign.choose(EVENTS), SLOTS[1])

    def test_consecutive_unknown_duplicate_versions_and_simulation(self):
        slot, alternate = SLOTS[0], SLOTS[3]
        good = record(slot, "one")
        self.assertEqual(reports([good, record(alternate, "two"), good])[slot]["current"], 1)
        self.assertEqual(reports([good, record(slot, "two", source="simulation")])[slot]["current"], 1)
        self.assertEqual(reports([good, record(slot, "two", launch="match", confirmed=False)])[slot]["current"], 0)
        self.assertEqual(reports([good, record(slot, "two", result="defeat")])[slot]["current"], 0)
        self.assertEqual(reports([good, record(slot, "two", strategy="adjusted")])[slot]["current"], 1)
        self.assertEqual(reports([good, record(slot, "two", loadout={"power": 11})])[slot]["current"], 1)
        self.assertEqual(reports([good, record(slot, "two", trial={"group": "candidate"})])[slot]["current"], 1)

    def test_knockout_missing_abate_slides_the_two_match_window(self):
        slot = MatchSlot("najia", KNOCKOUT)
        no_kill = {"statistics": {"eliminations": 0, "deaths": 0}}
        rows = [record(slot, "a", **no_kill), record(slot, "b", **no_kill)]
        self.assertEqual(reports(rows)[slot]["current"], 1)
        rows.append(record(slot, "c"))
        self.assertEqual([proof["attempt_id"] for proof in reports(rows)[slot]["proof"]], ["b", "c"])

    def test_late_api_result_only_repairs_the_reserved_match(self):
        slot = MatchSlot("jessie", HEIST)
        rows = [record(slot, "a"), record(slot, "b", confirmed=False),
                {"mode": HEIST, "circuit": CIRCUIT, "brawler": slot.brawler, "reconciles_attempt": "b",
                 "confirmed": True, "result": "victory", "evidence": ["official-result"]}]
        self.assertEqual(reports(rows)[slot]["current"], 2)

    def test_play_again_after_defeat_belongs_to_circuit_only(self):
        slot = SLOTS[0]
        rotation = object.__new__(UsbRotation)
        rotation.interrupted = lambda: False
        rotation.stage = SimpleNamespace(validation_roster_changed=False, last_match_crossed_1000=False,
                                         requires_brawler_reselection=lambda _: False)
        rotation.runtime = SimpleNamespace(stopping_at_lobby=False)
        rotation.campaign = SimpleNamespace(review_due=None)
        rotation._choose_validation_slot = lambda _: slot
        rotation.event = object()
        rotation._launch = Mock(return_value=True)
        self.assertFalse(rotation._play_again(slot, {"result": "defeat"}))
        rotation.circuit = True
        self.assertTrue(rotation._play_again(slot, {"result": "defeat"}))

    def test_simulation_is_deterministic_across_all_pairs_and_captures_trajectories(self):
        for slot in SLOTS:
            trace = EpisodeRecorder()
            result = simulate_match(slot.mode, slot.brawler, DEFAULT, 83, recorder=trace)
            self.assertEqual(result, simulate_match(slot.mode, slot.brawler, DEFAULT, 83))
            episode = trace.payload({"source": "simulation"}, won=result.won, confirmed=True)
            self.assertEqual(len(episode["observations"]), len(episode["actions"]) + 1)
            self.assertEqual(len(episode["observations"][0]), OBSERVATION_SIZE)
            self.assertEqual(len(episode["actions"][0]), ACTION_SIZE)

    def test_device_promotion_requires_comparable_trials_and_can_roll_back(self):
        slot = SLOTS[0]
        with TemporaryDirectory() as folder:
            state = Path(folder)
            history = state / "matches.jsonl"
            baseline = active_policy(state)
            candidate = {**baseline, "pairs": {f"{slot.mode}/{slot.brawler}": {"lead_ms": 7}}}
            identity = revision(candidate)
            save_json(state / "versions" / f"{identity}.json", candidate)
            self.assertFalse(promote_candidate(state, history, identity)["passed"])
            review = MatchReview(history)
            for number in range(20):
                for group, settings in (("reference", baseline), ("candidate", candidate)):
                    review.append(record(slot, f"{group}-{number}", trial={"group": group, "candidate": identity},
                                         tuning=asdict(effective(settings, slot.mode, slot.brawler)),
                                         own_goals=int(group == "candidate"),
                                         completed_at=100 + number * 2 + int(group == "candidate"),
                                         started_trophies=450, trophies_observed=True,
                                         trophy_delta=7 if group == "candidate" else 5,
                                         map_id=42, gesture_ms={"p95": 245 if group == "reference" else 217}))
                if number == 5:
                    self.assertFalse(promote_candidate(state, history, identity)["passed"])
            self.assertEqual(len(read_records(history)), 40)
            self.assertTrue(promote_candidate(state, history, identity)["passed"])
            self.assertEqual(active_policy(state), candidate)
            rollback(state, revision(baseline))
            self.assertEqual(active_policy(state), baseline)

    def test_parallel_training_yields_only_its_worker_on_device_pressure(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            process = Mock()
            process.poll.return_value = None
            training = CircuitTraining(root, root / "matches.jsonl")
            with patch.object(training, "_has_space", return_value=True), \
                    patch("borabrawl_web.circuit_training.subprocess.Popen", return_value=process) as start:
                training.tick(playing=True, fps=60, p95=242)
                start.assert_called_once()
                for _ in range(3):
                    training.tick(playing=True, fps=23, p95=352)
                self.assertEqual(training.status()["phase"], "throttled")
                process.send_signal.assert_called_once_with(signal.SIGSTOP)
                process.terminate.assert_not_called()
                training.tick(playing=False)
                process.send_signal.assert_called_with(signal.SIGCONT)
                self.assertEqual(training.status()["phase"], "training")
            training.close()

    def test_training_rejects_small_holdout_gain_when_confirmation_regresses(self):
        focus = SLOTS[0]

        def simulate(mode, brawler, tuning, seed, **options):
            if mode == focus.mode and brawler == focus.brawler and tuning.lead_ms == 7:
                return simulated_score(9 if seed >= (3 << 40) and options.get("frame_delay_ms") == 100 else 12)
            return simulated_score(10)

        with TemporaryDirectory() as folder, patch("tools.train_circuit.STEPS", {"lead_ms": (0, 7, 7)}), \
                patch("tools.train_circuit.simulate_match", side_effect=simulate):
            report = run_cycle(folder, samples=4)
        self.assertIsNone(report["accepted"])
        self.assertEqual(len(report["confirmation_seeds"]), 128)
        self.assertEqual(report["confirmation_delays_ms"], (125, 100))
        self.assertTrue(set(report["holdout_seeds"]).isdisjoint(report["confirmation_seeds"]))
        pair = next(row for row in report["candidates"] if row.get("scope") == "pair")
        self.assertGreater(pair["holdout_delta"], 0)
        self.assertEqual(pair["confirmation_regressions"], [f"{focus.mode}/{focus.brawler}"])

    def test_training_limits_transfer_when_another_mode_regresses_in_confirmation(self):
        focus = SLOTS[0]

        def simulate(mode, brawler, tuning, seed, **options):
            if tuning.lead_ms == 7:
                if mode == focus.mode and brawler == focus.brawler:
                    return simulated_score(12)
                if seed >= (3 << 40) and mode == HEIST and options.get("frame_delay_ms") == 100:
                    return simulated_score(9)
            return simulated_score(10)

        with TemporaryDirectory() as folder, patch("tools.train_circuit.STEPS", {"lead_ms": (0, 7, 7)}), \
                patch("tools.train_circuit.simulate_match", side_effect=simulate):
            report = run_cycle(folder, samples=4)
        self.assertEqual(report["accepted"]["scope"], "mode")
        self.assertEqual(set(report["accepted"]["confirmation"]), {f"{focus.mode}/{b}" for b in EVENTS[focus.mode].brawlers})
        shared = next(row for row in report["candidates"] if row.get("scope") == "shared")
        self.assertTrue(all(row.startswith(HEIST + "/") for row in shared["confirmation_regressions"]))
        self.assertEqual(len(shared["confirmation_regressions"]), 3)

    def test_extra_training_also_requires_independent_confirmation(self):
        def simulate(mode, brawler, tuning, seed, **options):
            if tuning.lead_ms == 7:
                return simulated_score(9 if seed >= (4 << 40) and options.get("frame_delay_ms") == 100 else 12)
            return simulated_score(10)

        with TemporaryDirectory() as folder, patch("tools.train_circuit.STEPS", {"lead_ms": (0, 7, 7)}), \
                patch("tools.train_circuit.simulate_match", side_effect=simulate):
            report = extra_cycle(Path(folder), samples=4)
            self.assertFalse((Path(folder) / "extras" / "overrides.json").exists())
        self.assertIsNone(report["promoted"])
        self.assertEqual(len(report["confirmation_seeds"]), 128)
        self.assertEqual([batch["trials"] for batch in report["confirmation_baseline"]], [64, 64])

    def test_custom_training_rotates_selected_pairs_and_keeps_learned_settings(self):
        plan = {"kind": "custom", "events": [
            {"mode": BALL, "brawlers": ["brock"]},
            {"mode": HEIST, "brawlers": ["brock"]},
        ]}

        def simulate(mode, brawler, tuning, seed, **options):
            return simulated_score(12 if tuning.lead_ms == 7 else 10)

        with TemporaryDirectory() as folder, patch("tools.train_circuit.STEPS", {"lead_ms": (0, 7, 7)}), \
                patch("tools.train_circuit.simulate_match", side_effect=simulate):
            state = Path(folder)
            save_json(state / "training.json", {"cycle": 21})
            first, second, third = (custom_cycle(state, plan, samples=4) for _ in range(3))
            self.assertEqual([row["focus"]["mode"] for row in (first, second, third)], [BALL, HEIST, BALL])
            self.assertEqual(third["reference_tuning"]["lead_ms"], 7)
            self.assertEqual(third["results"][f"{BALL}/brock"]["cycles"], 2)
            self.assertEqual(third["results"][f"{BALL}/brock"]["adjustments"], 1)
            self.assertNotEqual(first["search_seeds"], third["search_seeds"])
            self.assertEqual((state / "training.json").read_text(), '{"cycle":21}\n')
            self.assertFalse((state / "device_policy.json").exists())
            self.assertFalse((state / "field_offers").exists())

    def test_official_receipts_must_match_map_mode_brawler_and_time(self):
        with TemporaryDirectory() as folder:
            api = CircuitApi(Path(folder) / "official.json")
            receipt = {"mode": HEIST, "brawler": "jessie", "map": "Printstream", "id": 42,
                       "time": 270, "result": "victory"}
            attempt = {"mode": HEIST, "brawler": "jessie", "map": "Printstream", "map_id": 42, "started_at": 129}
            api.snapshot = {"matches": [receipt]}
            self.assertEqual(api.result_for(attempt), receipt)
            self.assertIsNone(api.result_for({**attempt, "map": "Outro", "map_id": None}))
            api.snapshot["matches"].append({**receipt, "time": 301})
            self.assertIsNone(api.result_for(attempt))

    def test_room_requires_fresh_visual_identity_and_matching_build(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "room.json"
            manifest = {"venue": "test-room", "package": "org.example.sandbox", "build": "1.2",
                        "lobby": {"text": "Arena controlada X9", "region": [.1, .04, .45, .11]}}
            save_json(path, manifest)
            room = CircuitVenue.load(path, name="test-room")
            controller = Mock(brawl_stars_package=room.package)
            controller.read_game_build.return_value = "1.2"
            controller.is_brawl_stars_running.return_value = True
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
            controller.latest.return_value = SimpleNamespace(raw=frame, game=frame, timestamp=time.time(),
                                                             geometry=0, number=7)
            self.assertTrue(room.verified(controller, read=lambda _: ["Arena", "controlada X9"]))
            self.assertFalse(room.verified(controller, read=lambda _: ["Jogar"]))
            self.assertFalse(room.verified(controller, replay=True, read=lambda _: ["Arena controlada X9"]))
            controller.read_game_build.return_value = "1.3"
            self.assertFalse(room.verified(controller, read=lambda _: ["Arena controlada X9"]))
            save_json(path, {**manifest, "lobby": {**manifest["lobby"], "text": "Batalha amistosa"}})
            with self.assertRaises(ValueError):
                CircuitVenue.load(path)

    def test_wrong_room_never_creates_a_reservation_or_taps_play(self):
        rotation = object.__new__(UsbRotation)
        rotation.circuit = True
        rotation.runtime = SimpleNamespace(circuit_room=SimpleNamespace(verified=lambda *a, **k: False))
        rotation.controller = Mock()
        rotation.campaign = Mock()
        rotation.publish = Mock()
        self.assertFalse(rotation._tap_play(SLOTS[0], object(), False))
        rotation.campaign.begin.assert_not_called()
        rotation.controller.press.assert_not_called()

    def test_normal_matchmaking_reserves_the_circuit_attempt_and_uses_play(self):
        rotation = object.__new__(UsbRotation)
        rotation.circuit = True
        rotation.runtime = SimpleNamespace(circuit_room=None)
        rotation.controller = Mock(brawler_power_level=9, game_build="70.888")
        rotation.controller.press.return_value = True
        rotation.campaign = Mock()
        rotation.worker = SimpleNamespace(lobby_automator=SimpleNamespace(last_verified_skin=None))
        rotation.lobby_trophies = (SLOTS[0].brawler, 320)
        rotation.circuit_tuning = DEFAULT
        slot, event = SLOTS[0], object()
        self.assertTrue(rotation._tap_play(slot, event, False))
        rotation.campaign.begin.assert_called_once_with(slot, event, None, loadout={"power": 9, "game": "70.888"},
                                                        tuning=DEFAULT, trophies=320)
        rotation.campaign.sent.assert_called_once()
        rotation.controller.press.assert_called_once_with("proceed")

    def test_circuit_keeps_the_power_confirmed_on_the_character_card(self):
        rotation = object.__new__(UsbRotation)
        rotation.circuit = True
        rotation.campaign = SimpleNamespace(combat_study=object())
        rotation.manual_epoch = 0
        rotation.runtime = SimpleNamespace(manual_epoch=0)
        rotation.controller = Mock(brawler_power_level=7, lobby_player="Player")
        rotation.controller.read_lobby_trophies.return_value = None
        row = {"brawler": "8-Bit"}
        rotation.worker = SimpleNamespace(active_lobby_brawler="8bit")
        rotation.stage = SimpleNamespace(reward_brawler_check=False, pending_brawler_reselection=False,
                                         brawlers_pick_data=[row], Trophy_observer=Mock(last_screen_trophies=None))
        with patch("phone_trophies.read_lobby_power_level", return_value=1) as lobby_read:
            self.assertTrue(rotation._verify_brawler(row, MatchSlot("8bit", HEIST)))
            lobby_read.assert_not_called()
        self.assertEqual(rotation.controller.brawler_power_level, 7)

    def test_queue_return_without_match_evidence_preserves_the_series(self):
        rotation = object.__new__(UsbRotation)
        rotation.schedule = SimpleNamespace(in_flight=SLOTS[0])
        rotation.runtime = SimpleNamespace(finishing_for_battery=False, stopping_at_lobby=True, finish_at_lobby=Mock(return_value=True))
        rotation.interrupted = Mock(return_value=False)
        rotation.worker = SimpleNamespace(lobby_automator=Mock(), lobby_start_retry_interval=8.0)
        rotation.try_after, rotation.launch_at, rotation.match_started_at = 0, 10, None
        rotation._record_unconfirmed = Mock()
        rotation.publish = Mock()
        with patch("usb_rotation.time.monotonic", return_value=12) as clock:
            self.assertTrue(rotation.launch_next())
            rotation._record_unconfirmed.assert_not_called()
            clock.return_value = 19
            self.assertFalse(rotation.launch_next())
        self.assertIsNone(rotation.in_flight)
        rotation._record_unconfirmed.assert_called_once_with("Jogar não abriu uma partida confirmada.", no_match=True)
        rotation.runtime.finish_at_lobby.assert_called_once_with()

    def test_circuit_plays_verified_brawlers_while_other_names_are_pending(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            campaign = CircuitCampaign(MatchReview(root / "matches.jsonl"), game_build="70.888",
                                       venue="samsung-usb-matchmaking", policy_path=root / "policy.json")
            campaign.set_roster(("edgar", "carl"))
            self.assertEqual(campaign.choose(EVENTS), MatchSlot("edgar", BALL))
            self.assertEqual(campaign.choose(EVENTS, excluded_names=("edgar",)), MatchSlot("carl", TRIO))
            self.assertIn("darryl", campaign.progress()["missing_brawlers"])
            self.assertEqual(campaign.progress()["total"], 21)

    def test_visible_lobby_event_recovers_from_a_stale_rotation_delay(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rotation = object.__new__(UsbRotation)
            rotation.circuit = True
            rotation.campaign = CircuitCampaign(MatchReview(root / "matches.jsonl"), game_build="70.888",
                                                venue="samsung-usb-matchmaking", policy_path=root / "policy.json")
            rotation.schedule = SimpleNamespace(modes=tuple(EVENTS))
            rotation.mode_retry = dict.fromkeys(EVENTS, 90)
            rotation.brawler_retry = {}
            rotation.interrupted = Mock(return_value=False)
            rotation.controller = Mock()
            with patch("usb_rotation.lobby_event", return_value=SimpleNamespace(mode=GEMS)):
                slot = rotation._choose_validation_slot(45, check_lobby=True)
            self.assertEqual(slot, MatchSlot(EVENTS[GEMS].brawlers[0], GEMS))
            self.assertNotIn(GEMS, rotation.mode_retry)
            self.assertNotIn(GEMS, rotation.campaign.unavailable)
            self.assertIn(BALL, rotation.campaign.unavailable)

    def test_delayed_lobby_caption_does_not_reopen_the_carousel_after_a_brawler_switch(self):
        rotation = object.__new__(UsbRotation)
        rotation.schedule = SimpleNamespace(modes=tuple(EVENTS))
        rotation.mode_retry = {}
        rotation.interrupted = Mock(return_value=False)
        rotation.controller = Mock()
        rotation.event_menu = Mock()
        event = SimpleNamespace(mode=GEMS)
        with (patch("usb_rotation.time.sleep"),
              patch("usb_rotation.lobby_event", side_effect=(None, event))):
            self.assertIs(rotation._verified_event(GEMS, {GEMS}, wait_for_lobby=True), event)
        rotation.event_menu.select_any.assert_not_called()

    def test_circuit_keeps_playing_a_different_event_during_review(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            campaign = CircuitCampaign(MatchReview(root / "matches.jsonl"), game_build="70.888",
                                       venue="samsung-usb-matchmaking", policy_path=root / "policy.json")
            campaign.active = SLOTS[0]
            campaign.defer_review(campaign.active)
            self.assertEqual(campaign.choose({BALL, TRIO}, respect_review=True), SLOTS[3])
            self.assertEqual(campaign.choose({BALL}, respect_review=True), SLOTS[1])

    def test_automatic_trial_alternates_comparable_arms_and_keeps_old_evidence(self):
        slot, unaffected = SLOTS[:2]
        key = f"{slot.mode}/{slot.brawler}"
        with TemporaryDirectory() as folder:
            state = Path(folder)
            history = state / "gameplay_matches.jsonl"
            review = MatchReview(history)
            baseline = active_policy(state)
            proposed = {**baseline, "pairs": {key: {"lead_ms": 7}}}
            version = revision(proposed)
            save_json(state / "versions" / f"{version}.json", proposed)
            save_json(state / "field_offers" / f"{version}.json",
                      {"version": version, "baseline": revision(baseline), "focus": asdict(slot)})
            for base_slot in (slot, unaffected):
                for index in range(2):
                    review.append(record(base_slot, f"proof-{base_slot.brawler}-{index}",
                                         tuning=asdict(effective(baseline, base_slot.mode, base_slot.brawler))))
            progress = reports(review.rows, policy=baseline)
            progress[slot].update(matches=5, current=0, best=0)
            context = {"venue": "test-venue", "engine": engine_revision(), "game_build": "test"}
            for index in range(40):
                trial, result = automatic_trial(state, history, progress, {slot.mode}, context)
                group = "candidate" if index % 2 else "reference"
                self.assertIsNone(result)
                self.assertEqual(trial["group"], group)
                settings = proposed if group == "candidate" else baseline
                review.append(record(slot, f"trial-{index}", trial=trial, map_id=81,
                                     own_goals=int(group == "candidate"),
                                     completed_at=100 + index, started_trophies=450, trophies_observed=True,
                                     trophy_delta=7 if group == "candidate" else 5,
                                     tuning=asdict(effective(settings, slot.mode, slot.brawler)),
                                     gesture_ms={"p95": 160 if group == "candidate" else 180}))
            trial, result = automatic_trial(state, history, progress, {slot.mode}, context)
            self.assertIsNone(trial)
            self.assertTrue(result["passed"])
            certified = reports(review.rows, policy=active_policy(state))
            self.assertEqual(certified[unaffected]["best"], 2)
            self.assertEqual(certified[slot]["best"], 0)

    def test_reactive_arena_distinguishes_cover_and_concealment_and_retains_effect(self):
        arena = Arena(TRIO, "shelly", DEFAULT, 83)
        self.assertEqual(len({actor.side for actor in arena.actors}), 4)
        arena.walls = ((430, 200, 20, 80),)
        self.assertFalse(arena.projectile((405, 225), (472, 225)))
        arena.bushes, arena.walls = arena.walls, ()
        self.assertTrue(arena.projectile((405, 225), (472, 225)))
        view = arena.view()
        recorder = EpisodeRecorder()
        recorder.sample(view, Decision("Tomando decisão", action="attack"), 1, sent=True, movement=False,
                        latency=80, frame_id=55, executed="quick_shot")
        recorder.sample(view, Decision("Fim"), 1.3, sent=False, movement=False, latency=-1)
        episode = recorder.payload({"source": "simulation"}, confirmed=True)
        self.assertEqual(episode["infos"]["executed"], [-1, KINDS["quick_shot"]])
        self.assertEqual(episode["infos"]["frame_id"], [-1, 55])
        self.assertEqual(simulate_reactive(TRIO, "shelly", DEFAULT, 83),
                         simulate_reactive(TRIO, "shelly", DEFAULT, 83))

    def test_supported_finish_checks_known_super_and_path(self):
        own = Fighter((420, 250), (load_catalog().get("elprimo"),), (9,), (8000, 8000), .9, (2, 2))
        enemy = Fighter((532, 250), (load_catalog().get("colt"),), (9,), (180, 180), .04, (0, 0), "unready")
        ally = Fighter((365, 250), fraction=.8)
        approach = Decision(APPROACH_FOR_ATTACK, move=(505, 250))
        clear = lambda *args: True
        view = CombatFrame(own, (enemy,), (ally,), None, None)
        self.assertIsNotNone(_supported_finish(view, approach, 32, clear, clear, .1))
        self.assertIsNone(_supported_finish(view, approach, 32, clear, lambda *args: False, .1))
        aim = Fighter(enemy.position, enemy.profiles, enemy.levels, enemy.health, .04, (0, 0), "ready")
        self.assertIsNone(_supported_finish(CombatFrame(own, (aim,), (ally,), None, None), approach, 32, clear, clear, .1))


if __name__ == "__main__":
    unittest.main()
