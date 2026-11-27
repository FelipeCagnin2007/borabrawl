from dataclasses import asdict
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from circuit_campaign import CircuitCampaign, SLOTS, engine_revision, reports
from circuit_episodes import ACTION_SIZE, OBSERVATION_SIZE, EpisodeRecorder
from circuit_field import active_policy, promote_candidate, rollback
from circuit_policy import DEFAULT, effective, revision, save_json
from circuit_rules import BALL, BOUNTY, CIRCUIT, EVENTS, GEMS, HEIST, KNOCKOUT, TRIO, ZONE, qualifying_failure
from circuit_simulator import simulate_match
from circuit_api import CircuitApi
from borabrawl_web.circuit_training import CircuitTraining
from gameplay_review import MatchReview, MatchSlot, read_records, result_matches
from usb_events import _is_mode
from usb_rotation import UsbRotation


def record(slot, attempt, *, result=None, **fields):
    return {"attempt_id": attempt, "circuit": CIRCUIT, "mode": slot.mode, "brawler": slot.brawler,
            "result": result or ("1st" if slot.mode == TRIO else "victory"), "started": True, "confirmed": True,
            "source": "device", "game_build": "test", "venue": "test-venue", "engine": engine_revision(),
            "strategy": "stable", "loadout": {"power": 9}, "own_goals": 1, "gems_confirmed": True,
            "own_gems_collected": 1, "gem_support": True, "statistics_confirmed": True,
            "statistics": {"eliminations": 1, "deaths": 0}, **fields}


class CircuitTests(unittest.TestCase):
    def test_roster_modes_and_only_matching_variants(self):
        self.assertEqual(len(SLOTS), 21)
        self.assertEqual(SLOTS[0], MatchSlot("darryl", BALL))
        self.assertEqual(SLOTS[3], MatchSlot("shelly", TRIO))
        self.assertTrue(_is_mode("Caça-Estrelas", BOUNTY))
        self.assertTrue(_is_mode("Zona Estratégica", ZONE))
        self.assertFalse(_is_mode("Nocaute 5v5", KNOCKOUT))
        self.assertFalse(result_matches(HEIST, "1st"))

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
            for number in range(6):
                for group, settings in (("reference", baseline), ("candidate", candidate)):
                    review.append(record(slot, f"{group}-{number}", trial={"group": group, "candidate": identity},
                                         tuning=asdict(effective(settings, slot.mode, slot.brawler)),
                                         map_id=42, gesture_ms={"p95": 245 if group == "reference" else 217}))
            self.assertEqual(len(read_records(history)), 12)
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
            with patch("borabrawl_web.circuit_training.subprocess.Popen", return_value=process) as start:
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


if __name__ == "__main__":
    unittest.main()
