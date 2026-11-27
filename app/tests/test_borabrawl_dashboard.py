from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from borabrawl_web.battery import BatterySample
from borabrawl_web.performance import performance, replay_scene
from borabrawl_web.session import Conflict, Session
from circuit_policy import save_json
from dashboard_queue import GameplaySchedule, active_plan, legacy_plan, validate_plan
from gameplay_review import MatchReview, MatchSlot, queue_progress


BALL, HEIST = "brawl-ball", "heist"


def queue_row(mode, kind="win-streak"):
    return {"brawler": "jessie", "mode": mode, "goal_kind": kind, "push_until": 2}


def plan(*rows, strategy="rotation"):
    return {"mode": BALL, "strategy": strategy, "queue": list(rows)}


def result(row, result, *, confirmed=True, started=True, **extra):
    return {"mode": row["mode"], "brawler": row["brawler"], "goal_id": row["goal_id"],
            "result": result, "confirmed": confirmed, "started": started, **extra}


class DashboardTest(unittest.TestCase):
    def test_per_pair_streaks_and_rotation_resume_after_a_restart(self):
        empty = plan()
        prepared = validate_plan(plan(queue_row(BALL), queue_row(HEIST)), empty, {"jessie"})
        ball, heist = prepared["queue"]
        self.assertNotEqual(ball["goal_id"], heist["goal_id"])
        first = result(ball, "victory")
        second = result(ball, "victory")
        other = result(heist, "victory")
        inconclusive = result(heist, None, confirmed=False)
        no_match = result(heist, None, confirmed=False, started=False)
        self.assertEqual(queue_progress(heist, [first, other, no_match], HEIST), (1, 0))
        self.assertEqual(queue_progress(heist, [first, other, inconclusive], HEIST), (0, 0))
        schedule = GameplaySchedule(prepared, [first, second])
        self.assertEqual(list(schedule.available([first, second])), [MatchSlot("jessie", HEIST)])
        self.assertEqual(schedule.cursor, 1)
        prepared["strategy"] = "single"
        self.assertEqual(active_plan(prepared)["queue"], [ball])

    def test_signed_progress_and_legacy_goals(self):
        migrated = legacy_plan(BALL, [{"brawler": "jessie", "type": "wins", "wins": 7, "push_until": 12}])
        row = migrated["queue"][0]
        self.assertEqual(queue_progress(row, [result(row, "victory")], BALL), (8, 0))
        with self.assertRaises(ValueError):
            validate_plan(plan(queue_row(HEIST, "wins")), migrated, {"jessie"})
        prepared = validate_plan(plan(queue_row(BALL, "trophies-earned")), migrated, {"jessie"})
        row = prepared["queue"][0]
        win = result(row, "victory", trophy_delta=9, trophies_observed=True)
        loss = result(row, "defeat", trophy_delta=-5, trophies_observed=True)
        unknown = result(row, None, confirmed=False, started=False)
        self.assertEqual(queue_progress(row, [win, loss, unknown], BALL), (4, 0))

    def test_training_plan_belongs_to_verified_roster_and_can_be_saved_during_play(self):
        options = {"circuit_matchmaking": True, "dashboard": True}
        with TemporaryDirectory() as folder, patch.dict("os.environ", {"BORABRAWL_STATE_DIR": folder}):
            owned = ["8bit", "carl", "colt", "elprimo", "jessie"]
            save_json(Path(folder) / "data/validation_roster.json", {"brawlers": owned})
            session = Session(Mock(display_state="off"), **options)
            self.assertEqual(set(session.setup()["training_brawlers"]), set(owned))
            session.run = Mock(phase="running")
            chosen = {"kind": "custom", "events": [
                {"mode": BALL, "brawlers": owned},
                {"mode": HEIST, "brawlers": ["colt"]},
            ]}
            saved = session.save_training_plan(chosen)
            self.assertEqual(saved["plan"], chosen)
            for invalid in (["dynamike"], ["8bit", "8-Bit"], [*owned, "dynamike"]):
                with self.assertRaises(ValueError):
                    session.save_training_plan({"kind": "custom", "events": [{"mode": BALL, "brawlers": invalid}]})
            again = Session(Mock(display_state="off"), **options)
            self.assertEqual(again.circuit_training.status()["plan"], chosen)
            self.assertEqual(again.save_training_plan({**chosen, "kind": "top3"})["plan"]["events"], chosen["events"])

    def test_live_requires_usb_and_fresh_battery(self):
        with TemporaryDirectory() as folder, patch.dict("os.environ", {"BORABRAWL_STATE_DIR": folder}):
            live = Mock()
            live.inspect.return_value = ("inactive", 0)
            session = Session(Mock(display_state="off"), live_service=live, circuit_matchmaking=True, dashboard=True)
            self.assertEqual(session.setup()["modes"][HEIST], "Roubo")
            session.available.set()
            session._battery_read_at = time.monotonic()
            session._battery = BatterySample(9, "discharging", False)
            with self.assertRaises(Conflict):
                session.command_live("start")
            session._battery = BatterySample(10, "charging", True)
            self.assertEqual(session.command_live("start")["state"], "activating")
            live.start.assert_called_once()
            self.assertEqual(session.command_live("stop")["state"], "deactivating")

    def test_performance_filters_device_results_and_guards_replay_paths(self):
        with TemporaryDirectory() as folder, patch.dict("os.environ", {"BORABRAWL_STATE_DIR": folder}):
            root = Path(folder)
            review = MatchReview(root / "logs/gameplay_matches.jsonl")
            base = {"mode": BALL, "brawler": "jessie", "confirmed": True, "completed_at": 1795787200,
                    "result": "victory", "policy_version": "v1"}
            review.append({**base, "attempt_id": "a"})
            review.append({**base, "attempt_id": "b", "brawler": "darryl"})
            image = root / "logs/gameplay_replays/1795787200000/result.jpg"
            image.parent.mkdir(parents=True)
            image.touch()
            report = performance({"brawler": "jessie"})
            self.assertEqual(report["summary"]["wins"], 1)
            self.assertEqual(report["summary"]["best_streak"], 1)
            self.assertEqual(replay_scene("current", "1795787200000", "result.jpg"), image)
            self.assertIsNone(replay_scene("current", "1795787200000", "../../gameplay_matches.jsonl"))
