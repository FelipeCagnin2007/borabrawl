from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np

from borabrawl_web.operations import _publish, alerts, backup, pair
from brawl_ball_combat import Decision
from circuit_campaign import _round_reports
from circuit_hazards import Area, AreaExit, AreaExposure, AreaVision
from circuit_policy import DEFAULT, read_json, save_json
from circuit_rules import CIRCUIT, GEMS
from gameplay_review import MatchSlot
from lobby_automation import LobbyAutomation
from lobby_learning import LobbyLearning
from lobby_recovery import LobbyRecovery


class LobbyTests(unittest.TestCase):
    def test_animated_event_gift_escalates_after_local_attempts(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            actions = [recovery.tick("phone_event_gift", frame_id=at, image=frame + intensity, fresh=True,
                                     safe=True, now=at)
                       for at, intensity in ((1, 0), (13, 80), (24, 80), (33, 130), (61, 130))]
            self.assertEqual(actions, ["handle", "handle", "hold", "handle", "hold"])
            self.assertTrue(recovery.blocked)
            self.assertEqual(recovery.incident["screen"], "phone_event_gift")

    def test_prestige_receipts_advance_individually_and_animation_does_not_extend_timeout(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            image = np.zeros((64, 64, 3), dtype=np.uint8)

            def step(screen, at, brightness=0):
                return recovery.tick(screen, frame_id=at, image=image + brightness, fresh=True, safe=True, now=at)

            self.assertEqual(step("prestige_reward", 1), "handle")
            individual = "phone_prestige_brawler_reward"
            self.assertEqual(step(individual, 2), "handle")
            self.assertEqual(step(individual, 14, 40), "handle")
            self.assertEqual(step(individual, 27, 40), "hold")
            self.assertEqual(step(individual, 34, 90), "handle")
            self.assertEqual(step(individual, 62, 90), "restart")

    def test_exact_reward_requires_two_fresh_frames_for_each_button(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            image = np.zeros((64, 64, 3), dtype=np.uint8)

            def step(screen, frame):
                return recovery.tick(screen, frame_id=frame, image=image, fresh=True, safe=True, now=frame)

            self.assertEqual(step("phone_skin_reward", 1), "hold")
            self.assertEqual(step("phone_skin_reward", 1), "hold")
            self.assertEqual(step("phone_skin_reward", 2), "handle")
            self.assertEqual(step("phone_reward_confirm", 3), "hold")
            self.assertEqual(step("phone_reward_confirm", 4), "handle")
            self.assertEqual(step("phone_reward_confirm", 5), "hold")

    def test_claw_retries_the_release_button_before_reopening(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            frame = np.zeros((90, 160, 3), dtype=np.uint8)
            actions = [recovery.tick("claw_reward", frame_id=at, image=frame, fresh=True, safe=True, now=at)
                       for at in (1, 12, 13, 33, 60, 61, 62, 63, 64)]
            self.assertEqual(actions, ["handle", "hold", "handle", "handle", "hold", "restart",
                                       "hold", "handle", "hold"])

    def test_claw_relaunch_waits_for_landscape_before_inventory_clicks(self):
        lobby = object.__new__(LobbyAutomation)
        lobby.window_controller = Mock()
        lobby.window_controller.screenshot.side_effect = ConnectionError("Sem paisagem")
        lobby._interrupted = Mock(return_value=False)
        lobby._read_state = Mock(side_effect=["claw_reward", None, ConnectionError("Sem paisagem"), "lobby"])
        recovery = SimpleNamespace(cover=False)
        lobby.runtime_control = Mock(lobby_recovery=recovery)

        def handle(state):
            recovery.cover = state == "claw_reward"
            return "hold" if recovery.cover else "pass"

        lobby.runtime_control.lobby_action.side_effect = handle
        with patch("lobby_automation.time.sleep"):
            self.assertTrue(lobby._wait_for_inventory_lobby(30, close_grid=True))
        lobby.window_controller.screenshot.assert_not_called()

    def test_only_reopens_after_progress_stops_and_lobby_returns_on_fresh_frames(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            image = np.zeros((90, 160, 3), dtype=np.uint8)

            def tick(now, screen="reward_unlock", *, safe=True, frame_id=None):
                return recovery.tick(screen, frame_id=now if frame_id is None else frame_id,
                                     fresh=True, image=image, now=now, safe=safe)

            self.assertEqual(tick(10), "handle")
            self.assertEqual(tick(22), "handle")
            self.assertEqual(tick(42), "handle")
            self.assertEqual(tick(69), "hold")
            self.assertEqual(tick(70, frame_id=69), "hold")
            self.assertEqual(tick(71), "restart")
            self.assertTrue(recovery.cover)
            self.assertEqual(tick(73, "lobby"), "hold")
            self.assertEqual(tick(74, "lobby", frame_id=73), "hold")
            self.assertEqual(tick(75, "lobby"), "pass")
            self.assertFalse(recovery.cover)
            self.assertEqual([row["phase"] for row in recovery.history], ["reopening", "recovered"])

    def test_matchmaking_uncertain_capture_and_changes_in_reward_do_not_restart(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            old = np.zeros((90, 160, 3), dtype=np.uint8)
            new = np.full_like(old, 90)
            for frame_id, state, now, safe, image, fresh in (
                (1, "match_making", 5, True, old, True), (2, "match_making", 120, True, old, True),
                (3, "trophy_reward", 125, False, old, True), (4, "trophy_reward", 210, True, old, False),
                (5, "trophy_reward", 215, True, old, True), (6, "trophy_reward", 230, True, new, True),
                (7, "trophy_reward", 231, True, new, True), (8, "trophy_reward", 272, True, new, True),
                (9, "lobby", 276, True, old, True),
            ):
                self.assertNotEqual(recovery.tick(state, frame_id=frame_id, fresh=fresh, safe=safe, now=now,
                                                 image=image), "restart")
            self.assertFalse(recovery.history)

    def test_restart_budget_and_timeout_persist(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for _ in range(2):
                LobbyRecovery(root).prepare_open_after_exit(5)
            recovery = LobbyRecovery(root)
            self.assertFalse(recovery.prepare_open_after_exit(10))
            self.assertTrue(recovery.blocked)
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            self.assertTrue(recovery.prepare_open_after_exit(5))
            recovery.tick(None, frame_id=None, fresh=False, safe=False, now=50, image=None)
            self.assertTrue(recovery.blocked)

    def test_recovered_connection_can_reveal_a_reward_before_the_lobby(self):
        with TemporaryDirectory() as folder:
            recovery = LobbyRecovery(Path(folder))
            recovery.unresolved_connection("phone_connecting", 190, 60)
            reward = np.zeros((90, 160, 3), dtype=np.uint8)

            def tick(frame, state="daily_star_drop", *, safe=True):
                return recovery.tick(state, frame_id=frame, fresh=True, safe=safe, image=reward, now=191 + frame)

            self.assertEqual(tick(1, safe=False), "hold")
            self.assertEqual(tick(2), "hold")
            self.assertEqual(tick(2), "hold")
            self.assertEqual(tick(3, state="match"), "hold")
            self.assertEqual(tick(4), "hold")
            self.assertEqual(tick(5), "handle")
            self.assertFalse(recovery.blocked)
            self.assertEqual(tick(6), "hold")
            self.assertEqual([row["phase"] for row in recovery.history], ["blocked", "recovered"])

    def test_waits_learn_only_from_confirmed_same_build_samples(self):
        with TemporaryDirectory() as folder:
            learning = LobbyLearning(Path(folder))
            learning.bind("v1", 960, 540)
            with patch("lobby_learning.time.monotonic", return_value=5.):
                for _ in range(20):
                    learning.record("event_transition", 4.73, True)
            self.assertAlmostEqual(learning.event_wait(.42), .33)
            learning.bind("v2", 960, 540)
            self.assertEqual(learning.event_wait(.42), .42)


class AreaTests(unittest.TestCase):
    def test_detector_rejects_allied_ring_and_solid_red_object(self):
        own = SimpleNamespace(position=(460, 262), taking_damage=False)
        view = SimpleNamespace(own=own, enemies=())
        canvas = np.full((540, 960, 3), (45, 92, 107), dtype=np.uint8)
        for color, thickness in (((18, 194, 250), 6), ((239, 35, 30), -1)):
            scene = canvas.copy()
            cv2.ellipse(scene, (460, 262), (48, 36), 0, 0, 360, color, thickness)
            detector = AreaVision()
            for stamp in (1., 1.15):
                self.assertFalse(detector.observe(scene, view, 32, stamp))
        cv2.ellipse(canvas, (460, 262), (48, 36), 0, 0, 360, (242, 29, 39), 6)
        detector = AreaVision()
        self.assertFalse(detector.observe(canvas, view, 32, 1.))
        [zone] = detector.observe(canvas, view, 32, 1.15)
        self.assertAlmostEqual(zone.center[0], 460, delta=4)
        self.assertGreater(zone.radius, 34)

    def test_exit_uses_walkable_space_and_does_not_cross_other_hazard(self):
        zones = (Area((300, 230), 42), Area((370, 234), 25))
        planned = Decision("Atacando", (390, 230), "attack", (420, 230))
        route, leaving = AreaExit().choose(planned, (309, 230), zones, 32,
                                           lambda origin, target: target[1] >= origin[1] and target[0] < 363, 1.)
        self.assertTrue(leaving)
        self.assertEqual(route.action, "hold")
        self.assertGreater(route.move[1], 230)
        self.assertLess(route.move[0], 363)

    def test_one_encounter_counts_time_and_one_first_exit(self):
        exposure = AreaExposure()
        for now in (1., 1.2, 1.4):
            exposure.observe(now, True, .40)
            exposure.moved(now + .1)
        self.assertEqual(exposure.counts["encounters"], 1)
        self.assertEqual(exposure.counts["exposure_ms"], 400)
        self.assertEqual(exposure.counts["escape_ms"], [100])
        exposure.death(1.65)
        self.assertEqual(exposure.counts["deaths"], 1)

    def test_arena_spawns_realistic_timesteps_and_exit_reduces_exposure(self):
        from circuit_arena import simulate_match

        stable = [simulate_match(GEMS, "ash", DEFAULT, seed, case="dano_em_area") for seed in range(10, 22)]
        disabled = [simulate_match(GEMS, "ash", replace(DEFAULT, hazard_margin=-1), seed, case="dano_em_area")
                    for seed in range(10, 22)]
        self.assertLess(sum(row.area_exposure_ms for row in stable), sum(row.area_exposure_ms for row in disabled))


class CircuitMigrationTests(unittest.TestCase):
    def test_keeps_old_certificates_without_merging_versions_or_other_rounds(self):
        entries = []
        for index, brawler, engine, round_id in (
            (1, "ash", "old", "now"), (2, "ash", "old", "now"),
            (3, "8bit", "old", "now"), (4, "8bit", "new", "now"),
            (5, "carl", "old", "old-round"), (6, "carl", "old", "old-round"),
        ):
            entries.append({"attempt_id": str(index), "mode": GEMS, "brawler": brawler, "engine": engine,
                            "training_round": round_id, "venue": "usb", "circuit": CIRCUIT, "source": "device",
                            "started": True, "confirmed": True, "result": "victory", "gems_confirmed": True,
                            "own_gems_collected": 1, "gem_support": True})
        results = _round_reports(entries, venue="usb", engine="new", policy=None, training_round="now")
        self.assertEqual(results[MatchSlot("ash", GEMS)]["current"], 2)
        self.assertEqual(results[MatchSlot("ash", GEMS)]["proof"][0]["engine"], "old")
        self.assertEqual(results[MatchSlot("8bit", GEMS)]["current"], 1)
        self.assertEqual(results[MatchSlot("carl", GEMS)]["current"], 0)


class OperationsTests(unittest.IsolatedAsyncioTestCase):
    async def test_pair_requires_private_chat_and_one_time_code(self):
        updates = [
            {"update_id": 1, "message": {"chat": {"type": "group", "id": -123}, "text": "/start testcode"}},
            {"update_id": 2, "message": {"chat": {"type": "private", "id": 5}, "text": "/start incorrect"}},
            {"update_id": 3, "message": {"chat": {"type": "private", "id": 9}, "text": "/start testcode"}},
        ]
        with TemporaryDirectory() as folder, patch("borabrawl_web.operations.getpass", return_value="1:" + "A" * 25), \
                patch("borabrawl_web.operations.secrets.token_hex", return_value="testcode"), \
                patch("borabrawl_web.operations._telegram_request", new_callable=AsyncMock,
                      side_effect=[{"username": "test_bot"}, updates]):
            root = Path(folder)
            await pair(root)
            path = root / "telegram.json"
            self.assertEqual(read_json(path)["chat"], 9)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    async def test_alerts_are_deduplicated_and_include_resolution(self):
        with TemporaryDirectory() as folder, patch("borabrawl_web.operations._send", new_callable=AsyncMock,
                                                    return_value=True) as send:
            root = Path(folder)
            save_json(root / "telegram.json", {"chat": 9, "token": "test"})
            row = {"phase": "blocked", "id": "incident", "at": time.time(), "screen": "trophy_reward",
                   "seconds": 60, "retries": 2, "detail": "Exemplo"}
            path = root / "data/circuit/lobby_incidents.json"
            save_json(path, [row])
            await alerts(root, root, root)
            await alerts(root, root, root)
            self.assertEqual(send.await_count, 1)
            save_json(path, [row, {**row, "phase": "recovered"}])
            await alerts(root, root, root)
            self.assertEqual(send.await_count, 2)

    async def test_backup_waits_for_live_without_fetching(self):
        with TemporaryDirectory() as folder, patch("borabrawl_web.operations.encoder_idle", return_value=False), \
                patch("borabrawl_web.operations._publish") as publish:
            root = Path(folder)
            save_json(root / "data/circuit/round.json", {"id": "20261127T180000Z-aabbccdd"})
            backup(root, root, root)
            publish.assert_not_called()
            self.assertEqual(read_json(root / "backup-status.json")["state"], "waiting_live")

    async def test_daily_publisher_only_commits_checkpoints_in_detached_worktree(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            repo, remote, state = root / "repo", root / "remote.git", root / "state"
            repo.mkdir()
            remote.mkdir()

            def git(path, *args):
                return subprocess.check_output(["git", "-C", str(path), *args], text=True,
                                               stderr=subprocess.DEVNULL).strip()

            git(remote, "init", "--bare", "-b", "main")
            git(repo, "init", "-b", "main")
            git(repo, "config", "user.email", "test@example.invalid")
            git(repo, "config", "user.name", "Test")
            (repo / "existing.txt").write_text("Original\n")
            git(repo, "add", "existing.txt")
            git(repo, "commit", "-m", "Initial")
            git(repo, "remote", "add", "origin", str(remote))
            git(repo, "push", "origin", "main")
            original = git(repo, "rev-parse", "HEAD")
            (repo / "existing.txt").write_text("Rascunho local\n")
            save_json(state / "data/circuit/round.json", {"id": "20261127T180000Z-aabbccdd"})
            with patch("borabrawl_web.operations.ORIGINS", {str(remote)}), \
                    patch("borabrawl_web.operations.encoder_idle", return_value=True):
                status, published = _publish(repo, state, root)
            self.assertEqual(status, "published")
            self.assertEqual(git(repo, "rev-parse", "HEAD"), original)
            self.assertEqual(git(repo, "status", "--porcelain"), "M existing.txt")
            self.assertEqual(published, git(remote, "rev-parse", "main"))
            self.assertTrue(all(path.startswith("app/training_checkpoints/")
                                for path in git(remote, "diff", "--name-only", original, published).splitlines()))
