import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import AsyncMock, patch

from borabrawl_web.watchdog import observe, should_call, tick


ACTIVE = {"phase": "running", "phone": "ready", "game_state": "match"}
FRAME = {"body": bytes([50] * 684).hex(), "clock": bytes([50] * 360).hex()}


class WatchdogTests(unittest.TestCase):
    def test_exhausted_gift_calls_ahead_of_generic_timeout_and_respects_pause(self):
        gift = {**FRAME, "screen": "phone_event_gift"}
        status = {**ACTIVE, "lobby_health": {"screen": "phone_event_gift", "seconds": 61,
                                          "incident": {"id": "gift1", "phase": "blocked"}}}
        pending = {**ACTIVE, "lobby_health": {"screen": "phone_event_gift", "seconds": 12}}
        first = observe(pending, {}, gift, 1000)
        self.assertFalse(should_call(first, 1000))
        exhausted = observe(status, first, gift, 1049)
        self.assertEqual(exhausted["incident"], "gift1")
        self.assertTrue(should_call(exhausted, 1049))
        self.assertFalse(should_call(observe({**status, "phase": "paused"}, exhausted, gift, 1050), 1050))

    def test_another_device_session_does_not_start_a_recovery_call(self):
        previous = observe(ACTIVE, {}, FRAME, 1000)
        previous["sampled_at"] = 1190
        state = observe({**ACTIVE, "game_state": "phone session conflict"}, previous, FRAME, 1200)
        self.assertEqual(state, {})
        self.assertFalse(should_call(state, 1200))

    def test_only_calls_after_three_minutes_without_progress(self):
        state = {}
        for now in range(1000, 1180, 15):
            state = observe(ACTIVE, state, FRAME, now)
            self.assertFalse(should_call(state, now))
        state = observe(ACTIVE, state, FRAME, 1180)
        self.assertTrue(should_call(state, 1180))
        self.assertEqual(observe({**ACTIVE, "battery_wait": {"target": 80}}, state, FRAME, 1200), {})
        self.assertEqual(observe({**ACTIVE, "phase": "paused"}, state, FRAME, 1200), {})

    def test_moving_game_clock_and_new_match_result_reset_the_watch(self):
        previous = {}
        for now in range(1000, 1350, 15):
            clock = bytes([60 if (now // 15) % 2 else 150] * 40 + [50] * 320).hex()
            previous = observe(ACTIVE, previous, {**FRAME, "clock": clock}, now)
            self.assertFalse(should_call(previous, now))
        updated = observe({**ACTIVE, "gameplay": {"last_attempt": "new"}}, previous, FRAME, 1360)
        self.assertEqual(updated["since"], 1360)

    def test_dispatch_alone_does_not_mark_a_lobby_recovered(self):
        status = {"phase": "stopped", "phone": "ready", "error": "Falhou ao voltar ao lobby.",
                  "lobby_health": {"screen": "claw_reward", "seconds": 190}}
        with TemporaryDirectory() as folder, patch("borabrawl_web.watchdog.sample", AsyncMock(return_value=(status, None))), patch(
            "borabrawl_web.watchdog.dispatch", return_value="Caso verificado."
        ) as call:
            path = Path(folder)
            tick(path, path)
            tick(path, path)
            call.assert_called_once()
            self.assertEqual(json.loads((path / "lobby-codex.json").read_text())["phase"], "error")

    def test_verified_reward_overrides_stale_match_and_requires_fresh_progress(self):
        reward = {**FRAME, "screen": "phone_skin_reward"}
        now = time.time()
        previous = observe(ACTIVE, {}, reward, now - 181)
        previous["sampled_at"] = now - 5
        self.assertEqual(previous["scene"], "phone_skin_reward")
        advanced = {**ACTIVE, "gameplay": {"last_attempt": "novo recibo"}}
        with TemporaryDirectory() as folder, patch(
            "borabrawl_web.watchdog.sample", AsyncMock(side_effect=[(ACTIVE, reward), (advanced, FRAME)])
        ), patch("borabrawl_web.watchdog.dispatch", return_value="Tela verificada."):
            path = Path(folder)
            (path / "lobby-watch.json").write_text(json.dumps(previous))
            tick(path, path)
            self.assertEqual(json.loads((path / "lobby-codex.json").read_text())["phase"], "completed")


if __name__ == "__main__":
    unittest.main()
