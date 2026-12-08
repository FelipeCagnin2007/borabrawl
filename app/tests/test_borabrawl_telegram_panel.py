from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import AsyncMock

from borabrawl_web.telegram_panel import TelegramPanel


class TelegramPanelTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.bot = TelegramPanel(None, Path(folder), Path(folder), None)
        self.bot.pair = {"chat": 42}
        self.bot.send = AsyncMock()
        self.bot.telegram = AsyncMock()
        self.message = {"chat": {"id": 42, "type": "private"}, "from": {"id": 42}}

    def callback(self, data, sender=42):
        return {"callback_query": {"id": "click", "data": data, "message": self.message,
                                   "from": {"id": sender}}}

    async def test_confirmation_is_private_one_use_and_expires(self):
        self.bot.signature = AsyncMock(return_value="revision")
        self.bot.execute = AsyncMock()
        await self.bot.handle(self.callback("ask:game:prestige"))
        nonce = next(iter(self.bot.pending))
        await self.bot.handle(self.callback(f"ok:{nonce}", sender=19))
        self.bot.execute.assert_not_awaited()
        await self.bot.handle(self.callback(f"ok:{nonce}"))
        await self.bot.action
        await self.bot.handle(self.callback(f"ok:{nonce}"))
        self.bot.execute.assert_awaited_once_with("game", "prestige", "revision")
        self.bot.pending["expired"] = (time.monotonic() - 1, "game", "prestige", "revision")
        await self.bot.handle(self.callback("ok:expired"))
        self.bot.execute.assert_awaited_once()

    async def test_status_question_uses_read_only(self):
        self.bot.status = AsyncMock(return_value={"offline": True, "live": {"state": "active"}})
        self.bot.ensure_panel = AsyncMock()
        await self.bot.handle({"message": {**self.message, "text": "O que está rodando?"}})
        self.assertIn("Live: ativo", self.bot.send.call_args.args[0])
        self.bot.ensure_panel.assert_not_awaited()

    async def test_menu_navigation_edits_the_message(self):
        del self.bot.send
        self.bot.status = AsyncMock(return_value={"profile": "prestige", "phase": "running"})
        self.message["message_id"] = 84
        await self.bot.handle(self.callback("menu"))
        method, payload = self.bot.telegram.call_args.args
        self.assertEqual(method, "editMessageText")
        self.assertEqual(payload["message_id"], 84)
        self.assertIn("Prestígio", payload["text"])

    async def test_same_team_approval_does_not_send_again_after_restart(self):
        from circuit_policy import save_json

        save_json(self.bot.config / "telegram.json", self.bot.pair)
        request = {"id": "a", "kind": "party", "subject": "same-room", "expires_at": time.time() + 25}
        self.bot.panel = AsyncMock(return_value={"pending": request, "revision": "first"})
        self.bot.send.return_value = {"message_id": 123}
        await self.bot.notify_collab()
        self.bot.send.assert_awaited_once()
        self.bot.collab_sent.clear()
        self.bot.panel.return_value = {"pending": {**request, "id": "b"}, "revision": "second"}
        await self.bot.notify_collab()
        self.bot.send.assert_awaited_once()
        self.assertIn("b", self.bot.collab_sent)
        self.bot.panel.return_value["in_team"] = True
        await self.bot.notify_collab()
        self.bot.send.assert_awaited_once()
        self.assertEqual(self.bot.telegram.call_args.args[1]["reply_markup"], {"inline_keyboard": []})

    async def test_cold_start_and_battery_wait(self):
        self.bot.signature = AsyncMock(return_value=None)
        self.bot.status = AsyncMock(return_value={"offline": True})
        self.bot.ensure_panel = AsyncMock(return_value={"control_revision": "new"})
        self.bot.panel = AsyncMock(return_value={"battery_wait": {"target": 80}})
        await self.bot.execute("game", "prestige", None)
        self.bot.ensure_panel.assert_awaited_once()
        self.assertEqual(self.bot.panel.call_args.kwargs["body"]["revision"], "new")
        self.assertIn("80%", self.bot.send.call_args.args[0])

    async def test_live_revalidates_before_issuing_a_post(self):
        self.bot.signature = AsyncMock(return_value=("new", ("active", 12)))
        self.bot.panel = AsyncMock()
        await self.bot.execute("live", "stop", ("old", ("active", 3)))
        self.bot.panel.assert_not_awaited()
        self.assertIn("sessão mudou", self.bot.send.call_args.args[0])

    async def test_metrics_expose_confirmed_sample(self):
        report = {"summary": {"confirmed": 4, "matches": 6, "wins": 3, "losses": 0, "second": 1,
                              "trophy_matches": 0, "trophy_delta": 0}}
        self.bot.panel = AsyncMock(side_effect=[report, {"brawlers": []}])
        await self.bot.metrics(["7d", "brawl-ball", "8-Bit"])
        self.assertEqual(self.bot.panel.call_args_list[0].kwargs["params"]["brawler"], "8bit")
        result = self.bot.send.call_args.args[0]
        self.assertIn("4 de 6", result)
        self.assertIn("75%", result)
        self.assertIn("2º lugar: 1", result)
        self.assertIn("Saldo: sem leitura", result)

    async def test_metrics_menu_and_brawler_click(self):
        await self.bot.handle({"message": {**self.message, "text": "/metricas"}})
        callbacks = [item["callback_data"] for row in self.bot.send.call_args.args[1] for item in row]
        self.assertEqual(callbacks[:3], ["metrics:all", "trophies", "pick:all:todos:0"])
        self.bot.panel = AsyncMock(side_effect=[{"brawlers": [{"id": "elprimo", "name": "El Primo"}]},
                                               {"filters": {"brawler": ["shelly"]}}])
        await self.bot.handle(self.callback("pick:all:todos:0"))
        entries = self.bot.send.call_args.args[1]
        self.assertEqual(entries[0][0]["callback_data"], "metrics:all:todos:elprimo")

    async def test_account_total_disagreement_and_pt_br_format(self):
        self.bot.panel = AsyncMock(side_effect=[
            {"account_trophies": {"value": 1269}},
            {"brawlers": [{"id": "shelly", "name": "<Shelly>", "trophies": 1500}]},
        ])
        await self.bot.account_trophies()
        content = self.bot.send.call_args.args[0]
        self.assertIn("aguardando confirmação", content)
        self.assertIn("1.269", content)
        self.assertIn("1.500", content)
        self.assertIn("&lt;Shelly&gt;", content)

    def test_verified_account_reading_only_replaces_the_matching_stale_snapshot(self):
        from circuit_policy import save_json

        checked = {"value": 12836, "observed_at": 200, "source": "lobby_video",
                   "previous_value": 1269, "previous_observed_at": 100}
        save_json(self.bot.panel_data / "validation_roster.json", {"player": "player"})
        save_json(self.bot.panel_data / "account_trophies.json", {"player": checked})
        self.assertEqual(self.bot.freshest_account_total({"value": 1269, "observed_at": 100}), checked)
        newer = {"value": 12840, "observed_at": 300}
        self.assertEqual(self.bot.freshest_account_total(newer), newer)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        from threading import RLock
        from unittest.mock import Mock
        from borabrawl_web.session import Session

        self.session = object.__new__(Session)
        self.session._lock = RLock()
        self.session._selection_pending = False
        self.session._charge_wait = False
        self.session._control_revision = "revision"
        self.session.dashboard = True
        self.session.closing = Mock()
        self.session.closing.is_set.return_value = False
        self.session.closing.wait.return_value = False
        self.session.run = Mock(phase="running")
        self.session.run.stopping_at_lobby = False
        self.session._start_selection = Mock(return_value={"phase": "starting"})
        self.input = {"profile": "prestige", "revision": self.session.control_revision()}

    def test_switch_requires_lobby_and_stopped_engine(self):
        def returned_to_lobby(_):
            self.session.run.phase = "stopped"
            self.session.run.lobby_stop_confirmed = True
            self.session._start_selection.assert_not_called()
            return False

        self.session.closing.wait.side_effect = returned_to_lobby
        self.assertEqual(self.session.select_gameplay(self.input), {"phase": "starting"})
        self.session.run.request_stop_at_lobby.assert_called_once()
        self.session._start_selection.assert_called_once_with("start-prestige", None, None)

    def test_timeout_drops_the_switch(self):
        from unittest.mock import patch
        from borabrawl_web.session import Conflict

        with patch("borabrawl_web.session.time.monotonic", side_effect=[0, 301]):
            with self.assertRaisesRegex(Conflict, "expirou"):
                self.session.select_gameplay(self.input)
        self.session.run.cancel_stop_at_lobby.assert_called_once()
        self.session._start_selection.assert_not_called()
        self.assertFalse(self.session._selection_pending)
