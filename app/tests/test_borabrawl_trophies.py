import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from borabrawl_web.trophies import TrophyPanel


class TrophyPanelTests(TestCase):
    def test_rank_preserves_zero_and_chart_uses_observed_delta_across_prestige(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "logs").mkdir()
            (root / "data/validation_roster.json").write_text(json.dumps(
                {"player": "owner", "brawlers": ["ash", "carl", "shelly"]}))
            (root / "data/prestige.json").write_text(json.dumps({
                "accounts": {"owner": {"order": ["ash", "carl", "shelly"], "brawlers": {
                    "ash": {"trophies": 1, "level": 1, "last_match_at": 98}, "carl": {"trophies": 0},
                }}}
            }))
            (root / "data/account_trophies.json").write_text(json.dumps(
                {"owner": {"value": 12000, "observed_at": 90}}))
            (root / "logs/gameplay_matches.jsonl").write_text(json.dumps({
                "source": "device", "attempt_id": "promotion", "brawler": "ash", "mode": "bounty",
                "result": "victory", "confirmed": True, "trophies_observed": True, "trophy_delta": 10,
                "completed_at": 98, "profile": "prestige", "prestige_account": "owner",
                "trophies": 1009, "prestige_trophies_seen": 1,
            }) + "\n" + json.dumps({
                "source": "device", "attempt_id": "other", "brawler": "ash", "mode": "bounty",
                "result": "defeat", "confirmed": True, "trophies_observed": True, "trophy_delta": -5,
                "completed_at": 99, "profile": "prestige", "prestige_account": "other-owner",
                "trophies": 200, "prestige_trophies_seen": 200,
            }) + "\n")
            panel = TrophyPanel(root)
            self.assertEqual(panel.total()["value"], 12000)
            data = panel.snapshot("24h", ["ash", "carl"], now=100)
            self.assertEqual([row["trophies"] for row in data["brawlers"]], [1, 0, None])
            self.assertEqual(data["series"][0]["points"][-1], 10)
            self.assertEqual(data["series"][1]["points"], [])
            self.assertEqual(panel.snapshot("7d", [], now=100)["series"], [])
            with self.assertRaises(ValueError):
                panel.snapshot("30d", ["unowned"])
