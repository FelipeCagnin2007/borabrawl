import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from circuit_policy import encode, read_json, save_json
from tools.export_circuit_checkpoint import export_checkpoint, restore_checkpoint


class CircuitCheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "device"
        self.state = self.root / "data/circuit"
        self.output = self.root.parent / "github"
        self.episode = "episodes/" + "a" * 32 + ".json"
        save_json(self.state / "round.json", {"id": "20261127T140000Z-12345678", "created_at": 1})

    def test_export_keeps_training_evidence_and_retained_episodes_with_no_account_files(self):
        save_json(self.state / self.episode, {"schema": 2, "actions": [1], "metadata": {
            "mode": "brawl-ball", "brawler": "darryl", "account": "excluded",
        }})
        save_json(self.state / "official_api.json", {"player": "excluded"})
        save_json(self.state / "training.json", {"cycle": 4})
        save_json(self.state / "cycles/000004.json", {"cycle": 4})
        save_json(self.state / "cycles/000005.json", {"cycle": 5})
        plan = {"kind": "custom", "events": [{"mode": "heist", "brawlers": ["brock"]}]}
        save_json(self.state / "custom/plan.json", plan)
        save_json(self.state / "custom/training.json", {"cycle": 1})
        save_json(self.state / "custom/cycles/000001.json", {"cycle": 1})
        save_json(self.state / "custom/cycles/000002.json", {"cycle": 2})
        log = self.root / "logs/gameplay_matches.jsonl"
        log.parent.mkdir()
        log.write_text(encode({"source": "device", "attempt_id": "1", "started": True, "confirmed": True,
                               "mode": "brawl-ball", "brawler": "darryl", "player": "excluded"}) + "\n")

        report = export_checkpoint(self.root, self.output)
        active = report["rounds"][0]
        self.assertEqual((active["cycle"], active["episodes"], active["matches"]), (4, 1, 1))
        archive = self.output / active["bundle"]
        initial = archive.read_bytes()
        (self.state / self.episode).unlink()
        export_checkpoint(self.root, self.output)
        self.assertEqual(archive.read_bytes(), initial)
        self.assertNotIn(b"excluded", gzip.decompress(initial))

        restored = self.output / "restored"
        restored.mkdir()
        restore_checkpoint(archive, restored)
        self.assertEqual(read_json(restored / "data/circuit" / self.episode)["actions"], [1])
        self.assertTrue((restored / "data/circuit/device_policy.json").is_file())
        self.assertFalse((restored / "data/circuit/cycles/000005.json").exists())
        self.assertEqual(read_json(restored / "data/circuit/custom/plan.json"), plan)
        self.assertTrue((restored / "data/circuit/custom/cycles/000001.json").exists())
        self.assertFalse((restored / "data/circuit/custom/cycles/000002.json").exists())
        with self.assertRaisesRegex(ValueError, "diretório vazio"):
            restore_checkpoint(archive, restored)

    def test_restore_rejects_paths_outside_the_training_layout(self):
        archive = self.root.parent / "invalid.json.gz"
        archive.write_bytes(gzip.compress(encode({"schema": 1, "round": {"id": "20261127T140000Z-12345678"},
                                                   "files": {"../../settings.json": {}}, "matches": []}).encode()))
        target = self.output / "restored"
        with self.assertRaisesRegex(ValueError, "caminho de treinamento inválido"):
            restore_checkpoint(archive, target)
        self.assertFalse(target.exists())
