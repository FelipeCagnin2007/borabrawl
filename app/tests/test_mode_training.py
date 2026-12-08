from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from brawl_ball_combat import Decision
from brawl_ball_vision import CombatFrame, Fighter
from borabrawl_web.circuit_training import CircuitTraining
from circuit_arena import Arena
from circuit_policy import Tuning
from circuit_rules import BALL, TRIO
from mode_training import best_returns, compare, next_probe, start
from tactical_policy import FEATURES, LAYERS, eligible, features, load_model, save_model
from tools.train_modes import _focus


class ModeTrainingTest(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        self.state = Path(self.folder)
        self.generation = start(self.state)["id"]

    def result(self, arm, index, *, win, deaths=0, trophies=8, arena=78):
        return {"source": "device", "confirmed": True, "started": True, "map_id": arena,
                "map": "Mapa", "brawler": "bull", "mode": TRIO, "game_build": "9", "power": 9,
                "profile": "prestige", "verified_start": 580, "completed_at": index,
                "trophies_observed": True, "trophy_delta": trophies, "prestige_cycle_seconds": 93,
                "result": "1st" if win else "2nd", "gesture_ms": {"p95": 245},
                "statistics_confirmed": True, "statistics": {"eliminations": 2 if win else 0, "deaths": deaths},
                "mode_training": {"generation": self.generation, "stage": "trial", "version": "same", "arm": arm}}

    def test_matrix_is_resumable_including_brawlers_outside_top_three(self):
        probe, info, _ = next_probe(self.state, [], ("bull",), {TRIO, BALL}, TRIO, build="9")
        self.assertEqual((probe.mode, probe.brawler), (TRIO, "bull"))
        self.assertEqual(info["stage"], "coverage")
        row = self.result("reference", 1, win=True)
        row["mode_training"] = info
        self.assertIsNone(next_probe(self.state, [row], ("bull",), {TRIO, BALL}, TRIO, build="9"))
        farm = [{**row, "completed_at": index, "mode_training": {**info, "stage": "farm"}}
                for index in range(2, 8)]
        second, _, _ = next_probe(self.state, [row, *farm], ("bull",), {TRIO, BALL}, TRIO, build="9")
        self.assertEqual(second.mode, BALL)
        self.assertEqual(start(self.state)["id"], self.generation)

    def test_promotion_needs_comparable_real_receipts_and_protects_trophies(self):
        before = [self.result("reference", i, win=i % 2 == 0) for i in range(20)]
        better = [self.result("candidate", i + 20, win=i % 4 != 0) for i in range(20)]
        self.assertEqual(compare(before + better, TRIO)["state"], "accepted")
        self.assertEqual(compare(before + [{**row, "trophy_delta": 3} for row in better], TRIO)["state"], "collecting")
        self.assertEqual(compare(before + [{**row, "map_id": 97} for row in better], TRIO)["paired"], 0)

    def test_coverage_can_advance_between_repeat_trials_for_high_return_modes(self):
        coverage = {"showdown-trio/bull": {"cycle": 1}}
        returns = {"showdown-trio/bull": {"established": True, "rate": 180}}
        self.assertEqual(_focus(("bull",), coverage, returns, 2), (TRIO, "bull"))
        self.assertNotEqual(_focus(("bull",), coverage, returns, 8), (TRIO, "bull"))

    def test_alternative_labels_are_measured_without_mutating_the_parent_game(self):
        arena = Arena(TRIO, "bo", Tuning(), 7, portfolio=True)
        arena.limit, arena.walls = 1, ()
        hero, victim = arena.hero, arena.actors[3]
        arena.actors = [hero, victim]
        arena.rng.seed(1)
        hero.position, victim.position, victim.hp = (480, 300), (480, 180), 200
        shot = Decision("Disparo", action="attack", target=victim.position, ability=hero.profile.attack)
        self.assertEqual(arena._compare_coaching_actions(Decision("Segurando"), shot), 1)
        self.assertEqual((arena.tick, arena.kills, victim.hp), (0, 0, 200))

    def test_processing_fps_can_throttle_with_no_gesture_samples(self):
        trainer = CircuitTraining(self.state, self.state / "history.jsonl")
        with patch.object(trainer, "_has_space", return_value=True), patch.object(trainer, "_signal") as signal:
            for _ in range(15):
                trainer.tick(playing=True, fps=59, processed_fps=10, paused=True)
            trainer._phase = "training"
            trainer._process = Mock()
            trainer._process.poll.return_value = None
            for _ in range(3):
                trainer.tick(playing=True, fps=59, processed_fps=7)
        status = trainer.runtime_status()
        self.assertEqual(status["phase"], "throttled")
        self.assertEqual(status["device_impact"]["with_training"]["processed_fps"], 7)
        self.assertNotIn("gesture_p95", status["device_impact"]["without_training"])
        signal.assert_called_once()

    def test_returns_use_verified_corrections_without_counting_a_second_match(self):
        match = {**self.result("reference", 10, win=True), "attempt_id": "match", "prestige_cycle_seconds": 120,
                 "trophies_observed": False, "mode_training": {"stage": "farm"}}
        receipt = {"trophy_adjusts": "match", "trophy_delta": 5}
        row = best_returns([match, receipt], now=20)["showdown-trio/bull"]
        self.assertEqual((row["matches"], row["trophies"], row["rate"]), (1, 5, 150))

    def test_damaging_utility_attacks_apply_hit_damage_in_the_portfolio(self):
        arena = Arena(TRIO, "bo", Tuning(), 7, portfolio=True)
        arena.walls = ()
        hero, victim = arena.hero, arena.actors[3]
        hero.position, victim.position = (480, 300), (480, 180)
        ability = hero.profile.attack
        self.assertTrue(ability.utility)
        before = victim.hp
        shot = Decision("Disparo", action="attack", target=victim.position, ability=ability)
        self.assertEqual(arena._cast(hero, shot, 0), ("attack", False))
        self.assertLess(victim.hp, before)

    def test_portable_numpy_scorer_and_movement_guard(self):
        own = Fighter((480, 300), fraction=.8, ammo=(2, 2))
        view = CombatFrame(own, (Fighter((490, 170), fraction=.3),), (), (1, 0), 18)
        control = Decision("Segurando")
        alternative = Decision("Cobrindo", move=(510, 305))
        vector = features(TRIO, view, control, alternative, 32)
        self.assertEqual(vector.shape, (FEATURES,))
        self.assertTrue(eligible(TRIO, view, alternative, control, 32, lambda a, b: True, lambda a, b: True))
        self.assertFalse(eligible(TRIO, view, alternative, control, 32, lambda a, b: True, lambda a, b: False))
        weights = tuple(np.zeros(shape, dtype=np.float32) for shape in LAYERS)
        path = save_model(self.state, weights)
        self.assertEqual(load_model(path).score(vector), .5)
