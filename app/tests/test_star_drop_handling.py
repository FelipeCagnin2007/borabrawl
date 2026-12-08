import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2

from stage_manager import StageManager
from state_finder import get_in_game_state, get_star_drop_type, is_in_phone_event_gift


class DummyDropWindowController:
    def __init__(self):
        self._screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.clicks = []
        self.long_presses = []
        self.swipes = []
        self.keys_released = []

    def screenshot(self):
        return self._screenshot

    def click(self, x, y, delay=0):
        self.clicks.append((x, y, delay))

    def long_press(self, x, y, duration=1.15):
        self.long_presses.append((x, y, duration))

    def swipe(self, x, y, end_x, end_y, duration):
        self.swipes.append((x, y, end_x, end_y, duration))

    def keys_up(self, keys):
        self.keys_released.append(keys)


class StarDropHandlingTests(unittest.TestCase):
    @patch("stage_manager.get_star_drop_type", return_value="standard")
    def test_phone_does_not_tap_again_when_the_reward_frame_is_stale(self, _):
        class PhoneDropWindow(DummyDropWindowController):
            brawl_ball_vision = True

        manager = object.__new__(StageManager)
        manager.window_controller = PhoneDropWindow()
        manager.runtime_control = None
        with patch.object(manager, "_sleep_interruptible", return_value=False):
            manager.handle_star_drop()
        self.assertEqual(len(manager.window_controller.clicks), 1)

    def test_chaos_drop_requires_the_badge_and_a_rarity_title(self):
        image = np.full((456, 960, 3), (172, 80, 154), dtype=np.uint8)
        image[30:65, 440:570] = (10, 10, 10)
        image[131:365, 379:631] = (26, 4, 43)
        image[246:278, 444:485] = (146, 26, 245)
        image[246:278, 525:569] = (146, 26, 245)
        with patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"), patch(
            "state_finder._phone_text_cache", {}
        ), patch("state_finder.extract_text_strings", return_value=["Épico"]):
            self.assertEqual(get_star_drop_type(image), "chaos")
            self.assertEqual(get_in_game_state(image), "star_drop")
            image[246:278, 525:569] = (26, 4, 43)
            self.assertIsNone(get_star_drop_type(image))

    @patch("stage_manager.get_star_drop_type", side_effect=["chaos", "chaos", None])
    def test_chaos_drop_taps_the_badge_and_stops_when_it_disappears(self, _drop_type):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None
        with patch.object(manager, "_sleep_interruptible", return_value=False) as settle:
            manager.handle_star_drop()

        self.assertEqual(manager.window_controller.clicks, [(1008, 602, 0.04)] * 2)
        self.assertEqual([call.args for call in settle.call_args_list], [(0.45,), (0.45,)])

    def test_mega_quests_gift_takes_priority_over_a_false_scoreboard(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[25:65, 125:650] = (245, 245, 245)
        image[342:810, 820:1195] = (27, 200, 58)
        image[385:750, 1015:1060] = (10, 10, 10)
        with (patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"),
              patch("state_finder._phone_text_cache", {}),
              patch("state_finder.extract_text_strings", return_value=["Megamissões"]),
              patch("state_finder.has_brawl_ball_scoreboard", return_value=True)):
            self.assertEqual(get_star_drop_type(image), "event_gift")
            self.assertEqual(get_in_game_state(image, distinguish_daily_series=True), "phone_event_gift")
            image[342:810, 820:1195] = (0, 0, 0)
            self.assertEqual(get_in_game_state(image, distinguish_daily_series=True), "match")

    def test_daily_gift_accepts_observed_ocr_typo_when_box_is_present(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[25:65, 125:650] = (245, 245, 245)
        image[342:810, 820:1195] = (26, 18, 196)
        image[420:760, 990:1060] = (10, 10, 10)
        with patch("state_finder._phone_text_cache", {}), patch(
            "state_finder.extract_text_strings", return_value=["Vitórias Diartas Mítico"]
        ):
            self.assertTrue(is_in_phone_event_gift(image))
            image[342:810, 820:1195] = 0
            self.assertFalse(is_in_phone_event_gift(image))

    def test_phone_gift_waits_out_flash_and_stops_on_different_screen(self):
        class Phone(DummyDropWindowController):
            brawl_ball_vision = True

        manager = object.__new__(StageManager)
        manager.window_controller = Phone()
        manager.runtime_control = None
        first = manager.window_controller._screenshot
        first[30:80, 140:600:2] = 255
        flash = first.copy()
        flash[250:790] = 255
        recovered = first.copy()
        next_screen = np.zeros_like(first)
        with (patch("stage_manager.get_star_drop_type", side_effect=["event_gift", None, "event_gift", None]),
              patch.object(manager, "_next_phone_reward_frame", side_effect=[flash, recovered, next_screen]) as capture):
            manager.handle_star_drop()
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(len(manager.window_controller.long_presses), 1)
        self.assertEqual(len(manager.window_controller.clicks), 1)

    @patch("stage_manager.get_star_drop_type", side_effect=["event_gift", "event_gift", None])
    def test_mega_quests_gift_stops_tapping_on_the_next_screen(self, _):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None
        with patch.object(manager, "_sleep_interruptible", return_value=False):
            manager.handle_star_drop()
        self.assertEqual(manager.window_controller.clicks, [(912, 680, 0.04)])
        self.assertEqual(manager.window_controller.long_presses, [(912, 680, 4.0)])

    @patch("stage_manager.get_star_drop_type", side_effect=["event_gift"] * 5 + [None])
    def test_event_gift_swipes_if_the_short_taps_do_not_open_it(self, _):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None
        with patch.object(manager, "_sleep_interruptible", return_value=False):
            manager.handle_star_drop()
        self.assertEqual(manager.window_controller.clicks, [(912, 680, 0.04)] * 3)
        self.assertEqual(manager.window_controller.swipes, [(989, 346, 989, 842, .50)])
        self.assertEqual(manager.window_controller.long_presses, [(912, 680, 4.0)])

    def test_rare_drop_has_no_opening_prompt_after_partial_taps(self):
        image = np.full((540, 960, 3), (60, 185, 35), dtype=np.uint8)
        image[33:61, 438:570] = (0, 0, 0)
        image[216:372, 441:590] = (17, 185, 239)
        image[205:315, 500:605] = (246, 246, 246)
        image[284:344, 468:523] = (0, 0, 0)
        with patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"), patch(
            "state_finder._phone_text_cache", {}
        ), patch("state_finder.extract_text_strings", return_value=["Raro"]):
            self.assertEqual(get_star_drop_type(image), "standard")

        image[105:438, 845:942] = (150, 90, 20)
        with patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"), patch(
            "state_finder.extract_text_strings", return_value=["Raro"]
        ):
            self.assertIsNone(get_star_drop_type(image))

    def test_green_reward_like_screen_does_not_trigger_without_template(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        green_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (58, 230, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[110:850, 430:1330] = green_bgr
        image[30:100, 20:430] = (245, 245, 245)

        self.assertIsNone(get_star_drop_type(image))
        self.assertNotEqual(get_in_game_state(image), "star_drop")
        self.assertNotEqual(get_in_game_state(image), "daily_star_drop")

    def test_daily_wins_drop_screen_triggers_standard_star_drop(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        green_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (58, 230, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[90:850, 430:1330] = green_bgr
        image[30:125, 20:520] = (245, 245, 245)
        image[55:125, 40:520] = (10, 10, 10)
        image[45:155, 730:1160] = green_bgr
        image[70:150, 760:1160] = (10, 10, 10)
        image[260:760, 760:1160] = (35, 190, 245)
        image[430:620, 845:1075] = (5, 5, 5)
        image[300:390, 850:980] = (245, 245, 245)

        self.assertEqual(get_star_drop_type(image), "standard")
        self.assertEqual(get_in_game_state(image), "daily_star_drop")

    def test_daily_wins_tap_and_hold_drop_uses_long_press_type(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        purple_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (145, 210, 180), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        cyan_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (96, 180, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        pink_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (155, 160, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[:] = purple_bgr
        image[30:125, 20:520] = (245, 245, 245)
        image[55:125, 40:520] = (10, 10, 10)
        image[200:600, 590:880] = cyan_bgr
        image[200:600, 880:1160] = pink_bgr
        image[245:520, 690:1080] = (245, 245, 245)
        image[330:485, 800:970] = (5, 5, 5)
        image[780:850, 720:1200] = (245, 245, 245)
        image[805:875, 700:1220] = (5, 5, 5)

        self.assertEqual(get_star_drop_type(image), "daily_hold")
        self.assertEqual(get_in_game_state(image), "daily_star_drop")

    def test_starr_nova_template_uses_long_press_type(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:] = (245, 245, 245)
        cyan_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (90, 220, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        magenta_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (150, 210, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[80:180, 220:1700] = cyan_bgr
        image[880:980, 220:1700] = magenta_bgr
        template_path = Path("images/star_drop_types/starr_nova_star_drop.png")
        template = cv2.imread(str(template_path))
        self.assertIsNotNone(template)

        x, y, w, h = 790, 350, 350, 350
        th, tw = template.shape[:2]
        px = x + (w - tw) // 2
        py = y + (h - th) // 2
        image[py:py + th, px:px + tw] = template

        self.assertEqual(get_star_drop_type(image), "starr_nova_hold")
        self.assertEqual(get_in_game_state(image), "nova_star_drop")

    def test_starr_nova_template_without_screen_context_is_ignored(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        template = cv2.imread("images/star_drop_types/starr_nova_star_drop.png")
        self.assertIsNotNone(template)

        x, y, w, h = 790, 350, 350, 350
        th, tw = template.shape[:2]
        px = x + (w - tw) // 2
        py = y + (h - th) // 2
        image[py:py + th, px:px + tw] = template

        self.assertIsNone(get_star_drop_type(image))
        self.assertNotEqual(get_in_game_state(image), "nova_star_drop")

    @patch("stage_manager.time.sleep", return_value=None)
    @patch("stage_manager.get_star_drop_type", return_value="daily_hold")
    def test_daily_wins_tap_and_hold_drop_uses_long_clicks(self, *_):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None

        manager.handle_star_drop()

        self.assertEqual(manager.window_controller.clicks, [])
        self.assertEqual(len(manager.window_controller.long_presses), 2)
        self.assertTrue(all(press[2] == 1.15 for press in manager.window_controller.long_presses))
        self.assertEqual(manager.window_controller.keys_released, [list("wasd")])

    @patch("stage_manager.time.sleep", return_value=None)
    @patch("stage_manager.get_star_drop_type", side_effect=["starr_nova_hold", None])
    def test_starr_nova_drop_uses_five_second_hold_first(self, *_):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None

        manager.handle_star_drop()

        self.assertEqual(manager.window_controller.clicks, [])
        self.assertEqual(len(manager.window_controller.long_presses), 1)
        self.assertEqual(manager.window_controller.long_presses[0][2], 5.0)
        self.assertEqual(manager.window_controller.keys_released, [list("wasd")])

    @patch("stage_manager.time.sleep", return_value=None)
    @patch("stage_manager.get_star_drop_type", side_effect=["starr_nova_hold", "starr_nova_hold", None])
    def test_starr_nova_drop_tries_ten_seconds_when_still_detected(self, *_):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None

        manager.handle_star_drop()

        self.assertEqual(manager.window_controller.clicks, [])
        self.assertEqual([press[2] for press in manager.window_controller.long_presses], [5.0, 10.0])
        self.assertEqual(manager.window_controller.keys_released, [list("wasd")])

    @patch("stage_manager.time.sleep", return_value=None)
    @patch("stage_manager.get_star_drop_type", return_value="standard")
    def test_standard_star_drop_uses_five_fast_clicks(self, *_):
        manager = object.__new__(StageManager)
        manager.window_controller = DummyDropWindowController()
        manager.runtime_control = None

        manager.handle_star_drop()

        self.assertEqual(len(manager.window_controller.clicks), 5)
        self.assertEqual(manager.window_controller.long_presses, [])
        self.assertTrue(all(click[2] == 0.04 for click in manager.window_controller.clicks))
        self.assertEqual(manager.window_controller.keys_released, [list("wasd")])

    def test_exact_standard_template_triggers_standard_star_drop(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        green_bgr = cv2.cvtColor(
            np.full((1, 1, 3), (58, 230, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[75:905, 340:1580] = green_bgr
        image[20:175, 690:1230] = (80, 245, 80)
        template_path = Path("images/star_drop_types/star_drop.png")
        template = cv2.imread(str(template_path))
        self.assertIsNotNone(template)

        x, y, w, h = 790, 350, 350, 350
        th, tw = template.shape[:2]
        px = x + (w - tw) // 2
        py = y + (h - th) // 2
        image[py:py + th, px:px + tw] = template

        self.assertEqual(get_star_drop_type(image), "standard")
        self.assertEqual(get_in_game_state(image), "star_drop")

    def test_standard_template_without_drop_background_is_ignored(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        template = cv2.imread("images/star_drop_types/star_drop.png")
        self.assertIsNotNone(template)

        x, y, w, h = 790, 350, 350, 350
        th, tw = template.shape[:2]
        px = x + (w - tw) // 2
        py = y + (h - th) // 2
        image[py:py + th, px:px + tw] = template

        self.assertIsNone(get_star_drop_type(image))
        self.assertNotEqual(get_in_game_state(image), "star_drop")

    def test_special_template_without_drop_context_is_ignored(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        template = cv2.imread("images/star_drop_types/angelic_star_drop.png")
        self.assertIsNotNone(template)

        x, y, w, h = 790, 350, 350, 350
        th, tw = template.shape[:2]
        px = x + (w - tw) // 2
        py = y + (h - th) // 2
        image[py:py + th, px:px + tw] = template

        self.assertIsNone(get_star_drop_type(image))
        self.assertNotEqual(get_in_game_state(image), "star_drop")


if __name__ == "__main__":
    unittest.main()
