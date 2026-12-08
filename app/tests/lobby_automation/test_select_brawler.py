from itertools import chain, repeat
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from lobby_automation import LobbyAutomation


class TestLobbyAutomation(unittest.TestCase):

    @patch("lobby_automation.load_toml_as_dict")
    def setUp(self, mock_load_toml):
        mock_load_toml.return_value = {"lobby": {"brawler_btn": (0, 0), "select_btn": (0, 0)}}
        self.mock_window_controller = MagicMock()
        self.mock_window_controller.width_ratio = 1
        self.mock_window_controller.height_ratio = 1
        self.lobby = LobbyAutomation(self.mock_window_controller)

    @patch("lobby_automation.get_state", return_value="brawler_selection")
    @patch.object(LobbyAutomation, "open_brawler_selection", return_value=True)
    @patch.object(LobbyAutomation, "_verify_brawler_detail_card", return_value=True)
    @patch.object(LobbyAutomation, "_collect_easyocr_grid_matches")
    def test_can_select_brawlers(self, mock_matches, *_):
        """Tests EasyOCR-driven brawler selection clicks the portrait above the label."""
        box = {
            "center": (500, 400),
            "top_left": (470, 380),
            "top_right": (530, 380),
            "bottom_left": (470, 420),
            "bottom_right": (530, 420),
        }
        mock_matches.return_value = [(2.0, "shelly", box, "shelly")]

        test_image = np.zeros((540, 960, 3), dtype=np.uint8)
        self.mock_window_controller.screenshot.return_value = test_image

        self.lobby.coords_cfg = {"lobby": {"brawler_btn": (0, 0), "select_btn": (260, 991)}}
        self.assertTrue(self.lobby.select_brawler("shelly"))
        self.assertTrue(self.mock_window_controller.click.called)

    def test_phone_refreshes_ocr_when_returning_from_a_card_shifts_the_grid(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        before = np.zeros((540, 960, 3), dtype=np.uint8)
        shifted = np.full_like(before, 60)
        self.mock_window_controller.screenshot.side_effect = (before, before.copy(), shifted)
        matches = [(2.0, "carl", {"center": (800, 320)}, "CARL")]
        with (patch.object(self.lobby, "_interrupted", return_value=False),
              patch.object(self.lobby, "_select_button_visible", return_value=True),
              patch.object(self.lobby, "_verify_brawler_detail_card", return_value=False),
              patch.object(self.lobby, "press_back") as go_back,
              patch("lobby_automation.time.sleep", return_value=None)):
            self.assertFalse(self.lobby._attempt_easyocr_pick("carl", "carl", before, matches))
        go_back.assert_called_once_with()
        self.mock_window_controller.click.assert_called_once()

    def test_phone_can_select_a_stable_label_while_another_portrait_animates(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        grid = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.putText(grid, "NAJIA", (209, 408), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        animated = grid.copy()
        animated[140:380, 420:840] = 100
        card = np.full_like(grid, 120)
        self.mock_window_controller.screenshot.side_effect = (animated, card)
        box = {"center": (241, 400), "top_left": (208, 389), "bottom_right": (273, 411)}
        matched = [(2.0, "najia", box, "NAJIA")]
        with (patch.object(self.lobby, "_select_button_visible", return_value=True),
              patch.object(self.lobby, "_verify_brawler_detail_card", return_value=True),
              patch.object(self.lobby, "_confirm_phone_lobby", return_value=True),
              patch("phone_trophies.read_brawler_card_power_level", return_value=7),
              patch("lobby_automation.time.sleep", return_value=None)):
            self.assertTrue(self.lobby._attempt_easyocr_pick("najia", "najia", grid, matched))
        shifted = np.roll(animated, 20, axis=1)
        self.assertFalse(self.lobby._phone_grid_label_still_in_place(grid, shifted, box))

    def test_phone_keeps_power_of_the_confirmed_card(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        grid = np.zeros((540, 960, 3), dtype=np.uint8)
        card = np.full_like(grid, 120)
        self.mock_window_controller.screenshot.side_effect = (grid, card)
        matches = [(2.0, "colt", {"center": (800, 320)}, "COLT")]
        with (patch.object(self.lobby, "_select_button_visible", return_value=True),
              patch.object(self.lobby, "_verify_brawler_detail_card", return_value=True),
              patch.object(self.lobby, "_confirm_phone_lobby", return_value=True),
              patch("phone_trophies.read_brawler_card_power_level", return_value=7) as read,
              patch("lobby_automation.time.sleep", return_value=None)):
            self.assertTrue(self.lobby._attempt_easyocr_pick("colt", "colt", grid, matches))
        self.assertIs(read.call_args.args[0], card)
        self.assertEqual(self.lobby.last_verified_power, 7)

    def test_phone_rechecks_a_fresh_card_when_the_first_name_read_is_empty(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        self.lobby.known_brawler_names.add("carl")
        grid = np.zeros((540, 960, 3), dtype=np.uint8)
        opening = np.full_like(grid, 50)
        partial_card = np.full_like(grid, 120)
        ready_card = np.full_like(grid, 180)
        self.mock_window_controller.screenshot.side_effect = (grid, opening, partial_card, partial_card, ready_card)
        matches = [(2.0, "carl", {"center": (800, 320)}, "CARL")]

        with (patch.object(self.lobby, "_select_button_visible", side_effect=lambda frame: frame is not opening),
              patch.object(self.lobby, "_detail_card_texts", side_effect=([], ["CARL"])) as recognize,
              patch.object(self.lobby, "_confirm_phone_lobby", return_value=True),
              patch("phone_trophies.read_brawler_card_power_level", return_value=7) as read_power,
              patch("lobby_automation.time.sleep", return_value=None)):
            self.assertTrue(self.lobby._attempt_easyocr_pick("carl", "carl", grid, matches))

        self.assertEqual(recognize.call_count, 2)
        self.assertIs(read_power.call_args.args[0], ready_card)

    def test_phone_first_reads_the_full_grid_and_leaves_time_to_confirm_the_card(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        self.lobby._selection_deadline = 10.5
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        self.mock_window_controller.screenshot.return_value = frame
        matches = [(2.0, "bull", {"center": (320, 400)}, "BULL")]

        def pick(*args, **kwargs):
            self.assertEqual(self.lobby._selection_deadline, 16)
            return True

        with (patch.object(self.lobby, "_dismiss_open_detail_card"),
              patch.object(self.lobby, "_dismiss_phone_dialog", return_value=False),
              patch("lobby_automation.is_in_lobby", return_value=False),
              patch("lobby_automation.time.monotonic", return_value=10),
              patch.object(self.lobby, "_run_easyocr_on_brawler_grid") as read_grid,
              patch.object(self.lobby, "_collect_easyocr_grid_matches", return_value=matches),
              patch.object(self.lobby, "_attempt_easyocr_pick", side_effect=pick)):
            self.assertTrue(self.lobby._select_brawler_on_open_grid("bull", max_scrolls=1))

        read_grid.assert_called_once_with(frame, 1.35, include_left=True)
        self.assertEqual(self.lobby._selection_deadline, 10.5)

    def test_phone_advances_a_readable_page_to_find_a_brawler_off_screen(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        self.lobby.known_brawler_names.update(("barley", "elprimo", "bull"))
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        self.mock_window_controller.screenshot.return_value = frame
        box = {"center": (320, 390)}
        first_page = [{"text": name, "confidence": 0.9, "box": box} for name in ("BARLEY", "EL PRIMO")]
        second_page = [{"text": "BULL", "confidence": 0.9, "box": box}]

        with (patch.object(self.lobby, "_dismiss_open_detail_card"),
              patch.object(self.lobby, "_dismiss_phone_dialog", return_value=False),
              patch("lobby_automation.is_in_lobby", return_value=False),
              patch.object(self.lobby, "_is_probable_grid_label", return_value=True),
              patch.object(self.lobby, "_run_easyocr_on_brawler_grid",
                           side_effect=(first_page, second_page)) as read_grid,
              patch.object(self.lobby, "_scroll_brawler_grid") as scroll,
              patch.object(self.lobby, "_attempt_easyocr_pick", return_value=True) as pick):
            self.assertTrue(self.lobby._select_brawler_on_open_grid("bull", max_scrolls=2))

        self.assertEqual([read.args[1] for read in read_grid.call_args_list], [1.35, 1.35])
        scroll.assert_called_once_with(1, 1, direction="down")
        self.assertEqual(pick.call_args.args[3][0][1], "bull")

    def test_phone_search_waits_for_the_keyboard_and_checks_the_returned_card(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        initial = np.zeros((540, 960, 3), dtype=np.uint8)
        initial[:, :, 2] = 180
        initial[15:38, 707:720] = 255
        keyboard = initial.copy()
        keyboard[300:500, 50:900] = 35
        result = initial.copy()
        result[14:42, 811:838] = (230, 27, 28)
        self.assertIsNone(self.lobby._phone_brawler_search_state(np.zeros_like(initial)))
        self.assertEqual(self.lobby._phone_brawler_search_state(initial), (False, False))
        self.assertEqual(self.lobby._phone_brawler_search_state(keyboard), (True, False))
        self.assertEqual(self.lobby._phone_brawler_search_state(result), (False, True))
        self.mock_window_controller.screenshot.side_effect = chain((initial, initial, keyboard), repeat(result))
        found = [{"text": "EL PRIMO", "confidence": .93, "box": {"center": (300, 191)}}]

        with (patch.object(type(self.mock_window_controller), "submit_lobby_search", create=True,
                           return_value=True) as submit,
              patch.object(self.lobby, "_run_easyocr_on_brawler_grid", return_value=found) as read,
              patch.object(self.lobby, "_attempt_easyocr_pick", return_value=True) as pick):
            self.assertTrue(self.lobby._search_phone_brawler("el primo"))

        self.assertEqual(submit.call_args.args[0].lower(), "el primo")
        self.assertIs(read.call_args.args[0], result)
        self.assertEqual(pick.call_args.args[3][0][1], "elprimo")

    def test_phone_search_waits_for_the_card_and_uses_a_localization_safe_query(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        transition = np.zeros((540, 960, 3), dtype=np.uint8)
        filtered = transition.copy()
        filtered[192:219, 184:217] = (226, 155, 26)
        detail = np.full_like(filtered, 100)
        self.mock_window_controller.screenshot.side_effect = (transition, filtered)
        with (patch.object(type(self.mock_window_controller), "submit_lobby_search", create=True,
                           return_value=True) as submit,
              patch.object(self.lobby, "_clear_phone_brawler_search", return_value=True),
              patch.object(self.lobby, "_wait_for_phone_search", return_value=transition),
              patch.object(self.lobby, "_phone_brawler_search_state", return_value=(False, True)),
              patch.object(self.lobby, "_wait_for_phone_detail", return_value=detail) as read_detail,
              patch.object(self.lobby, "_verified_phone_detail", return_value=detail),
              patch.object(self.lobby, "_select_verified_phone_card", return_value=True) as select,
              patch("lobby_automation.time.sleep")):
            self.assertTrue(self.lobby._search_phone_brawler("larrylawrie"))
        submit.assert_called_once_with("Larry")
        self.assertIs(read_detail.call_args.kwargs["previous"], filtered)
        select.assert_called_once_with(detail, "larrylawrie")

    def test_phone_search_retries_surge_with_its_portuguese_name(self):
        with (patch.object(type(self.mock_window_controller), "submit_lobby_search", create=True),
              patch.object(self.lobby, "_search_phone_brawler_query", side_effect=(False, True)) as query):
            self.assertTrue(self.lobby._search_phone_brawler("surge"))
        self.assertEqual([call.args for call in query.call_args_list],
                         [("surge", "surge", "Surge"), ("surge", "surge", "Wattson")])

    def test_phone_clears_a_filter_that_contains_no_matching_card(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        self.mock_window_controller.screenshot.return_value = image
        with (patch.object(type(self.mock_window_controller), "submit_lobby_search", create=True, return_value=True),
              patch.object(self.lobby, "_clear_phone_brawler_search", return_value=True) as clear,
              patch.object(self.lobby, "_wait_for_phone_search", return_value=image),
              patch.object(self.lobby, "_run_easyocr_on_brawler_grid", return_value=[]),
              patch.object(self.lobby, "_attempt_easyocr_pick") as pick):
            self.assertFalse(self.lobby._search_phone_brawler("bull"))

        self.assertEqual(clear.call_count, 2)
        pick.assert_not_called()

    def test_phone_search_checks_the_owned_detail_before_touching_select(self):
        self.lobby.phone_grid_vertical_scale = 16 / 19
        grid = np.zeros((540, 960, 3), dtype=np.uint8)
        grid[192:219, 184:217] = (226, 155, 26)
        detail = np.full_like(grid, 100)
        self.mock_window_controller.screenshot.return_value = grid
        with (patch.object(type(self.mock_window_controller), "submit_lobby_search", create=True, return_value=True),
              patch.object(self.lobby, "_clear_phone_brawler_search", return_value=True),
              patch.object(self.lobby, "_wait_for_phone_search", return_value=grid),
              patch.object(self.lobby, "_wait_for_phone_detail", return_value=detail),
              patch.object(self.lobby, "_verified_phone_detail", side_effect=(None, detail)) as verify,
              patch.object(self.lobby, "_select_verified_phone_card", return_value=True) as select,
              patch.object(self.lobby, "_run_easyocr_on_brawler_grid", return_value=[]) as read,
              patch.object(self.lobby, "press_back") as back):
            self.assertFalse(self.lobby._search_phone_brawler("bull"))
            back.assert_called_once_with()
            read.assert_called_once()
            select.assert_not_called()
            self.assertTrue(self.lobby._search_phone_brawler("bull"))
        self.assertEqual(verify.call_count, 2)
        self.assertIs(select.call_args.args[0], detail)
        self.assertEqual(select.call_args.args[1], "bull")

    def test_retry_never_taps_select_after_ocr_finishes_on_the_lobby(self):
        card = np.zeros((540, 960, 3), dtype=np.uint8)
        lobby = np.full_like(card, 100)
        self.mock_window_controller.get_latest_frame_id.return_value = 1
        self.mock_window_controller.capture_frame.side_effect = (
            SimpleNamespace(number=2, game=card),
            SimpleNamespace(number=3, game=lobby),
            SimpleNamespace(number=4, game=lobby),
            SimpleNamespace(number=5, game=lobby),
        )
        with (patch("lobby_automation.time.monotonic", side_effect=[0, .55, .55, .65, .75]),
              patch("lobby_automation.time.sleep"),
              patch("lobby_automation.is_in_lobby", side_effect=lambda frame: frame[0, 0, 0] == 100),
              patch.object(self.lobby, "_select_button_visible", return_value=True),
              patch.object(self.lobby, "_verify_brawler_detail_card", return_value=True) as read,
              patch.object(self.lobby, "_press_select_button") as tap):
            self.assertTrue(self.lobby._confirm_phone_lobby("bull"))
        read.assert_called_once()
        tap.assert_not_called()

    def assert_click_within_tolerance(self, expected_x, expected_y, tolerance=50):
        """Check if any click was within tolerance of expected coordinates."""
        self.assertTrue(self.mock_window_controller.click.called, "No clicks were made")

        click_calls = self.mock_window_controller.click.call_args_list

        for call in click_calls:
            actual_x, actual_y = call[0][0], call[0][1]
            distance_x = abs(actual_x - expected_x)
            distance_y = abs(actual_y - expected_y)

            if distance_x <= tolerance and distance_y <= tolerance:
                print(f"Click found at ({actual_x}, {actual_y}) within {tolerance}px of ({expected_x}, {expected_y})")
                return True

        click_coords = [(call[0][0], call[0][1]) for call in click_calls]
        self.fail(
            f"No click within {tolerance}px of ({expected_x}, {expected_y}). "
            f"Actual clicks: {click_coords}"
        )


class DummyBrawlerMenuController:
    width_ratio = 1.0
    height_ratio = 1.0

    def __init__(self):
        self.clicks = []
        self.back_presses = 0

    def click(self, x, y):
        self.clicks.append((x, y))

    def android_back(self):
        self.back_presses += 1
        return True

    def screenshot(self):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


class TestOpenBrawlerSelection(unittest.TestCase):
    @patch("lobby_automation.extract_text_and_positions", return_value={})
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", side_effect=["lobby", "shop", "lobby", "brawler_selection"])
    def test_retries_when_brawler_button_opens_lobby_panel(self, *_):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}

        self.assertTrue(automation.open_brawler_selection())

        self.assertEqual(automation.window_controller.back_presses, 1)
        first_click = automation.window_controller.clicks[0]
        self.assertLess(first_click[1], 650)
        self.assertEqual(first_click, (96, 430))

    @patch.object(LobbyAutomation, "_ensure_lobby_before_brawler_click", return_value=True)
    @patch.object(LobbyAutomation, "_confirm_brawler_menu_open")
    @patch("lobby_automation.extract_text_and_positions", return_value={})
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", return_value="shop")
    def test_retries_upper_brawler_button_band_after_lobby_panels(
        self,
        mock_state,
        _sleep,
        _extract,
        mock_confirm,
        _ensure,
    ):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}
        mock_confirm.side_effect = (
            lambda *_args, **_kwargs: len(automation.window_controller.clicks) >= 8
        )

        self.assertTrue(automation.open_brawler_selection(attempts=8))

        self.assertIn((76, 420), automation.window_controller.clicks)
        self.assertGreaterEqual(automation.window_controller.back_presses, 1)
        self.assertGreaterEqual(len(automation.window_controller.clicks), 8)

    @patch("lobby_automation.extract_text_and_positions", return_value={"BRAWLERS": {"center": (96, 430)}})
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", side_effect=["lobby", "brawler_selection"])
    def test_uses_visible_brawlers_label_when_available(self, *_):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}

        self.assertTrue(automation.open_brawler_selection())

        self.assertEqual(automation.window_controller.clicks, [(96, 430)])

    @patch.object(LobbyAutomation, "_try_open_brawler_via_ocr", return_value=False)
    @patch("lobby_automation.extract_text_and_positions", return_value={"brawlers": {"center": (52, 259)}})
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", side_effect=["lobby", "lobby"])
    def test_rejects_ocr_brawlers_label_outside_safe_band(self, *_):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}

        self.assertFalse(automation.open_brawler_selection(attempts=0))

        self.assertEqual(automation.window_controller.clicks, [])

    @patch("lobby_automation.extract_text_and_positions", return_value={
        "gus": {"center": (420, 300)},
        "jessie": {"center": (720, 300)},
    })
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", side_effect=["lobby", "lobby", "shop"])
    def test_accepts_brawler_grid_when_state_looks_like_shop(self, *_):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}
        automation.known_brawler_names = {"gus", "jessie", "shelly"}

        self.assertTrue(automation.open_brawler_selection())
        self.assertEqual(automation.window_controller.back_presses, 0)

    @patch("lobby_automation.extract_text_and_positions", return_value={})
    @patch("lobby_automation.time.sleep", return_value=None)
    @patch("lobby_automation.get_state", return_value="shop")
    def test_selection_failure_does_not_crash_startup(self, *_):
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = DummyBrawlerMenuController()
        automation.coords_cfg = {"lobby": {"brawler_btn": (110, 490), "select_btn": (0, 0)}}

        self.assertFalse(automation.select_brawler("shelly"))
        self.assertGreaterEqual(automation.window_controller.back_presses, 1)


class TestBrawlerDetailVerification(unittest.TestCase):
    def setUp(self):
        automation = object.__new__(LobbyAutomation)
        automation.known_brawler_names = {"jacky", "shelly", "jessie"}
        self.automation = automation

    @patch.object(LobbyAutomation, "_select_button_visible", return_value=True)
    @patch.object(LobbyAutomation, "_detail_card_texts", return_value=["16/30", "wave hopper"])
    def test_accepts_detail_card_with_gadget_text_when_select_visible(self, *_):
        screenshot = np.zeros((540, 960, 3), dtype=np.uint8)
        self.assertTrue(self.automation._verify_brawler_detail_card(screenshot, "jacky"))

    @patch.object(LobbyAutomation, "_select_button_visible", return_value=True)
    @patch.object(LobbyAutomation, "_detail_card_texts", return_value=["jessie"])
    def test_rejects_conflicting_brawler_name_on_detail_card(self, *_):
        screenshot = np.zeros((540, 960, 3), dtype=np.uint8)
        self.assertFalse(self.automation._verify_brawler_detail_card(screenshot, "jacky"))

    def test_r_t_target_key_preserves_hyphen(self):
        self.assertEqual(self.automation._brawler_target_key("rt"), "r-t")
        self.assertEqual(self.automation._brawler_target_key("R-T"), "r-t")
        self.assertTrue(self.automation._is_confident_grid_name_match("r-t", "r-t"))

    def test_short_brawler_names_require_exact_grid_match(self):
        self.automation.known_brawler_names.add("bo")
        self.assertTrue(self.automation._is_confident_grid_name_match("bo", "bo"))
        self.assertFalse(self.automation._is_confident_grid_name_match("box", "bo"))

    def test_short_brawler_names_accept_ocr_digit_confusions(self):
        self.automation.known_brawler_names.update({"bo", "max", "gus"})
        self.assertEqual(self.automation._normalize_grid_label("8o"), "bo")
        self.assertEqual(self.automation._normalize_grid_label("BO"), "bo")
        self.assertTrue(self.automation._is_confident_grid_name_match("jacky", "jacky"))

    def test_text_box_click_uses_label_bbox(self):
        text_box = {
            "center": (500, 400),
            "top_left": (470, 380),
            "top_right": (530, 380),
            "bottom_left": (470, 420),
            "bottom_right": (530, 420),
        }
        click_x, click_y = self.automation._text_box_click_position(
            text_box,
            full_h=540,
            full_w=960,
        )
        self.assertEqual(click_x, 500)
        self.assertLess(click_y, 380)


class TestBrawlerGridScroll(unittest.TestCase):
    @patch.object(LobbyAutomation, "_wait_for_grid_settle", return_value=None)
    def test_scroll_uses_left_gutter_not_brawler_grid(self, _):
        controller = MagicMock()
        automation = object.__new__(LobbyAutomation)
        automation.window_controller = controller

        automation._scroll_brawler_grid(wr=0.5, hr=0.5)

        controller.swipe.assert_called_once()
        start_x, start_y, end_x, end_y = controller.swipe.call_args[0]
        self.assertEqual(start_x, 160)
        self.assertEqual(end_x, 160)
        self.assertEqual(start_y, 395)
        self.assertEqual(end_y, 285)
        self.assertGreater(start_y, end_y)


if __name__ == "__main__":
    unittest.main()
