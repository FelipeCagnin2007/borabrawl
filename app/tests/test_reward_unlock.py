import os
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from stage_manager import StageManager
from state_finder import (
    get_in_game_state,
    get_phone_daily_series_claim_button,
    get_phone_rating_later_button,
    get_phone_team_decline_button,
    get_skin_reward_continue_button_center,
    get_skin_reward_equip_button_center,
    is_in_resource_reward,
    is_in_reward_unlock,
    phone_tap_drop_state,
)


class DummyWindowController:
    def __init__(self, screenshot):
        self._screenshot = screenshot
        self.clicks = []
        self.presses = []
        self.keys_released = []

    def screenshot(self):
        return self._screenshot

    def click(self, x, y, **kwargs):
        self.clicks.append((x, y))

    def press_key(self, key):
        self.presses.append(key)

    def keys_up(self, keys):
        self.keys_released.append(keys)


class PhoneWindowController(DummyWindowController):
    brawl_ball_vision = True

    def release_movement(self):
        self.keys_up(list("wasd"))


class RewardUnlockTests(unittest.TestCase):
    @staticmethod
    def draw_reward_unlock_screen():
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        blue = cv2.cvtColor(
            np.full((1, 1, 3), (104, 210, 215), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        light_blue = cv2.cvtColor(
            np.full((1, 1, 3), (98, 70, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        yellow = cv2.cvtColor(
            np.full((1, 1, 3), (28, 220, 245), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[:, :] = blue
        image[160:230, 760:1180] = (245, 245, 245)
        image[175:245, 750:1190] = (10, 10, 10)
        image[160:230, 760:1180] = (245, 245, 245)
        image[300:520, 780:1140] = light_blue
        image[520:620, 820:1100] = (0, 0, 0)
        image[650:730, 770:1160] = (0, 0, 0)
        image[630:710, 790:1140] = yellow
        return image

    @staticmethod
    def draw_skin_reward_screen():
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pink = cv2.cvtColor(
            np.full((1, 1, 3), (160, 190, 210), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        green = cv2.cvtColor(
            np.full((1, 1, 3), (58, 230, 210), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        blue = cv2.cvtColor(
            np.full((1, 1, 3), (110, 220, 230), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[:, :] = pink
        image[20:85, 1020:1680] = (245, 245, 245)
        image[42:100, 1010:1700] = (5, 5, 5)
        image[20:85, 1020:1680] = (245, 245, 245)
        image[210:520, 900:1720] = green
        image[280:470, 900:1420] = (245, 245, 245)
        image[850:1000, 885:1305] = (5, 5, 5)
        image[850:975, 885:1305] = blue
        image[890:950, 975:1215] = (245, 245, 245)
        return image

    @staticmethod
    def draw_skin_reward_equip_screen():
        image = RewardUnlockTests.draw_skin_reward_screen()
        green = cv2.cvtColor(
            np.full((1, 1, 3), (58, 230, 210), dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        image[850:1000, 1330:1850] = (5, 5, 5)
        image[850:975, 1330:1850] = green
        image[890:950, 1420:1765] = (245, 245, 245)
        return image

    def test_reward_unlock_detector_accepts_blue_unlocked_screen(self):
        image = self.draw_reward_unlock_screen()

        self.assertTrue(is_in_reward_unlock(image))
        self.assertEqual(get_in_game_state(image), "reward_unlock")

    def test_reward_unlock_detector_rejects_match_like_screen(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:, :] = (70, 60, 80)
        image[160:230, 760:1180] = (245, 245, 245)
        image[630:710, 790:1140] = (0, 220, 255)

        self.assertFalse(is_in_reward_unlock(image))
        self.assertNotEqual(get_in_game_state(image), "reward_unlock")

    def test_trio_spectator_banner_overrides_false_unlock_detection(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[16:35, 92:258] = 245
        with patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"), patch(
            "state_finder.is_in_reward_unlock", return_value=True
        ), patch("state_finder._phone_text_cache", {}), patch(
            "state_finder.extract_text_strings", return_value=["Equipes restantes: Z"]
        ):
            self.assertEqual(get_in_game_state(image), "match")

    def test_trio_countdown_waits_for_the_match_to_begin(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[444:497, 918:937] = 245
        image[478:500, 803:886] = 245
        with patch.dict(os.environ, BORABRAWL_STATE_DIR="/tmp/validation"), patch(
            "state_finder._phone_text_cache", {}
        ), patch("state_finder.extract_text_strings", return_value=["A disputa", "comega em"]):
            self.assertEqual(get_in_game_state(image), "match_intro")

    def test_daily_reward_checks_the_heading_for_different_rarities(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[9:42, 75:332] = (245, 245, 245)
        for color in ((0, 200, 15), (34, 171, 240)):
            image[94:400, 212:686] = color
            image[170:370, 408:570] = (12, 33, 18)
            for words, expected in ((["Vitórias diárias"], "daily_star_drop"),
                                    (["Megamissões"], "daily_star_drop"), (["Recompensas"], None)):
                with patch("state_finder.extract_text_strings", return_value=words), patch(
                    "state_finder._phone_text_cache", {}
                ):
                    self.assertEqual(phone_tap_drop_state(image), expected)

    def test_starr_drop_opening_prompt_works_without_daily_title(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[94:400, 212:686] = (34, 171, 240)
        image[170:370, 408:570] = (12, 33, 18)
        image[448:468, 410:577] = (245, 245, 245)
        for words in (["melhorarchances"], ["Toque, toque, toque"], ["toque,toque,foque"]):
            with patch("state_finder.extract_text_strings", return_value=words), patch(
                "state_finder._phone_text_cache", {}
            ):
                self.assertEqual(phone_tap_drop_state(image), "star_drop")

        image[448:468, 410:577] = 0
        image[481:501, 410:577] = (245, 245, 245)
        with patch("state_finder.extract_text_strings", return_value=["Toque para abrir!"]), patch(
            "state_finder._phone_text_cache", {}
        ):
            self.assertEqual(phone_tap_drop_state(image), "star_drop")

    def test_android_review_dialog_only_exposes_the_later_button(self):
        image = np.full((540, 960, 3), (37, 37, 37), dtype=np.uint8)
        for button, expected in ((["Mais tarde"], (365, 484)), (["Nunca"], None)):
            with patch("state_finder.extract_text_strings", side_effect=(["Avalie Brawl Stars"], button)), patch(
                "state_finder._phone_text_cache", {}
            ):
                self.assertEqual(get_phone_rating_later_button(image), expected)

    def test_team_invitation_only_exposes_the_decline_button(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[317:360, 519:632] = (0, 200, 15)
        for color in ((0, 15, 220), (34, 8, 220)):
            image[317:360, 372:485] = color
            for button, expected in ((["Recusar"], (429, 339)), (["Aceitar"], None)):
                with patch("state_finder.extract_text_strings", side_effect=(["Convite para equipe"], button)), patch(
                    "state_finder._phone_text_cache", {}
                ):
                    self.assertEqual(get_phone_team_decline_button(image), expected)

    def test_xp_doubler_receipt_is_a_resource_reward(self):
        image = np.empty((540, 960, 3), dtype=np.uint8)
        image[:] = (170, 91, 20)
        image[96:130, 300:684] = (245, 245, 245)
        image[388:410, 451:520] = (245, 245, 245)
        with patch("state_finder.extract_text_strings", return_value=["Duplicadores de XP"]), patch(
            "state_finder._resource_reward_cache", (None, 0.0, False)
        ):
            self.assertTrue(is_in_resource_reward(image))

    def test_coin_receipt_has_a_higher_title_than_the_xp_receipt(self):
        image = np.full((540, 960, 3), (170, 91, 20), dtype=np.uint8)
        image[69:110, 420:598] = (245, 245, 245)
        image[416:454, 430:583] = (245, 245, 245)
        with patch("state_finder.extract_text_strings", return_value=["Moedas"]), patch(
            "state_finder._resource_reward_cache", (None, 0.0, False)
        ):
            self.assertTrue(is_in_resource_reward(image))

    def test_reward_summary_requires_the_heading_and_item_cards(self):
        image = np.full((540, 960, 3), (170, 91, 20), dtype=np.uint8)
        image[110:125, 440:570] = (8, 10, 13)
        image[145:151, 334:660] = (245, 245, 245)
        image[222:228, 334:660] = (245, 245, 245)
        for heading, expected in ((["Você ganhou:"], True), (["Vitória!"], False)):
            with patch("state_finder.extract_text_strings", return_value=heading), patch(
                "state_finder._phone_text_cache", {}
            ):
                self.assertIs(is_in_resource_reward(image), expected)

        image[140:260, 325:678] = (170, 91, 20)
        with patch("state_finder.extract_text_strings") as extract_text:
            self.assertFalse(is_in_resource_reward(image))
            extract_text.assert_not_called()

    def test_icon_receipt_requires_the_item_title_and_source(self):
        image = np.full((540, 960, 3), (170, 91, 20), dtype=np.uint8)
        image[220:270, 580:715] = (25, 245, 210)
        image[292:316, 548:632] = (245, 245, 245)
        for source, expected in ((["Parte de"], True), (["Equipar agora"], False)):
            with patch("state_finder.extract_text_strings", side_effect=(["Ícone"], source, source)), patch(
                "state_finder._phone_text_cache", {}
            ):
                self.assertIs(is_in_resource_reward(image), expected)

    def test_collection_spray_receipt_uses_its_own_heading_and_layout(self):
        image = np.full((540, 960, 3), (170, 91, 20), dtype=np.uint8)
        image[214:238, 575:714] = (250, 220, 5)
        image[292:317, 535:605] = (245, 245, 245)
        for heading, origin, expected in (("Spray", "Parte de:", True), ("Spray", "Comprar", False),
                                           ("Equipar spray", "Parte de:", False)):
            with patch("state_finder.extract_text_strings", side_effect=([heading], [origin])), patch(
                "state_finder._phone_text_cache", {}
            ):
                self.assertIs(is_in_resource_reward(image), expected)

    def test_skin_reward_detector_accepts_continue_screen(self):
        image = self.draw_skin_reward_screen()

        self.assertTrue(is_in_reward_unlock(image))
        self.assertEqual(get_in_game_state(image), "reward_unlock")
        self.assertEqual(get_skin_reward_continue_button_center(image), (1095, 925))

    def test_skin_reward_handler_clicks_continue_button(self):
        image_bgr = self.draw_skin_reward_screen()
        screenshot_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        manager = object.__new__(StageManager)
        manager.window_controller = DummyWindowController(screenshot_rgb)

        manager.handle_reward_unlock()

        self.assertIn(list("wasd"), manager.window_controller.keys_released)
        self.assertEqual(manager.window_controller.clicks, [(1095, 925)])
        self.assertEqual(manager.window_controller.presses, [])

    def test_skin_reward_handler_clicks_equip_now_before_continue(self):
        image_bgr = self.draw_skin_reward_equip_screen()
        screenshot_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        manager = object.__new__(StageManager)
        manager.window_controller = DummyWindowController(screenshot_rgb)

        manager.handle_trophy_reward()

        self.assertTrue(is_in_reward_unlock(image_bgr))
        self.assertEqual(get_skin_reward_equip_button_center(image_bgr), (1590, 920))
        self.assertIn(list("wasd"), manager.window_controller.keys_released)
        self.assertEqual(manager.window_controller.clicks, [(1590, 920)])
        self.assertEqual(manager.window_controller.presses, [])

    def test_phone_continues_without_equipping_and_marks_queue_for_verification(self):
        manager = object.__new__(StageManager)
        manager.window_controller = PhoneWindowController(cv2.cvtColor(self.draw_skin_reward_equip_screen(), cv2.COLOR_BGR2RGB))

        manager.handle_trophy_reward()

        self.assertEqual(manager.window_controller.clicks, [(1095, 925)])
        self.assertTrue(manager.requires_brawler_reselection())

    @patch("state_finder.is_in_resource_reward")
    def test_phone_acknowledges_only_a_confirmed_resource_receipt(self, receipt):
        manager = object.__new__(StageManager)
        manager.runtime_control = None
        manager.window_controller = PhoneWindowController(np.zeros((456, 960, 3), dtype=np.uint8))
        receipt.side_effect = (False, True)

        manager.handle_resource_reward()
        manager.handle_resource_reward()

        self.assertEqual(manager.window_controller.clicks, [(480, 287)])
        self.assertTrue(manager.reward_brawler_check)

    def test_phone_claims_daily_login_reward_at_its_confirmed_button(self):
        frame = np.zeros((456, 960, 3), dtype=np.uint8)
        frame[326:385, 683:863] = (15, 228, 25)
        frame[62:142, 639:813] = (192, 12, 178)
        manager = object.__new__(StageManager)
        manager.runtime_control = None
        manager.window_controller = PhoneWindowController(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        with patch("state_finder._phone_text_cache", {}), patch(
            "state_finder.extract_text_strings", side_effect=[["Série Diária"], ["Resgat"]]
        ):
            manager.handle_resource_reward()
        self.assertEqual(manager.window_controller.clicks, [(772, 357)])

        with patch("state_finder._phone_text_cache", {}), patch(
            "state_finder.extract_text_strings", return_value=["Oferta especial"]
        ):
            self.assertIsNone(get_phone_daily_series_claim_button(frame))

    @patch("stage_manager.get_state", return_value="lobby")
    def test_phone_preserves_queue_order_when_reselecting_after_rewards(self, _):
        manager = object.__new__(StageManager)
        manager.window_controller = PhoneWindowController(np.zeros((456, 960, 3), dtype=np.uint8))
        manager.Lobby_automation = Mock()
        manager.Lobby_automation.select_brawler.side_effect = (False, True)
        manager.brawlers_pick_data = [{"brawler": "elprimo"}, {"brawler": "edgar"}]
        manager.reward_brawler_check = True

        self.assertFalse(manager.reselect_after_reward())
        self.assertTrue(manager.reward_brawler_check)
        self.assertTrue(manager.reselect_after_reward())
        self.assertFalse(manager.reward_brawler_check)
        self.assertEqual([row["brawler"] for row in manager.brawlers_pick_data], ["elprimo", "edgar"])
        self.assertEqual([call.args for call in manager.Lobby_automation.select_brawler.call_args_list],
                         [("elprimo",), ("elprimo",)])


if __name__ == "__main__":
    unittest.main()
