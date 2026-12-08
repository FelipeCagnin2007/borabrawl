import os
import re
import threading
import time
import unicodedata

import cv2
import numpy as np

from brawl_ball import HEIGHT as BALL_HEIGHT, WIDTH as BALL_WIDTH, has_brawl_ball_scoreboard, locate_ball
from utils import extract_text_strings, imread_unicode, imwrite_unicode, load_toml_as_dict, config_bool, resolve_project_path

orig_screen_width, orig_screen_height = 1920, 1080

states_path = resolve_project_path("images/states/")

star_drops_path = resolve_project_path("images/star_drop_types/")
images_with_star_drop = []
for file in os.listdir(star_drops_path):
    if "star_drop" in file:
        images_with_star_drop.append(file)
images_with_star_drop.sort(key=lambda name: 0 if name in ("angelic_star_drop.png", "demonic_star_drop.png") else 1)
STAR_DROP_TEMPLATE_THRESHOLD = 0.99
PHONE_CONNECTION_STATES = {"phone_connecting", "phone_login_error", "phone_inactive", "phone_session_conflict"}
PHONE_REWARD_CONFIRMATIONS = {"phone_skin_reward", "phone_reward_confirm"}
POST_DISCONNECT_REWARDS = {"daily_star_drop", "resource_reward"}
PRESTIGE_REWARD_STATES = {"prestige_reward", "phone_prestige_brawler_reward"}

end_results_path = resolve_project_path("images/end_results/")

match_result_crop_region = load_toml_as_dict("./cfg/lobby_config.toml")['lobby']['match_result']
region_data = load_toml_as_dict("./cfg/lobby_config.toml")['template_matching']


def template_match_score_in_region(image, template_path, region):
    if not os.path.exists(template_path):
        return 0.0
    current_height, current_width = image.shape[:2]
    orig_x, orig_y, orig_width, orig_height = region
    width_ratio, height_ratio = current_width / orig_screen_width, current_height / orig_screen_height

    new_x, new_y = int(orig_x * width_ratio), int(orig_y * height_ratio)
    new_width, new_height = int(orig_width * width_ratio), int(orig_height * height_ratio)
    cropped_image = image[new_y:new_y + new_height, new_x:new_x + new_width]
    if cropped_image.size == 0:
        return 0.0
    loaded_template = load_match_template(template_path, current_width, current_height)
    if (
        loaded_template is None
        or loaded_template.size == 0
        or cropped_image.shape[0] < loaded_template.shape[0]
        or cropped_image.shape[1] < loaded_template.shape[1]
    ):
        return 0.0
    result = cv2.matchTemplate(cropped_image, loaded_template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    return float(max_val)


def is_template_in_region(image, template_path, region, threshold=0.7):
    return template_match_score_in_region(image, template_path, region) > threshold


cached_templates = {}
match_templates = {}


def load_template(image_path, width, height):
    resolved_image_path = resolve_project_path(image_path)
    cache_key = (resolved_image_path, width, height)
    if cache_key in cached_templates:
        return cached_templates[cache_key]
    current_width_ratio, current_height_ratio = width / orig_screen_width, height / orig_screen_height
    image = imread_unicode(resolved_image_path)
    if image is None:
        return None
    orig_height, orig_width = image.shape[:2]
    resized_image = cv2.resize(image, (int(orig_width * current_width_ratio), int(orig_height * current_height_ratio)))
    resized_colored_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    cached_templates[cache_key] = resized_colored_image
    return resized_colored_image


def load_match_template(image_path, width, height):
    resolved_image_path = resolve_project_path(image_path)
    cache_key = (resolved_image_path, width, height)
    if cache_key in match_templates:
        return match_templates[cache_key]
    image = imread_unicode(resolved_image_path)
    if image is None:
        return None
    current_width_ratio, current_height_ratio = width / orig_screen_width, height / orig_screen_height
    orig_height, orig_width = image.shape[:2]
    resized_image = cv2.resize(
        image,
        (int(orig_width * current_width_ratio), int(orig_height * current_height_ratio)),
    )
    match_templates[cache_key] = resized_image
    return resized_image

SHOWDOWN_PLACE_THRESHOLD = 0.9


def showdown_place_threshold(place):
    return 0.85 if place in ("1st", 0) else SHOWDOWN_PLACE_THRESHOLD
showdown_place_templates = {
    0: ["sd1st.png", "1st.png"],
    1: ["sd2nd.png", "2nd.png"],
    2: ["sd3rd.png", "sd3rd_alt.png", "3rd.png"],
    3: ["sd4th.png", "4th.png"],
}

_result_ocr_lock = threading.Lock()
_result_ocr_cache = None


def parse_portuguese_result(texts):
    text = " ".join(str(item) for item in texts).casefold()
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    if re.search(r"\bsua\s+equipe\s*e\s*a\s+numero\s+(?:1|um)[li]?\b", text):
        return "trio_showdown_0"
    place = re.search(r"\bclassific[a-z]*[\s:.-]*([2-4])(?:\1|[1il]){0,2}\b", text)
    if place:
        return f"trio_showdown_{int(place.group(1)) - 1}"
    for label, result in (("vitoria", "victory"), ("derrota", "defeat"), ("empate", "draw")):
        # OCR sometimes reads the last exclamation point as a letter or digit.
        if re.search(rf"\b{label}[il1]?\b", text):
            return result
    return False


def _phone_result_from_title(screenshot):
    global _result_ocr_cache

    height, width = screenshot.shape[:2]
    title = screenshot[:int(height * 0.15), :int(width * 0.46)]
    corner = screenshot[int(height * 0.907):int(height * 0.960), int(width * 0.838):int(width * 0.974)]
    if not title.size or not corner.size:
        return False
    white = cv2.inRange(title, (140, 145, 160), (255, 255, 255))
    title_hsv = cv2.cvtColor(title, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(title_hsv, (0, 128, 175), (34, 255, 255))
    bright = cv2.bitwise_or(white, orange)
    if cv2.countNonZero(bright) < bright.size * 0.04:
        return False
    hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
    button = cv2.inRange(hsv, (94, 110, 150), (125, 255, 255))
    if cv2.countNonZero(button) < button.size * 0.55:
        return False

    signature = cv2.resize(bright, (80, 16), interpolation=cv2.INTER_AREA)
    rank_signature = cv2.resize(bright[:, round(width * 0.337):], (50, 24), interpolation=cv2.INTER_AREA)
    # The separate state checker and the engine can see the same end screen.
    with _result_ocr_lock:
        if _result_ocr_cache is not None:
            previous, previous_rank, checked, result = _result_ocr_cache
            if (time.monotonic() - checked < 3 and cv2.absdiff(previous, signature).mean() < 3
                    and cv2.absdiff(previous_rank, rank_signature).mean() < 5):
                return result
        try:
            # Recover the physical 19:9 glyph proportions from the bot's 16:9 frame.
            restored = cv2.resize(title, (title.shape[1], max(1, round(title.shape[0] * 16 / 19))))
            words = extract_text_strings(restored)
            result = parse_portuguese_result(words)
            if not result:
                fallback = extract_text_strings(title)
                result = parse_portuguese_result(fallback)
                words = [*words, *fallback]
            if not result and any("equipe" in word.casefold() or "classific" in word.casefold() for word in words):
                # The pale headline can overlap a colorful brawler portrait.
                letters = cv2.inRange(title_hsv, (0, 0, 165), (179, 105, 255))
                fitted = cv2.resize(letters, None, fx=1.4, fy=1.5, interpolation=cv2.INTER_CUBIC)
                result = parse_portuguese_result(extract_text_strings(fitted))
            if not result and any("classific" in word.casefold() for word in words):
                from phone_trophies import _recognize_mask

                digit = orange[round(height * 0.020):round(height * 0.146), round(width * 0.344):round(width * 0.378)]
                place = _recognize_mask(digit, "1234", dark_text=True, horizontal_scale=4)
                if place in {"2", "3", "4"}:
                    result = f"trio_showdown_{int(place) - 1}"
        except (OSError, RuntimeError):
            result = False
        _result_ocr_cache = signature, rank_signature, time.monotonic(), result
        return result


def find_game_result(screenshot):
    phone = bool(os.environ.get("BORABRAWL_STATE_DIR"))
    if phone and (result := _phone_result_from_title(screenshot)):
        return result
    for place, template_files in showdown_place_templates.items():
        if phone and place == 0:
            continue
        for template_file in template_files:
            if is_template_in_region(
                    screenshot,
                    end_results_path + template_file,
                    match_result_crop_region,
                    threshold=showdown_place_threshold(place)
            ):
                return f"trio_showdown_{place}"
    is_victory = is_template_in_region(screenshot, end_results_path + 'victory.png', match_result_crop_region)
    if is_victory:
        return "victory"

    is_defeat = is_template_in_region(screenshot, end_results_path + 'defeat.png', match_result_crop_region)
    if is_defeat:
        return "defeat"

    is_draw = is_template_in_region(screenshot, end_results_path + 'draw.png', match_result_crop_region)
    if is_draw:
        return "draw"
    return False


def get_in_game_state(image, *, distinguish_daily_series=False):
    phone = bool(os.environ.get("BORABRAWL_STATE_DIR"))
    if phone and is_in_phone_event_gift(image):
        return "phone_event_gift" if distinguish_daily_series else "daily_star_drop"
    if phone and (connection := phone_connection_state(image)):
        return connection
    if phone and is_in_phone_battle_highlight(image):
        return "phone_battle_highlight"
    if phone and has_brawl_ball_scoreboard(image, bgr=True):
        return "match"
    if phone and get_phone_prestige_brawler_button(image) is not None:
        return "phone_prestige_brawler_reward"
    if phone and has_phone_prestige_emblem(image):
        return "resource_reward"
    if phone and (reward := phone_reward_confirmation_state(image)):
        return reward
    if phone and is_in_phone_claw_reward(image):
        return "claw_reward"
    if phone and has_phone_fight_countdown(image):
        return "match_intro"
    game_result = is_in_end_of_a_match(image)
    if game_result: return f"end_{game_result}"
    if phone and get_phone_dialog_dismiss_button(image) is not None:
        return "phone_dialog"
    if phone:
        if get_phone_daily_series_claim_button(image):
            return "phone_daily_series" if distinguish_daily_series else "resource_reward"
        if get_phone_hyperbuffie_reward_button(image) or get_phone_power_bonus_button(image):
            return "resource_reward"
    if is_in_lobby(image): return "lobby"
    if is_in_match_making(image): return "match_making"
    if phone and get_trophy_milestone_button(image) is not None:
        return "trophy_milestone"
    if is_in_brawler_selection(image): return "brawler_selection"
    if is_in_shop(image): return "shop"
    if is_in_offer_popup(image): return "popup"
    if is_in_brawl_pass(image) or is_in_star_road(image): return "shop"

    mobile_drop = phone_tap_drop_state(image) if phone else None
    if mobile_drop is not None:
        return mobile_drop
    if is_in_daily_wins_hold_drop(image) or is_in_daily_wins_drop(image):
        if phone:
            pitch = cv2.cvtColor(cv2.resize(image, (BALL_WIDTH, BALL_HEIGHT)), cv2.COLOR_BGR2RGB)
            ball = locate_ball(pitch)
            if ball and abs(ball[0] - BALL_WIDTH / 2) <= 32:
                return "match"
        return "daily_star_drop"

    star_drop_type = get_star_drop_type(image)
    if star_drop_type == "starr_nova_hold":
        return "nova_star_drop"
    if star_drop_type is not None:
        return "star_drop"

    if is_in_reward_unlock(image):
        if phone and has_phone_showdown_teams_banner(image):
            return "match"
        return "reward_unlock"

    if phone and is_in_resource_reward(image):
        return "resource_reward"

    if is_in_prestige_reward(image):
        return "prestige_reward"

    if is_in_trophy_reward(image):
        return "trophy_reward"

    return "match"


def is_in_shop(image) -> bool:
    return is_template_in_region(image, states_path + 'powerpoint.png', region_data["powerpoint"])


def is_in_brawler_selection(image) -> bool:
    return is_template_in_region(image, states_path + 'brawler_menu_task.png', region_data["brawler_menu_task"])


def is_in_offer_popup(image) -> bool:
    return is_template_in_region(image, states_path + 'close_popup.png', region_data["close_popup"])


def is_in_lobby(image) -> bool:
    return is_lobby_hud_visible(image)


def is_lobby_hud_visible(image, required_anchors=3) -> bool:
    anchors = [
        is_lobby_play_button_visible(image),
        is_lobby_currency_bar_visible(image),
        is_lobby_quests_button_visible(image),
        is_lobby_menu_button_visible(image),
    ]
    return sum(1 for value in anchors if value) >= required_anchors


def is_lobby_play_button_visible(image) -> bool:
    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height

    region = [1260, 820, 610, 225]
    x = int(region[0] * width_ratio)
    y = int(region[1] * height_ratio)
    w = int(region[2] * width_ratio)
    h = int(region[3] * height_ratio)
    crop = image[y:y + h, x:x + w]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(
        hsv,
        np.array((15, 90, 120), dtype=np.uint8),
        np.array((42, 255, 255), dtype=np.uint8),
    )
    yellow_pixels = cv2.countNonZero(yellow_mask)
    yellow_ratio = yellow_pixels / max(1, crop.shape[0] * crop.shape[1])
    if yellow_ratio < 0.28:
        return False

    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    largest = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(largest)
    return bw > w * 0.45 and bh > h * 0.35


def is_lobby_currency_bar_visible(image) -> bool:
    crop = crop_scaled_region(image, [1120, 0, 620, 95])
    if crop.size == 0:
        return False
    yellow_ratio = mask_ratio(crop, (16, 80, 120), (42, 255, 255))
    green_ratio = mask_ratio(crop, (45, 80, 110), (88, 255, 255))
    white_ratio = mask_ratio(crop, (0, 0, 170), (179, 95, 255))
    dark_ratio = mask_ratio(crop, (0, 0, 0), (179, 255, 80))
    return yellow_ratio > 0.018 and green_ratio > 0.010 and white_ratio > 0.035 and dark_ratio > 0.15


def is_lobby_quests_button_visible(image) -> bool:
    crop = crop_scaled_region(image, [240, 850, 340, 220])
    if crop.size == 0:
        return False
    cyan_ratio = mask_ratio(crop, (82, 50, 110), (112, 255, 255))
    white_ratio = mask_ratio(crop, (0, 0, 160), (179, 90, 255))
    orange_ratio = mask_ratio(crop, (8, 80, 100), (32, 255, 255))
    dark_ratio = mask_ratio(crop, (0, 0, 0), (179, 255, 90))
    return cyan_ratio > 0.025 and white_ratio > 0.055 and orange_ratio > 0.015 and dark_ratio > 0.20


def is_lobby_menu_button_visible(image) -> bool:
    if is_template_in_region(image, states_path + 'lobby_menu.png', region_data["lobby_menu"], threshold=0.65):
        return True
    crop = crop_scaled_region(image, [1760, 0, 160, 100])
    if crop.size == 0:
        return False
    white_ratio = mask_ratio(crop, (0, 0, 175), (179, 80, 255))
    dark_ratio = mask_ratio(crop, (0, 0, 0), (179, 255, 90))
    return white_ratio > 0.05 and dark_ratio > 0.18


def is_in_end_of_a_match(image):
    return find_game_result(image)


def count_hsv_in_region(image, region, lower, upper):
    current_height, current_width = image.shape[:2]
    orig_x, orig_y, orig_width, orig_height = region
    width_ratio, height_ratio = current_width / orig_screen_width, current_height / orig_screen_height
    x = int(orig_x * width_ratio)
    y = int(orig_y * height_ratio)
    width = int(orig_width * width_ratio)
    height = int(orig_height * height_ratio)
    crop = image[y:y + height, x:x + width]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    return int(cv2.countNonZero(mask))


def get_prestige_next_button_center(image, button_region=(1040, 760, 620, 250)):
    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height

    x = int(button_region[0] * width_ratio)
    y = int(button_region[1] * height_ratio)
    w = int(button_region[2] * width_ratio)
    h = int(button_region[3] * height_ratio)
    button_crop = image[y:y + h, x:x + w]
    if button_crop.size == 0:
        return None

    hsv = cv2.cvtColor(button_crop, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(
        hsv,
        np.array((45, 120, 110), dtype=np.uint8),
        np.array((72, 255, 255), dtype=np.uint8),
    )
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = max(400, button_crop.shape[0] * button_crop.shape[1] * 0.04)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        bx, by, bw, bh = cv2.boundingRect(contour)
        if area < min_area or bw < w * 0.20 or bh < h * 0.15:
            continue
        button_part = button_crop[by:by + bh, bx:bx + bw]
        if button_part.size == 0:
            continue
        text_hsv = cv2.cvtColor(button_part, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(
            text_hsv,
            np.array((0, 0, 160), dtype=np.uint8),
            np.array((179, 100, 255), dtype=np.uint8),
        )
        white_pixels = cv2.countNonZero(white_mask)
        if white_pixels < max(80, int(button_part.shape[0] * button_part.shape[1] * 0.02)):
            continue
        candidates.append((area, bx, by, bw, bh))

    if not candidates:
        return None

    _, bx, by, bw, bh = max(candidates, key=lambda item: item[0])
    return int(x + bx + bw / 2), int(y + by + bh / 2)


def has_prestige_badge_shape(image):
    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height
    badge_region = [1060, 120, 680, 560]
    x = int(badge_region[0] * width_ratio)
    y = int(badge_region[1] * height_ratio)
    w = int(badge_region[2] * width_ratio)
    h = int(badge_region[3] * height_ratio)
    crop = image[y:y + h, x:x + w]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(
        hsv,
        np.array((96, 90, 90), dtype=np.uint8),
        np.array((126, 255, 255), dtype=np.uint8),
    )
    blue_mask = cv2.morphologyEx(
        blue_mask,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), dtype=np.uint8),
    )
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False

    scale = max(0.05, width_ratio * height_ratio)
    min_area = int(22000 * scale)
    min_width = int(180 * width_ratio)
    min_height = int(160 * height_ratio)
    for contour in contours:
        area = cv2.contourArea(contour)
        bx, by, bw, bh = cv2.boundingRect(contour)
        if area >= min_area and bw >= min_width and bh >= min_height:
            return True
    return False


def is_in_prestige_reward(image):
    button_center = get_prestige_next_button_center(image)
    if button_center is None:
        return False
    if not has_prestige_badge_shape(image):
        return False

    prestige_purple = count_hsv_in_region(
        image,
        [980, 80, 760, 660],
        (124, 80, 90),
        (162, 255, 255),
    )
    prestige_blue = count_hsv_in_region(
        image,
        [1060, 120, 650, 540],
        (95, 80, 80),
        (125, 255, 255),
    )
    scale = max(0.05, (image.shape[1] / orig_screen_width) * (image.shape[0] / orig_screen_height))
    return prestige_purple > int(18000 * scale) and prestige_blue > int(12000 * scale)


def get_phone_prestige_brawler_button(image):
    """Find the lower-right confirmation on the individual prestige receipt."""
    button = get_prestige_next_button_center(image, (1590, 892, 330, 167))
    if button is None:
        return None
    heading = crop_scaled_region(image, (1020, 82, 465, 125))
    trophies = crop_scaled_region(image, (15, 35, 620, 160))
    badge = crop_scaled_region(image, (1020, 260, 447, 480))
    icon = crop_scaled_region(image, (1080, 365, 300, 290))
    if (mask_ratio(heading, (0, 0, 160), (179, 125, 255)) >= .12
            and mask_ratio(trophies, (0, 0, 160), (179, 100, 255)) >= .10
            and mask_ratio(badge, (116, 85, 45), (169, 255, 255)) >= .70
            and mask_ratio(icon, (0, 0, 170), (179, 100, 255)) >= .08):
        return button
    return None


def is_in_reward_unlock(image):
    if is_in_skin_reward_unlock(image):
        return True

    full = crop_scaled_region(image, [0, 0, 1920, 1080])
    if full.size == 0:
        return False

    blue_ratio = mask_ratio(full, (92, 80, 85), (118, 255, 255))
    if blue_ratio < 0.45:
        return False

    top = crop_scaled_region(image, [720, 120, 520, 150])
    bottom = crop_scaled_region(image, [700, 610, 560, 150])
    card = crop_scaled_region(image, [720, 260, 520, 330])
    if top.size == 0 or bottom.size == 0 or card.size == 0:
        return False

    top_white = mask_ratio(top, (0, 0, 170), (179, 80, 255))
    top_black = mask_ratio(top, (0, 0, 0), (179, 255, 65))
    bottom_yellow = mask_ratio(bottom, (18, 85, 110), (42, 255, 255))
    bottom_black = mask_ratio(bottom, (0, 0, 0), (179, 255, 70))
    card_dark = mask_ratio(card, (0, 0, 0), (179, 255, 80))
    card_light = mask_ratio(card, (85, 25, 115), (110, 150, 255))
    return (
        top_white > 0.08
        and top_black > 0.04
        and bottom_yellow > 0.04
        and bottom_black > 0.03
        and card_dark > 0.10
        and card_light > 0.08
    )


_resource_reward_cache = (None, 0.0, False)


def is_in_resource_reward(image):
    """Identify the full-screen receipt that follows an opened reward."""
    global _resource_reward_cache
    if (is_in_phone_accessory_reward(image) or is_in_phone_cosmetic_reward(image)
            or is_in_phone_prestige_receipt(image)):
        return True
    title = crop_scaled_region(image, [470, 105, 980, 218])
    balance = crop_scaled_region(image, [815, 770, 350, 155])
    if title.size == 0 or balance.size == 0:
        return False
    white = (0, 0, 178), (179, 72, 255)
    if mask_ratio(balance, *white) < 0.012:
        return is_in_phone_reward_summary(image)
    centered = crop_scaled_region(image, [655, 105, 690, 180])
    if mask_ratio(title, *white) < 0.06:
        short_title = crop_scaled_region(image, [760, 195, 430, 152])
        if mask_ratio(short_title, *white) < 0.10:
            return is_in_phone_reward_summary(image)
        title = short_title
        centered = None

    for x in (24, 1746):
        edge = crop_scaled_region(image, [x, 200, 150, 650])
        if edge.size == 0 or mask_ratio(edge, (85, 78, 75), (173, 255, 255)) < 0.70:
            return False

    signature = cv2.resize(title, (64, 12), interpolation=cv2.INTER_AREA).tobytes()
    previous, read_at, result = _resource_reward_cache
    if signature != previous or time.monotonic() - read_at > 2:
        titles = {
            "pontos de poder", "power points", "moedas", "coins", "creditos", "credits", "vales", "vouchers",
            "bling", "gemas", "gems",
            "duplicadores de xp", "duplicador de xp", "xp doublers", "xp doubler",
            "novo titulo de jogador", "new player title",
        }
        result = False
        # The account panel can overlap the edge of the receipt without covering its title.
        views = (centered, title) if centered is not None and mask_ratio(centered, *white) >= .06 else (title,)
        for view in views:
            try:
                words = extract_text_strings(cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
                phrase = unicodedata.normalize("NFKD", " ".join(words)).encode("ascii", "ignore").decode("ascii")
            except (RuntimeError, OSError, cv2.error):
                continue
            if " ".join(phrase.casefold().split()) in titles:
                result = True
                break
        _resource_reward_cache = signature, time.monotonic(), result
    return result


def get_resource_reward_button(image, *, phone=False):
    if phone:
        button = (get_phone_daily_series_claim_button(image) or get_phone_hyperbuffie_reward_button(image)
                  or get_phone_power_bonus_button(image))
        if button is not None:
            return button
        if is_in_phone_accessory_reward(image):
            height, width = image.shape[:2]
            return round(width * .48), round(height * .71)
        if has_phone_prestige_emblem(image):
            height, width = image.shape[:2]
            return round(width * .51), round(height * .88)
    if is_in_resource_reward(image):
        height, width = image.shape[:2]
        return width // 2, round(height * 0.63)
    return None


def is_in_phone_reward_summary(image):
    title = crop_scaled_region(image, [790, 177, 410, 94])
    blue = (90, 90, 80), (133, 255, 255)
    if mask_ratio(title, *blue) < 0.55 or mask_ratio(title, (0, 0, 0), (179, 255, 70)) < 0.06:
        return False
    cards = crop_scaled_region(image, [650, 281, 705, 240])
    if mask_ratio(cards, (0, 0, 178), (179, 72, 255)) < 0.045:
        return False
    for x in (35, 1735):
        edge = crop_scaled_region(image, [x, 228, 150, 595])
        if mask_ratio(edge, *blue) < 0.90:
            return False
    return _confirm_phone_text(title, "reward-summary", {"voceganhou", "yougot", "youreceived"},
                               scale=(1.95, 1.7))


def is_in_phone_cosmetic_reward(image):
    side = crop_scaled_region(image, [30, 220, 150, 640])
    if mask_ratio(side, (86, 110, 80), (136, 255, 255)) < 0.70:
        return False
    layouts = (
        ("icon", (1144, 420, 336, 128), ((1042, 562, 193, 87), (1080, 574, 224, 70)),
         (25, 105, 185), (64, 255, 255), {"icone", "icon"}),
        ("spray", (974, 476, 674, 94), ((1044, 610, 226, 73),), (78, 110, 175), (103, 255, 255),
         {"spraydebrawler", "brawlerspray"}),
        ("spray-collection", (1114, 413, 355, 141), ((1050, 561, 180, 91),),
         (78, 110, 175), (103, 255, 255), {"spray"}),
        ("pin", (960, 430, 647, 115), ((1040, 656, 216, 86),),
         (15, 120, 160), (42, 255, 255), {"reacaodebrawler", "brawlerpin"}),
        ("special-pin", (1090, 375, 390, 140), ((1045, 612, 204, 70),),
         (15, 120, 160), (42, 255, 255), {"reacao", "pin"}),
    )
    for kind, title_box, source_boxes, low, high, titles in layouts:
        title = crop_scaled_region(image, title_box)
        if mask_ratio(title, low, high) < 0.14:
            continue
        sources = [(index, crop) for index, box in enumerate(source_boxes)
                   if mask_ratio(crop := crop_scaled_region(image, box), (0, 0, 160), (179, 95, 255)) >= .065]
        if sources and _confirm_phone_text(title, f"{kind}-reward-title", titles) and any(
                _confirm_phone_text(crop, f"{kind}-reward-source-{index}", {"partede", "partof"})
                for index, crop in sources):
            return True
    return False


def is_in_phone_accessory_reward(image):
    heading = crop_scaled_region(image, (1010, 255, 610, 105))
    if mask_ratio(heading, (0, 0, 173), (179, 85, 255)) < .22:
        return False
    icon = crop_scaled_region(image, (360, 320, 350, 450))
    subtitle = crop_scaled_region(image, (1045, 380, 610, 81))
    side = crop_scaled_region(image, (30, 220, 150, 640))
    return (mask_ratio(icon, (35, 135, 130), (91, 255, 255)) >= .23
            and mask_ratio(subtitle, (77, 88, 165), (107, 255, 255)) >= .13
            and mask_ratio(side, (86, 110, 80), (136, 255, 255)) >= .85
            and _confirm_phone_text(heading, "accessory-receipt", {"acessorio", "gadget"}, scale=(1.6, 1.45)))


def has_phone_prestige_emblem(image):
    purple = (119, 95, 52), (163, 255, 255)
    white = (0, 0, 170), (179, 100, 255)
    shield = crop_scaled_region(image, (796, 346, 430, 440))
    icon = crop_scaled_region(image, (892, 419, 244, 296))
    number = crop_scaled_region(image, (936, 789, 130, 142))
    name = crop_scaled_region(image, (878, 59, 262, 85))
    return (mask_ratio(shield, *purple) >= .74 and mask_ratio(icon, *white) >= .25
            and mask_ratio(number, *purple) >= .40 and mask_ratio(number, *white) >= .12
            and mask_ratio(name, *white) >= .16)


def is_in_phone_prestige_receipt(image):
    if has_phone_prestige_emblem(image):
        return True
    badge = crop_scaled_region(image, [760, 274, 505, 528])
    if mask_ratio(badge, (119, 95, 89), (163, 255, 255)) < 0.66:
        return False
    banner = crop_scaled_region(image, [735, 148, 570, 121])
    hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
    edges = cv2.inRange(hsv, (0, 0, 140), (179, 144, 255))
    lettering = cv2.cvtColor(cv2.bitwise_not(edges), cv2.COLOR_GRAY2BGR)
    return _confirm_phone_text(lettering, "prestige-receipt", {"prestigio", "prestigo", "rprestigo", "prestige"},
                               scale=(2, 1.55))


def get_skin_reward_continue_button_center(image):
    button_region = [885, 850, 420, 150]
    crop = crop_scaled_region(image, button_region)
    if crop.size == 0:
        return None

    blue_ratio = mask_ratio(crop, (100, 90, 120), (125, 255, 255))
    white_ratio = mask_ratio(crop, (0, 0, 170), (179, 90, 255))
    dark_ratio = mask_ratio(crop, (0, 0, 0), (179, 255, 80))
    if blue_ratio < 0.28 or white_ratio < 0.025 or dark_ratio < 0.08:
        return None

    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height
    x, y, w, h = button_region
    return int((x + w / 2) * width_ratio), int((y + h / 2) * height_ratio)


def get_skin_reward_equip_button_center(image):
    button_region = [1330, 830, 520, 180]
    crop = crop_scaled_region(image, button_region)
    if crop.size == 0:
        return None

    green_ratio = mask_ratio(crop, (45, 80, 100), (82, 255, 255))
    white_ratio = mask_ratio(crop, (0, 0, 170), (179, 90, 255))
    dark_ratio = mask_ratio(crop, (0, 0, 0), (179, 255, 85))
    if green_ratio < 0.24 or white_ratio < 0.02 or dark_ratio < 0.05:
        return None

    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height
    x, y, w, h = button_region
    return int((x + w / 2) * width_ratio), int((y + h / 2) * height_ratio)


def is_in_skin_reward_unlock(image):
    continue_center = get_skin_reward_continue_button_center(image)
    equip_center = get_skin_reward_equip_button_center(image)
    if continue_center is None and equip_center is None:
        return False

    background = crop_scaled_region(image, [0, 0, 1920, 1080])
    header = crop_scaled_region(image, [900, 0, 850, 110])
    title = crop_scaled_region(image, [860, 150, 900, 360])
    if background.size == 0 or header.size == 0 or title.size == 0:
        return False

    pink_ratio = mask_ratio(background, (138, 55, 90), (176, 255, 255))
    green_ratio = mask_ratio(title, (45, 90, 110), (82, 255, 255))
    white_ratio = mask_ratio(title, (0, 0, 170), (179, 95, 255))
    header_white = mask_ratio(header, (0, 0, 175), (179, 90, 255))
    header_dark = mask_ratio(header, (0, 0, 0), (179, 255, 75))
    return (
        pink_ratio > 0.28
        and green_ratio > 0.06
        and white_ratio > 0.05
        and header_white > 0.045
        and header_dark > 0.03
    )


def is_in_trophy_reward(image):
    return is_template_in_region(image, states_path + 'trophies_screen.png', region_data["trophies_screen"])


def get_trophy_milestone_button(image):
    """Confirm the trophy page and its positive continue button before tapping."""
    title = crop_scaled_region(image, [256, 5, 424, 128])
    cup = crop_scaled_region(image, [112, 24, 146, 132])
    if (mask_ratio(title, (0, 0, 165), (179, 75, 255)) < 0.13
            or mask_ratio(cup, (12, 120, 165), (45, 255, 255)) < 0.14):
        return None

    height, width = image.shape[:2]
    left, top = int(width * 0.82), int(height * 0.83)
    region = image[top:, left:]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (44, 145, 125), (79, 255, 255))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if bw < region.shape[1] * 0.60 or bh < region.shape[0] * 0.42:
        return None

    def read_label(crop):
        scaled = cv2.resize(crop, None, fx=2, fy=1.7, interpolation=cv2.INTER_CUBIC)
        text = ''.join(extract_text_strings(scaled)).casefold()
        return re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', text))

    try:
        if read_label(title) not in {"trofeus", "trophies"}:
            return None
        if read_label(region[y:y + bh, x:x + bw]) not in {"vamosla", "letsgo"}:
            return None
    except (OSError, RuntimeError):
        return None
    return left + x + bw // 2, top + y + bh // 2


def is_in_brawl_pass(image):
    return is_template_in_region(image, states_path + 'brawl_pass_house.PNG', region_data['brawl_pass_house'])


def is_in_star_road(image):
    return is_template_in_region(image, states_path + "go_back_arrow.png", region_data['go_back_arrow'])


def is_in_match_making(image):
    return is_template_in_region(image, states_path + "exit_match_making.png", region_data['exit_match_making'])


def is_in_starr_nova_event(image):
    return is_template_in_region(image, states_path + "starr_nova_event.png", region_data['starr_nova_event'])


def crop_scaled_region(image, region):
    current_height, current_width = image.shape[:2]
    orig_x, orig_y, orig_width, orig_height = region
    width_ratio, height_ratio = current_width / orig_screen_width, current_height / orig_screen_height
    x = int(orig_x * width_ratio)
    y = int(orig_y * height_ratio)
    width = int(orig_width * width_ratio)
    height = int(orig_height * height_ratio)
    return image[y:y + height, x:x + width]


def mask_ratio(crop, lower, upper):
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    return cv2.countNonZero(mask) / max(1, crop.shape[0] * crop.shape[1])


def is_in_star_drop(image):
    return get_star_drop_type(image) is not None


def get_star_drop_type(image):
    if os.environ.get("BORABRAWL_STATE_DIR") and is_in_phone_event_gift(image):
        return "event_gift"
    if is_in_daily_wins_hold_drop(image):
        return "daily_hold"
    if is_in_daily_wins_drop(image) or (
        os.environ.get("BORABRAWL_STATE_DIR") and phone_tap_drop_state(image)
    ):
        return "standard"
    if os.environ.get("BORABRAWL_STATE_DIR") and is_in_phone_chaos_drop(image):
        return "chaos"
    for image_filename in images_with_star_drop:
        match_score = template_match_score_in_region(
            image,
            star_drops_path + image_filename,
            region_data['star_drop'],
        )
        if match_score <= STAR_DROP_TEMPLATE_THRESHOLD:
            continue
        if image_filename in ("angelic_star_drop.png", "demonic_star_drop.png"):
            if not has_special_star_drop_screen_context(image):
                return None
            return "angelic" if image_filename == "angelic_star_drop.png" else "demonic"
        if image_filename == "starr_nova_star_drop.png":
            if not has_starr_nova_star_drop_screen_context(image):
                return None
            return "starr_nova_hold"
        if not has_standard_star_drop_screen_context(image):
            return None
        return "standard"
    if os.environ.get("BORABRAWL_STATE_DIR") and is_in_phone_rare_drop(image):
        return "standard"
    return None


def has_special_star_drop_screen_context(image):
    background = crop_scaled_region(image, [0, 0, 1920, 1080])
    top_title = crop_scaled_region(image, [520, 20, 880, 170])
    if background.size == 0 or top_title.size == 0:
        return False
    purple_ratio = (
        mask_ratio(background, (124, 55, 70), (168, 255, 255))
        + mask_ratio(background, (0, 55, 70), (8, 255, 255))
    )
    blue_ratio = mask_ratio(background, (86, 55, 70), (126, 255, 255))
    title_white = mask_ratio(top_title, (0, 0, 160), (179, 95, 255))
    title_dark = mask_ratio(top_title, (0, 0, 0), (179, 255, 85))
    return (purple_ratio + blue_ratio) > 0.22 and title_white > 0.025 and title_dark > 0.018


def has_starr_nova_star_drop_screen_context(image):
    background = crop_scaled_region(image, [0, 0, 1920, 1080])
    center = crop_scaled_region(image, [600, 220, 720, 660])
    if background.size == 0 or center.size == 0:
        return False
    white_ratio = mask_ratio(background, (0, 0, 165), (179, 95, 255))
    cyan_ratio = mask_ratio(background, (80, 60, 100), (105, 255, 255))
    magenta_ratio = mask_ratio(background, (135, 60, 100), (172, 255, 255))
    dark_ratio = mask_ratio(center, (0, 0, 0), (179, 255, 85))
    return white_ratio > 0.16 and cyan_ratio > 0.018 and magenta_ratio > 0.010 and dark_ratio > 0.008


def has_standard_star_drop_screen_context(image):
    background = crop_scaled_region(image, [340, 75, 1240, 830])
    if background.size == 0:
        return False

    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(
        hsv,
        np.array((38, 55, 55), dtype=np.uint8),
        np.array((92, 255, 255), dtype=np.uint8),
    )
    green_ratio = cv2.countNonZero(green_mask) / max(1, background.shape[0] * background.shape[1])
    if green_ratio < 0.16:
        return False

    top_title = crop_scaled_region(image, [690, 20, 540, 155])
    if top_title.size == 0:
        return False
    title_hsv = cv2.cvtColor(top_title, cv2.COLOR_BGR2HSV)
    bright_text = cv2.inRange(
        title_hsv,
        np.array((35, 0, 120), dtype=np.uint8),
        np.array((95, 255, 255), dtype=np.uint8),
    )
    return cv2.countNonZero(bright_text) > int(
        2200 * (image.shape[1] / orig_screen_width) * (image.shape[0] / orig_screen_height)
    )


_phone_text_cache = {}
_showdown_team_labels = {f"{title}{count}" for title in ("equipesrestantes", "teamsleft", "teamsremaining")
                         for count in ("", "1", "2", "3", "4", "5", "i", "l", "z", "a", "s")}


def _confirm_phone_text(crop, kind, labels, *, scale=(1.7, 1.5), prefix=False, cache_seconds=2,
                        interpolation=cv2.INTER_CUBIC):
    white = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 0, 160), (179, 80, 255))
    signature = cv2.resize(white, (64, 12), interpolation=cv2.INTER_AREA)
    previous, read_at, result = _phone_text_cache.get(kind, (None, 0.0, False))
    if previous is None or cv2.absdiff(signature, previous).mean() > 6 or time.monotonic() - read_at > cache_seconds:
        try:
            words = extract_text_strings(cv2.resize(crop, None, fx=scale[0], fy=scale[1], interpolation=interpolation))
            phrase = unicodedata.normalize("NFKD", " ".join(words)).encode("ascii", "ignore").decode("ascii")
            compact = re.sub(r"[^a-z0-9]", "", phrase.casefold())
            result = compact.startswith(tuple(labels)) if prefix else compact in labels
        except (RuntimeError, OSError, cv2.error):
            result = False
        _phone_text_cache[kind] = signature, time.monotonic(), result
    return result


def get_phone_skin_reward_continue_button(image):
    """Identify the dual-button reward independently of its background color."""
    if get_skin_reward_equip_button_center(image) is None:
        return None
    button = get_skin_reward_continue_button_center(image)
    if button is None:
        return None
    title = crop_scaled_region(image, [950, 155, 910, 180])
    if title.size == 0:
        return None
    accent = cv2.inRange(cv2.cvtColor(title, cv2.COLOR_BGR2HSV), (42, 110, 155), (106, 255, 255))
    if cv2.countNonZero(accent) < accent.size * .10:
        return None
    letters = cv2.cvtColor(cv2.bitwise_not(accent), cv2.COLOR_GRAY2BGR)
    if not _confirm_phone_text(letters, "dual-skin-title", {"novovisual", "newskin", "newrareskin", "newsuperrareskin"},
                               scale=(2, 2), prefix=True):
        return None
    label = crop_scaled_region(image, [970, 900, 300, 108])
    return button if _confirm_phone_text(label, "dual-skin-continue", {"continuar", "continue"}, scale=(2, 2)) else None


def get_phone_alternative_reward_button(image):
    title = crop_scaled_region(image, [585, 242, 850, 115])
    label = crop_scaled_region(image, [838, 645, 330, 118])
    if (mask_ratio(title, (96, 90, 100), (126, 255, 255)) < .45
            or mask_ratio(label, (96, 90, 100), (126, 255, 255)) < .55):
        return None
    if not _confirm_phone_text(title, "alternative-reward-title",
                               {"confirmararecompensaalternativa", "confirmararecompensaalfernativa",
                                "confirmalternativereward"}, scale=(2, 2)):
        return None
    if _confirm_phone_text(label, "alternative-reward-claim", {"resgatar", "claim"}, scale=(2, 2)):
        height, width = image.shape[:2]
        return round(width * .523), round(height * .651)
    return None


def phone_reward_confirmation_state(image):
    if get_phone_skin_reward_continue_button(image) is not None:
        return "phone_skin_reward"
    if get_phone_alternative_reward_button(image) is not None:
        return "phone_reward_confirm"
    return None


def get_phone_login_retry_button(image):
    panel = crop_scaled_region(image, [550, 700, 780, 300])
    if mask_ratio(panel, (0, 0, 22), (179, 55, 63)) < 0.72:
        return None
    title = crop_scaled_region(image, [554, 696, 627, 69])
    button = crop_scaled_region(image, [692, 926, 555, 85])
    if (_confirm_phone_text(title, "login-error", {"falhanologin", "loginfailed", "loginfailure",
                                                   "conexaoperdida", "connectionlost", "lostconnection"}, cache_seconds=15)
            and _confirm_phone_text(button, "login-retry", {"tentarnovamente", "tentardenovo", "tryagain", "retry"},
                                    cache_seconds=15)):
        height, width = image.shape[:2]
        return round(width * 0.495), round(height * 0.898)
    return None


def phone_connection_state(image):
    if get_phone_login_retry_button(image) is not None:
        return "phone_login_error"
    if get_phone_inactivity_reload_button(image) is not None:
        return "phone_inactive"
    if is_phone_session_conflict(image):
        return "phone_session_conflict"
    bar = crop_scaled_region(image, [754, 976, 408, 40])
    filled = mask_ratio(bar, (6, 135, 115), (33, 255, 255))
    empty = mask_ratio(bar, (150, 100, 35), (179, 255, 130))
    if filled + empty < 0.72:
        return None
    label = crop_scaled_region(image, [700, 852, 535, 95])
    if (mask_ratio(label, (0, 0, 164), (179, 95, 255)) >= 0.07
            and _confirm_phone_text(label, "connection-progress", {
                "conectando", "reconectando", "connecting", "reconnecting",
            }, prefix=True, cache_seconds=15)):
        return "phone_connecting"
    return None


def is_phone_session_conflict(image):
    panel = crop_scaled_region(image, [551, 661, 798, 335])
    if mask_ratio(panel, (0, 0, 26), (179, 70, 68)) < .68:
        return False
    title = crop_scaled_region(image, [563, 676, 745, 69])
    body = crop_scaled_region(image, [565, 752, 748, 146])
    button = crop_scaled_region(image, [794, 935, 350, 67])
    return (mask_ratio(button, (0, 0, 166), (179, 105, 255)) >= .045
            and _confirm_phone_text(title, "session-conflict-title", {"conexaoperdida", "connectionlost"},
                                    scale=(2, 2), cache_seconds=15)
            and _confirm_phone_text(body, "session-conflict-body", {
                "outrodispositivoestaconectadoaessejogo", "outrodispositivoestaconectadoaestejogo",
                "anotherdeviceisconnectedtothisgame",
            }, prefix=True, scale=(2, 2), cache_seconds=15)
            and _confirm_phone_text(button, "session-conflict-reload", {"recarregar", "reload"},
                                    scale=(2, 2), cache_seconds=15))


def get_phone_inactivity_reload_button(image):
    panel = crop_scaled_region(image, [551, 661, 798, 335])
    if mask_ratio(panel, (0, 0, 26), (179, 70, 68)) < .68:
        return None
    title = crop_scaled_region(image, [560, 680, 780, 65])
    button = crop_scaled_region(image, [794, 943, 350, 62])
    if (mask_ratio(button, (0, 0, 166), (179, 105, 255)) >= .045
            and _confirm_phone_text(title, "inactive-title", {"desconexaoporinatividade",
                                                               "disconnectedduetoinactivity", "disconnectedforinactivity"},
                                    scale=(2, 2), cache_seconds=10)
            and _confirm_phone_text(button, "inactive-reload", {"recarregar", "reload"}, cache_seconds=10)):
        height, width = image.shape[:2]
        return round(width * .50), round(height * .895)
    return None


def has_phone_showdown_teams_banner(image):
    """Distinguish the Trio spectator HUD from a fullscreen unlock animation."""
    banner = crop_scaled_region(image, [151, 12, 435, 76])
    return (mask_ratio(banner, (0, 0, 175), (179, 90, 255)) >= 0.14
            and mask_ratio(banner, (0, 0, 0), (179, 255, 65)) >= 0.08
            and _confirm_phone_text(banner, "showdown-teams", _showdown_team_labels))


def has_phone_fight_countdown(image):
    digit = crop_scaled_region(image, [1800, 866, 111, 187])
    if (mask_ratio(digit, (0, 0, 170), (179, 90, 255)) < 0.14
            or mask_ratio(digit, (0, 0, 0), (179, 255, 65)) < 0.35):
        return False
    label = crop_scaled_region(image, [1590, 920, 210, 150])
    return (mask_ratio(label, (0, 0, 170), (179, 90, 255)) >= 0.07
            and _confirm_phone_text(label, "fight-countdown", {
                "adisputacomecaem", "adisputacomegaem", "thebattlebeginsin", "battlebeginsin",
            }, scale=(1.75, 1.5)))


def get_phone_rating_later_button(image):
    """Locate Mais tarde on the Android review dialog."""
    if image is None:
        return None
    panel = crop_scaled_region(image, [520, 570, 845, 449])
    if mask_ratio(panel, (0, 0, 22), (179, 55, 63)) < 0.72:
        return None
    title = crop_scaled_region(image, [540, 585, 805, 105])
    later = crop_scaled_region(image, [577, 927, 311, 84])
    if (_confirm_phone_text(title, "rating-title", {"avaliebrawlstars", "ratebrawlstars"})
            and _confirm_phone_text(later, "rating-later", {"maistarde", "later", "notnow"})):
        height, width = image.shape[:2]
        return round(width * 0.38), round(height * 0.897)
    return None


def get_phone_team_decline_button(image):
    red = crop_scaled_region(image, [744, 635, 226, 85])
    green = crop_scaled_region(image, [1038, 635, 226, 85])
    red_ratio = (mask_ratio(red, (0, 150, 120), (12, 255, 255))
                 + mask_ratio(red, (168, 150, 120), (179, 255, 255)))
    if red_ratio < 0.44:
        return None
    if mask_ratio(green, (42, 140, 120), (81, 255, 255)) < 0.50:
        return None
    title = crop_scaled_region(image, [760, 228, 494, 85])
    if (_confirm_phone_text(title, "team-title", {"conviteparaequipe", "teaminvitation"})
            and _confirm_phone_text(red, "team-decline", {"recusar", "decline"})):
        height, width = image.shape[:2]
        return round(width * 0.447), round(height * 0.627)
    return None


def get_phone_dialog_dismiss_button(image):
    if image is None:
        return None
    return get_phone_rating_later_button(image) or get_phone_team_decline_button(image)


def get_phone_daily_series_claim_button(image):
    """Confirm the free daily login reward from its title and claim button."""
    button = crop_scaled_region(image, [1374, 782, 349, 123])
    if mask_ratio(button, (42, 135, 125), (83, 255, 255)) < 0.48:
        return None
    panel = crop_scaled_region(image, [1284, 151, 340, 184])
    if mask_ratio(panel, (136, 135, 110), (171, 255, 255)) < 0.65:
        return None
    title = crop_scaled_region(image, [607, 131, 671, 177])
    if (_confirm_phone_text(title, "daily-series-title", {"seriediaria", "dailystreak"}, scale=(1.2, 1.2))
            and _confirm_phone_text(button, "daily-series-claim", {"resgatar", "resgat", "claim"},
                                    scale=(1.2, 1.2))):
        height, width = image.shape[:2]
        return round(width * 0.804), round(height * 0.782)
    return None


def is_in_phone_claw_reward(image):
    """Recognize the full-screen claw tutorial and its animation, even without the prompt."""
    sky = (86, 35, 120), (108, 185, 255)
    if mask_ratio(crop_scaled_region(image, [69, 36, 340, 335]), *sky) < .88:
        return False
    if mask_ratio(crop_scaled_region(image, [1724, 28, 145, 168]), *sky) < .88:
        return False
    lever = crop_scaled_region(image, [115, 616, 288, 248])
    pile = crop_scaled_region(image, [739, 737, 422, 245])
    return (mask_ratio(lever, (32, 100, 75), (86, 255, 255)) >= .45
            and mask_ratio(pile, (17, 105, 155), (40, 255, 255)) >= .32)


def get_phone_claw_release_button(image):
    """Find the release control in a confirmed claw scene, including between prompts."""
    height, width = image.shape[:2]
    point = round(width * .893), round(height * .798)
    cap = crop_scaled_region(image, [1630, 760, 162, 133])
    face = crop_scaled_region(image, [1681, 807, 70, 72])
    rim = crop_scaled_region(image, [1640, 862, 185, 66])
    if (mask_ratio(cap, (14, 100, 200), (42, 255, 255)) >= .40
            and mask_ratio(face, (0, 0, 222), (179, 104, 255)) >= .18
            and mask_ratio(rim, (4, 150, 170), (27, 255, 255)) >= .06):
        return point

    label = crop_scaled_region(image, [1155, 797, 379, 235])
    if (mask_ratio(label, (0, 0, 196), (179, 70, 255)) < .26
            or mask_ratio(label, (0, 0, 0), (179, 255, 79)) < .20):
        return None
    if _confirm_phone_text(label, "claw-release", {"solteagarra", "releasetheclaw", "droptheclaw"},
                           scale=(1.65, 1.4), interpolation=cv2.INTER_LINEAR):
        return point
    return None


def get_phone_hyperbuffie_reward_button(image):
    background = crop_scaled_region(image, [34, 114, 160, 369])
    if mask_ratio(background, (123, 84, 77), (160, 255, 255)) < .86:
        return None
    white = (0, 0, 177), (179, 100, 255)
    prompt = crop_scaled_region(image, [570, 946, 930, 101])
    height, width = image.shape[:2]
    point = round(width * .521), round(height * .923)
    if mask_ratio(prompt, *white) >= .06 and _confirm_phone_text(
            prompt, "hyperbuffie-prompt", {"toqueparamelhorarahipercarga", "taptoupgradeyourhypercharge",
                                           "taptoupgradehypercharge"}, scale=(2, 2), interpolation=cv2.INTER_LINEAR):
        return point
    details = crop_scaled_region(image, [1045, 676, 720, 155])
    badge = crop_scaled_region(image, [292, 649, 259, 101])
    if (mask_ratio(details, *white) >= .13 and mask_ratio(badge, *white) >= .022
            and _confirm_phone_text(details, "hyperbuffie-details", {"duracaodahipercarga", "hyperchargeduration"},
                                    prefix=True, scale=(2, 2), interpolation=cv2.INTER_LINEAR)
            and _confirm_phone_text(badge, "hyperbuffie-badge", {"buffie"}, scale=(2, 2), interpolation=cv2.INTER_LINEAR)):
        return point
    return None


def get_phone_power_bonus_button(image):
    purple = (122, 55, 110), (172, 255, 255)
    # The unlock receipt offers Continue and a separate matchmaking button.
    # Confirm the receipt and click only the blue Continue button.
    receipt = crop_scaled_region(image, (1060, 181, 550, 145))
    proceed = crop_scaled_region(image, (1128, 934, 239, 73))
    start = crop_scaled_region(image, (1450, 934, 285, 73))
    if (mask_ratio(receipt, *purple) >= .65 and mask_ratio(proceed, (90, 120, 115), (130, 255, 255)) >= .45
            and mask_ratio(start, (35, 110, 115), (88, 255, 255)) >= .45
            and _confirm_phone_text(receipt, "power-bonus-receipt", {"bonusdepoder", "powerbonus"}, scale=(2, 2))
            and _confirm_phone_text(proceed, "power-bonus-continue", {"continuar", "continue"}, scale=(2, 2))):
        height, width = image.shape[:2]
        return round(width * .65), round(height * .90)
    background = crop_scaled_region(image, (95, 135, 150, 205))
    if mask_ratio(background, *purple) < .85:
        return None
    white = (0, 0, 175), (179, 95, 255)
    dark = (0, 0, 0), (179, 255, 85)
    for area in ((170, 363, 310, 153), (1575, 363, 305, 153)):
        prompt = crop_scaled_region(image, area)
        if mask_ratio(prompt, *white) < .14 or mask_ratio(prompt, *dark) < .07:
            return None
    title = crop_scaled_region(image, (790, 967, 441, 89))
    if (mask_ratio(title, *purple) >= .70 and mask_ratio(title, *white) >= .09
            and _confirm_phone_text(title, "power-bonus", {"bonusdepoder", "powerbonus"}, scale=(2, 2))):
        height, width = image.shape[:2]
        return round(width * .165), round(height * .69)
    return None


def is_in_phone_battle_highlight(image):
    advance = crop_scaled_region(image, [1592, 956, 282, 87])
    share = crop_scaled_region(image, [1590, 27, 282, 87])
    blue = (92, 105, 120), (128, 255, 255)
    if mask_ratio(advance, *blue) < .35 or mask_ratio(share, *blue) < .35:
        return False
    title = crop_scaled_region(image, [84, 10, 745, 132])
    return _confirm_phone_text(title, "battle-highlight", {"destaquedabatalha", "battlehighlight"})


def is_in_phone_event_gift(image):
    gift = crop_scaled_region(image, [806, 332, 404, 511])
    if mask_ratio(gift, (0, 100, 120), (179, 255, 255)) < .60:
        return False
    outline = mask_ratio(gift, (0, 0, 0), (179, 255, 85))
    ribbon = mask_ratio(gift, (12, 137, 145), (40, 255, 255))
    if outline < .045 and not (outline >= .025 and ribbon >= .10):
        # A fully lit gold present has its dark contour outside the center crop.
        wide_gift = crop_scaled_region(image, (590, 128, 827, 903))
        if ribbon < .45 or mask_ratio(wide_gift, (0, 0, 0), (179, 255, 85)) < .025:
            return False
    title = crop_scaled_region(image, [95, 8, 750, 120])
    return (mask_ratio(title, (0, 0, 0), (179, 255, 85)) >= .4
            and mask_ratio(title, (0, 0, 160), (179, 80, 255)) >= .11
            and _confirm_phone_text(title, "event-gift", {
                "vitoriasdiarias", "vitoriasdiartas", "vttoriasdiartas", "dailywins", "megamissoes", "megaquests",
            }, scale=(2, 2), prefix=True))


def phone_tap_drop_state(image):
    """Check the header or opening prompt on the Android star drop screen."""
    dark = (0, 0, 0), (179, 255, 85)
    white = (0, 0, 160), (179, 80, 255)
    title = crop_scaled_region(image, [50, 8, 718, 136])
    footer = crop_scaled_region(image, [755, 880, 500, 90])
    final_prompt = crop_scaled_region(image, [742, 946, 520, 90])
    daily = mask_ratio(title, *dark) >= 0.40 and mask_ratio(title, *white) >= 0.11
    prompt = mask_ratio(footer, *dark) >= 0.06 and mask_ratio(footer, *white) >= 0.08
    ready_to_open = mask_ratio(final_prompt, *dark) >= 0.06 and mask_ratio(final_prompt, *white) >= 0.08
    if not (daily or prompt or ready_to_open):
        return None
    badge = crop_scaled_region(image, [620, 170, 680, 720])
    if mask_ratio(badge, *dark) < 0.06 or mask_ratio(badge, (0, 90, 125), (179, 255, 255)) < 0.26:
        return None
    if daily and _confirm_phone_text(title, "daily", {"vitoriasdiarias", "dailywins", "megamissoes", "megaquests"}):
        return "daily_star_drop"
    if ready_to_open and _confirm_phone_text(final_prompt, "last", {"toqueparaabr", "taptoopen"}, prefix=True):
        return "star_drop"
    opening_labels = {
        "melhorarchances", "toquetoquetoque", "toquetoquefoque", "upgradechances", "taptaptap",
    }
    if prompt and _confirm_phone_text(footer, "prompt", opening_labels):
        return "star_drop"
    return None


def is_in_phone_rare_drop(image):
    """Recognize the rare drop between taps, when the opening prompt disappears."""
    dark = (0, 0, 0), (179, 255, 86)
    title = crop_scaled_region(image, [804, 31, 405, 150])
    if mask_ratio(title, *dark) < 0.09:
        return False
    green = (40, 61, 100), (88, 255, 255)
    sides = ((29, 190, 195, 690), (1690, 210, 195, 675))
    if any(mask_ratio(crop_scaled_region(image, side), *green) < 0.88 for side in sides):
        return False
    star = crop_scaled_region(image, [813, 361, 441, 455])
    return (mask_ratio(star, *dark) >= 0.055
            and mask_ratio(star, (15, 100, 116), (40, 255, 255)) >= 0.14
            and mask_ratio(star, (0, 0, 178), (179, 78, 255)) >= 0.17
            and _confirm_phone_text(title, "rare-drop", {"raro", "rare"}))


def is_in_phone_chaos_drop(image):
    """Recognize the dark badge with two glowing eyes on an Android Chaos Drop."""
    dark = (0, 0, 0), (179, 255, 86)
    title_center = crop_scaled_region(image, [788, 21, 426, 163])
    if not 0.10 <= mask_ratio(title_center, *dark) <= 0.42:
        return False
    badge = crop_scaled_region(image, [758, 310, 504, 554])
    if mask_ratio(badge, *dark) < 0.32:
        return False
    bright_color = (0, 97, 151), (179, 255, 255)
    eyes = ([864, 568, 128, 130], [1024, 568, 140, 130])
    if any(mask_ratio(crop_scaled_region(image, eye), *bright_color) < 0.21 for eye in eyes):
        return False
    title = crop_scaled_region(image, [616, 19, 768, 165])
    return _confirm_phone_text(title, "chaos-drop-rarity", {
        "raro", "rare", "superraro", "superrare", "epico", "epic", "mitico", "mythic",
        "lendario", "legendary", "ultra", "ultralendario", "ultralegendary",
    }, scale=(2.0, 1.7))


def is_in_daily_wins_drop(image):
    current_height, current_width = image.shape[:2]
    width_ratio, height_ratio = current_width / orig_screen_width, current_height / orig_screen_height

    def scaled_region(region):
        x, y, w, h = region
        return (
            int(x * width_ratio),
            int(y * height_ratio),
            int(w * width_ratio),
            int(h * height_ratio),
        )

    cx, cy, cw, ch = scaled_region([430, 90, 900, 760])
    center = image[cy:cy + ch, cx:cx + cw]
    if center.size == 0:
        return False

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    bright_green_mask = cv2.inRange(
        hsv,
        np.array((42, 100, 120), dtype=np.uint8),
        np.array((78, 255, 255), dtype=np.uint8),
    )
    bright_green_pixels = cv2.countNonZero(bright_green_mask)
    green_ratio = bright_green_pixels / max(1, center.shape[0] * center.shape[1])
    if green_ratio < 0.10:
        return False

    tx, ty, tw, th = scaled_region([0, 0, 520, 170])
    title = image[ty:ty + th, tx:tx + tw]
    if title.size == 0:
        return False

    title_hsv = cv2.cvtColor(title, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(
        title_hsv,
        np.array((0, 0, 160), dtype=np.uint8),
        np.array((179, 80, 255), dtype=np.uint8),
    )
    white_pixels = cv2.countNonZero(white_mask)
    dark_title_ratio = mask_ratio(title, (0, 0, 0), (179, 255, 85))
    if white_pixels <= int(1800 * width_ratio * height_ratio) or dark_title_ratio < 0.08:
        return False

    rx, ry, rw, rh = scaled_region([690, 20, 540, 170])
    rarity = image[ry:ry + rh, rx:rx + rw]
    if rarity.size == 0:
        return False
    rarity_green = mask_ratio(rarity, (42, 90, 100), (95, 255, 255))
    rarity_dark = mask_ratio(rarity, (0, 0, 0), (179, 255, 85))
    if rarity_green <= 0.055 or rarity_dark <= 0.035:
        return False

    sx, sy, sw, sh = scaled_region([620, 170, 680, 720])
    star = image[sy:sy + sh, sx:sx + sw]
    if star.size == 0:
        return False
    star_yellow = mask_ratio(star, (16, 70, 120), (42, 255, 255))
    star_dark = mask_ratio(star, (0, 0, 0), (179, 255, 85))
    star_white = mask_ratio(star, (0, 0, 180), (179, 70, 255))
    return star_yellow > 0.075 and star_dark > 0.025 and star_white > 0.010


def is_in_daily_wins_hold_drop(image):
    current_height, current_width = image.shape[:2]
    width_ratio, height_ratio = current_width / orig_screen_width, current_height / orig_screen_height

    def scaled_region(region):
        x, y, w, h = region
        return (
            int(x * width_ratio),
            int(y * height_ratio),
            int(w * width_ratio),
            int(h * height_ratio),
        )

    background = crop_scaled_region(image, [0, 0, 1920, 1080])
    if background.size == 0:
        return False
    purple_ratio = (
        mask_ratio(background, (124, 65, 90), (168, 255, 255))
        + mask_ratio(background, (0, 65, 90), (8, 255, 255))
    )
    if purple_ratio < 0.34:
        return False

    tx, ty, tw, th = scaled_region([0, 0, 540, 170])
    title = image[ty:ty + th, tx:tx + tw]
    if title.size == 0:
        return False
    title_white = mask_ratio(title, (0, 0, 160), (179, 90, 255))
    title_dark = mask_ratio(title, (0, 0, 0), (179, 255, 85))
    if title_white < 0.11 or title_dark < 0.08:
        return False

    sx, sy, sw, sh = scaled_region([520, 160, 720, 520])
    star = image[sy:sy + sh, sx:sx + sw]
    if star.size == 0:
        return False
    star_cyan = mask_ratio(star, (82, 45, 130), (108, 255, 255))
    star_pink = mask_ratio(star, (138, 45, 130), (174, 255, 255))
    star_white = mask_ratio(star, (0, 0, 178), (179, 85, 255))
    star_dark = mask_ratio(star, (0, 0, 0), (179, 255, 85))
    if star_cyan < 0.055 or star_pink < 0.035 or star_white < 0.065 or star_dark < 0.035:
        return False

    bx, by, bw, bh = scaled_region([680, 760, 560, 130])
    bottom = image[by:by + bh, bx:bx + bw]
    if bottom.size == 0:
        return False
    bottom_white = mask_ratio(bottom, (0, 0, 170), (179, 85, 255))
    bottom_dark = mask_ratio(bottom, (0, 0, 0), (179, 255, 85))
    return bottom_white > 0.075 and bottom_dark > 0.05


def get_starr_nova_hub_back_button_center(image):
    current_height, current_width = image.shape[:2]
    width_ratio = current_width / orig_screen_width
    height_ratio = current_height / orig_screen_height

    back_crop = crop_scaled_region(image, [0, 0, 150, 115])
    if back_crop.size == 0:
        return None

    hsv = cv2.cvtColor(back_crop, cv2.COLOR_BGR2HSV)
    white_ratio = cv2.countNonZero(
        cv2.inRange(hsv, np.array((0, 0, 180), dtype=np.uint8), np.array((179, 75, 255), dtype=np.uint8))
    ) / max(1, back_crop.shape[0] * back_crop.shape[1])
    dark_ratio = cv2.countNonZero(
        cv2.inRange(hsv, np.array((0, 0, 0), dtype=np.uint8), np.array((179, 255, 130), dtype=np.uint8))
    ) / max(1, back_crop.shape[0] * back_crop.shape[1])

    if white_ratio < 0.055 or dark_ratio < 0.18:
        return None

    return int(65 * width_ratio), int(55 * height_ratio)


def is_starr_nova_hub_screen(image):
    if get_starr_nova_hub_back_button_center(image) is None:
        return False

    top_logo = crop_scaled_region(image, [135, 0, 750, 130])
    event_timer = crop_scaled_region(image, [1120, 0, 560, 105])
    skin_card = crop_scaled_region(image, [250, 70, 650, 210])
    bottom_tabs = crop_scaled_region(image, [260, 880, 1400, 200])
    comic_background = crop_scaled_region(image, [900, 110, 880, 650])
    if (
            top_logo.size == 0
            or event_timer.size == 0
            or skin_card.size == 0
            or bottom_tabs.size == 0
            or comic_background.size == 0
    ):
        return False

    logo_white = mask_ratio(top_logo, (0, 0, 165), (179, 105, 255))
    logo_cyan = mask_ratio(top_logo, (80, 70, 110), (105, 255, 255))
    timer_magenta = mask_ratio(event_timer, (140, 80, 110), (172, 255, 255))
    timer_cyan = mask_ratio(event_timer, (82, 70, 110), (102, 255, 255))
    timer_black = mask_ratio(event_timer, (0, 0, 0), (179, 255, 70))
    card_cyan = mask_ratio(skin_card, (80, 70, 110), (105, 255, 255))
    card_pink = mask_ratio(skin_card, (135, 70, 110), (172, 255, 255))
    bottom_yellow = mask_ratio(bottom_tabs, (18, 80, 120), (42, 255, 255))
    bottom_magenta = mask_ratio(bottom_tabs, (135, 80, 110), (172, 255, 255))
    bottom_gray = mask_ratio(bottom_tabs, (0, 0, 70), (179, 80, 190))
    background_gray = mask_ratio(comic_background, (0, 0, 95), (179, 80, 255))
    background_blue = mask_ratio(comic_background, (95, 70, 70), (125, 255, 255))

    top_event_anchor = timer_black > 0.20 and timer_magenta > 0.012 and timer_cyan > 0.010
    content_anchor = (
            (card_cyan > 0.012 and card_pink > 0.006)
            or card_pink > 0.018
            or background_gray > 0.42
    )
    bottom_anchor = bottom_gray > 0.22 and (bottom_yellow > 0.008 or bottom_magenta > 0.012)
    comic_anchor = background_gray > 0.34 and background_blue < 0.18
    return (
            logo_white > 0.025
            and logo_cyan > 0.003
            and top_event_anchor
            and comic_anchor
            and content_anchor
            and bottom_anchor
    )


def get_state(screenshot, *, distinguish_daily_series=False):
    if screenshot is None:
        raise ValueError("get_state called with None screenshot")
    if screenshot.ndim == 3 and screenshot.shape[2] == 3:
        screenshot = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)
    state = get_in_game_state(screenshot, distinguish_daily_series=distinguish_daily_series)
    if config_bool(load_toml_as_dict("cfg/debug_settings.toml").get('verbose_debug'), False):
        debug_dir = resolve_project_path("debug_frames")
        os.makedirs(debug_dir, exist_ok=True)
        frame_path = os.path.join(
            debug_dir,
            f"state_screenshot_{state}_{len(os.listdir(debug_dir))}.png",
        )
        imwrite_unicode(frame_path, cv2.cvtColor(screenshot, cv2.COLOR_BGR2RGB))
    return state
