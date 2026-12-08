from dataclasses import dataclass, field
import re
import unicodedata

import cv2
import numpy as np

from utils import extract_all_text_boxes, get_ocr_reader


MAX_OBSERVED_TROPHY_LOSS = 30
_BALL_RESULT_COLUMNS = ((155, 226), (266, 346), (380, 454), (547, 622), (665, 729), (780, 854))


@dataclass(frozen=True)
class TrophyReading:
    total: int | None
    delta: int | None
    frame: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BallScoreReading:
    goals: int
    score: tuple[int, int]
    column: int


def _recognize_mask(mask, alphabet, *, dark_text=False, horizontal_scale=3):
    if cv2.countNonZero(mask) < 12:
        return ""
    padded = cv2.copyMakeBorder(mask, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    fitted = cv2.resize(padded, None, fx=horizontal_scale, fy=3, interpolation=cv2.INTER_CUBIC)
    if dark_text:
        fitted = cv2.bitwise_not(fitted)
    readings = get_ocr_reader().recognize(fitted, allowlist=alphabet)
    return "".join(readings[0][1].split()) if readings and readings[0][2] >= 0.60 else ""


def _read_number(image, alphabet, *, signed=False):
    white = cv2.inRange(image, (165, 165, 165), (255, 255, 255))
    if signed:
        red = cv2.inRange(image, (170, 50, 45), (255, 165, 165))
        white = cv2.bitwise_or(white, red)
    return _recognize_mask(white, alphabet)


def _read_dark_digits(image, alphabet):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(gray, 156, 255)
    return _recognize_mask(mask, alphabet, dark_text=True, horizontal_scale=4)


def _read_trophy_bar_total(frame):
    alphabet = "0123456789/"
    pattern = r"(\d{1,4})/(250|500|750|1000)"
    # The right edge of the trophy icon reaches column 143 during the animation.
    match = re.fullmatch(pattern, _read_number(frame[118:143, 146:227], alphabet))
    if match is None:
        match = re.fullmatch(pattern, _read_dark_digits(frame[118:143, 146:230], alphabet))
    if match is None:
        match = re.fullmatch(pattern, _read_number(frame[118:143, 144:226], alphabet))
    return int(match[1]) if match and int(match[1]) <= int(match[2]) else None


def receipt_trophy_reading(path, result):
    try:
        image = cv2.imread(str(path))
        if image is None:
            return None
        return read_trophy_result(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), result)
    except (cv2.error, OSError, RuntimeError):
        return None


def _parse_signed(text):
    if re.fullmatch(r"[+-]\d{1,2}|0", text):
        return int(text)
    return None


def _read_loss_delta(frame, initial):
    if initial is not None and -MAX_OBSERVED_TROPHY_LOSS <= initial <= 0:
        return initial
    for edge in (140, 132):
        delta = _parse_signed(_read_dark_digits(frame[73:101, 100:edge], "+-0123456789"))
        if delta is not None and -MAX_OBSERVED_TROPHY_LOSS <= delta <= 0:
            return delta
    delta = _parse_signed(_read_number(frame[74:100, 102:141], "-0123456789", signed=True))
    if delta is not None and -MAX_OBSERVED_TROPHY_LOSS <= delta <= 0:
        return delta
    # The two-pixel minus can disappear in OCR even when its connected component is clean.
    mask = cv2.inRange(frame[74:101, 101:139], (175, 175, 175), (255, 255, 255))
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    ends = [x + width for x, y, width, height, area in components[1:]
            if x <= 8 and 11 <= y <= 16 and 6 <= width <= 12 and 1 <= height <= 3 and area >= width]
    if len(ends) == 1:
        digits = mask[:, ends[0]:]
        text = _recognize_mask(digits, "0123456789") or _recognize_mask(digits, "0123456789", dark_text=True)
        if re.fullmatch(r"[0-9]{1,2}", text) and int(text) <= MAX_OBSERVED_TROPHY_LOSS:
            return -int(text)
    return None


def outlined_glyphs(gray, threshold, *, min_area=7, min_height=5):
    dark = cv2.inRange(gray, 0, threshold)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    _, labels, components, _ = cv2.connectedComponentsWithStats(255 - closed, connectivity=4)
    mask = np.zeros_like(gray)
    glyphs = []
    height, width = gray.shape
    for label, (x, y, w, h, area) in enumerate(components[1:], 1):
        if x > 0 and y > 0 and x + w < width and y + h < height and area >= min_area and h >= min_height:
            mask[labels == label] = 255
            glyphs.append((x, y, w, h))
    return mask, sorted(glyphs)


def read_account_trophy_total(frame):
    """Read the Trophy Road counter in the top-left lobby card."""
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    card = view[5:47, 202:281]
    hsv = cv2.cvtColor(card, cv2.COLOR_RGB2HSV)
    if cv2.inRange(hsv[:, :22], (14, 120, 160), (42, 255, 255)).mean() < 16:
        return None
    # The yellow fill resembles the card behind it. Isolate the interiors
    # bounded by each digit's dark outline before sending them to OCR.
    gray = cv2.cvtColor(view[12:37, 221:277], cv2.COLOR_RGB2GRAY)
    readings = {}
    for threshold in (100, 118, 109):
        mask, glyphs = outlined_glyphs(gray, threshold)
        x, y, w, h = cv2.boundingRect(mask)
        if not glyphs or x + w >= gray.shape[1] - 1:
            continue
        digits = _recognize_mask(mask[y:y + h, x:x + w], "0123456789", dark_text=True, horizontal_scale=4)
        if len(digits) == len(glyphs) and re.fullmatch(r"[0-9]{1,7}", digits):
            readings[digits] = readings.get(digits, 0) + 1
            if readings[digits] == 2:
                return int(digits)
    return None


def read_lobby_trophy_total(frame):
    if frame.shape[:2] != (456, 960):
        frame = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    try:
        bar = cv2.cvtColor(frame[66:84, 440:542], cv2.COLOR_RGB2HSV)
        gold = cv2.inRange(bar, (13, 92, 145), (40, 255, 255))
        white = cv2.inRange(bar, (0, 0, 188), (179, 42, 255))
        icon_edges = []
        for mask, minimum_width, minimum_area in ((gold, 8, 32), (white, 11, 60)):
            _, _, components, _ = cv2.connectedComponentsWithStats(mask)
            for x, _, width, height, area in components[1:]:
                if minimum_width <= width <= 23 and height >= 8 and area >= minimum_area and 22 <= x + width <= 75:
                    icon_edges.append(x + width)
            if icon_edges:
                break
        if not icon_edges:
            return None

        # The trophy flashes white. Keep only the glyphs to its right.
        start = max(icon_edges) + 1
        digits = white[:, start:start + 39]
        _, labels, components, _ = cv2.connectedComponentsWithStats(digits)
        for label, (_, _, _, height, area) in enumerate(components[1:], 1):
            if height < 7 or area < 12:
                digits[labels == label] = 0
        text = _recognize_mask(digits, "0123456789", dark_text=True, horizontal_scale=4)
        if re.fullmatch(r"\d{1,4}", text) and int(text) <= 5000:
            return int(text)
    except (cv2.error, OSError, RuntimeError):
        return None
    return None


def read_lobby_power_level(frame):
    if frame.shape[:2] != (456, 960):
        frame = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    try:
        badge_region = frame[46:95, 483:605]
        hsv = cv2.cvtColor(badge_region, cv2.COLOR_RGB2HSV)
        purple = cv2.inRange(hsv, (139, 125, 124), (179, 255, 255))
        _, _, components, _ = cv2.connectedComponentsWithStats(purple)
        levels = set()
        for x, y, width, height, area in components[1:]:
            if not (17 <= width <= 39 and 17 <= height <= 49 and area >= 130):
                continue
            cx, cy = round(x + width / 2), round(y + height / 2)
            half_height, half_width = 8, 10
            if height > 39:
                # The max-level animation extends above the circular number badge.
                if height > width * 1.42:
                    continue
                cy = y + height - round(width * 0.43)
                half_height, half_width = 9, 11
            digits = badge_region[max(0, cy - half_height):cy + half_height,
                                  max(0, cx - half_width):cx + half_width]
            text = _read_number(digits, "0123456789")
            if not re.fullmatch(r"[1-9]|1[01]", text):
                white = cv2.inRange(digits, (178, 178, 178), (255, 255, 255))
                text = _recognize_mask(white, "0123456789", dark_text=True, horizontal_scale=4)
            if re.fullmatch(r"[1-9]|1[01]", text):
                levels.add(int(text))
        return next(iter(levels)) if len(levels) == 1 else None
    except (cv2.error, OSError, RuntimeError):
        return None


def read_brawler_card_power_level(frame):
    if frame.shape[:2] != (456, 960):
        frame = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    badge = frame[179:224, 724:766]
    purple = cv2.inRange(cv2.cvtColor(badge, cv2.COLOR_RGB2HSV), (139, 125, 124), (179, 255, 255))
    if cv2.countNonZero(purple) < 245:
        return None
    # The card has eleven segments and fills them from left to right.
    bar = cv2.cvtColor(frame[211:222, 770:939], cv2.COLOR_RGB2HSV)
    filled = cv2.inRange(bar, (133, 117, 141), (179, 255, 255))
    edges = [round(index * filled.shape[1] / 11) for index in range(12)]
    coverage = [filled[:, left:right].mean() / 255 for left, right in zip(edges, edges[1:])]
    level = sum(value >= 0.34 for value in coverage)
    if level and min(coverage[:level]) >= 0.34 and all(value <= 0.12 for value in coverage[level:]):
        return int(level)
    digits = frame[193:216, 735:757]
    white = cv2.inRange(digits, (178, 178, 178), (255, 255, 255))
    # Widen the narrow white digits so the top bar of a 7 survives OCR.
    try:
        text = _recognize_mask(white, "0123456789", dark_text=True, horizontal_scale=4)
    except (cv2.error, OSError, RuntimeError):
        return None
    return int(text) if re.fullmatch(r"[1-9]|1[01]", text) else None


def _result_card_layout(frame):
    # Trio uses a report button and staggered cards in the center of the screen.
    report = frame[10:43, 693:782]
    center_card = frame[270:326, 442:568]
    if all((region.max(axis=2) <= 88).mean() >= 0.44 and (region.min(axis=2) >= 180).mean() >= 0.05
           for region in (report, center_card)):
        return ((435, 268), (300, 284), (575, 252))

    button = cv2.cvtColor(frame[11:39, 796:875], cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(button, (94, 100, 115), (127, 255, 255))
    text = cv2.inRange(button, (0, 0, 190), (179, 78, 255))
    if cv2.countNonZero(blue) >= blue.size * 0.42 and cv2.countNonZero(text) >= text.size * 0.10:
        red, green, blue_channel = cv2.split(frame[14:53, 12:57])
        if ((red > 125) & (green < 85) & (blue_channel < 95)).mean() > 0.72:
            return ((109, 320), (232, 320), (354, 320))
        return ((128, 314), (263, 314), (397, 314))
    return ()


def result_shows_statistics(frame):
    """Identify the statistics page before the trophy summary."""
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA) if frame.shape[:2] != (456, 960) else frame
    return bool(_result_card_layout(view))


def result_detail_close_visible(frame):
    height, width = frame.shape[:2]
    button = frame[round(11 * height / 456):round(46 * height / 456),
                   round(897 * width / 960):round(950 * width / 960)]
    hsv = cv2.cvtColor(button, cv2.COLOR_RGB2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, (155, 130, 100), (179, 255, 255)),
                         cv2.inRange(hsv, (0, 130, 100), (12, 255, 255)))
    white = cv2.inRange(hsv, (0, 0, 200), (179, 70, 255))
    return red.mean() > 0.53 * 255 and 0.06 * 255 < white.mean() < 0.20 * 255


def _player_key(text):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", text).casefold())


def read_lobby_player(frame):
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    crop = cv2.resize(view[43:62, 62:150], None, fx=3, fy=3)
    entries = extract_all_text_boxes(crop)
    return next((_player_key(row["text"]) for row in entries if row["confidence"] >= 0.50), "")


def read_brawl_ball_goal_statistics(frame, player, result):
    """Read the six players' official goal counts below the ball icon."""
    from brawl_ball_vision import _score_digit

    if not player or not result_detail_close_visible(frame):
        return None
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    for icon, minimum in ((view[4:31, 447:480], 0.14), (view[373:409, 484:544], 0.025)):
        teal = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_RGB2HSV), (78, 65, 78), (111, 255, 240))
        if teal.mean() < minimum * 255:
            return None
    goals = [_score_digit(view[378:410, left:right]) for left, right in _BALL_RESULT_COLUMNS]
    if None in goals:
        return None
    score = sum(goals[:3]), sum(goals[3:])
    outcome = "victory" if score[0] > score[1] else "defeat" if score[0] < score[1] else "draw"
    if max(score) > 2 or outcome != result:
        return None
    header = cv2.resize(view[204:227, 124:485], None, fx=2, fy=2)
    matches = [row["box"]["center"][0] / 2 + 124 for row in extract_all_text_boxes(header)
               if row["confidence"] >= 0.64 and _player_key(row["text"]) == player]
    if len(matches) != 1:
        return None
    column = int(matches[0] >= 246) + int(matches[0] >= 366)
    return BallScoreReading(goals[column], score, column)


def read_brawl_ball_result_amounts(frame, column):
    """Cross-check damage and healing in the already verified player's column."""
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    left, right = _BALL_RESULT_COLUMNS[column]
    amounts = {}
    for key, low, high in (("damage", 288, 308), ("healing", 319, 339)):
        cell = view[low:high, left:right]
        gray = cv2.cvtColor(cell, cv2.COLOR_RGB2GRAY)
        bright = cv2.inRange(cell, (185, 185, 185), (255, 255, 255))
        masks = ((cv2.inRange(gray, 172, 255), False), (cv2.inRange(gray, 192, 255), True),
                 (bright, True))
        readings = set()
        for mask, invert in masks:
            x, y, width, height = cv2.boundingRect(mask)
            if not (4 <= width <= 66 and 8 <= height <= 18):
                continue
            try:
                text = _recognize_mask(mask[y:y + height, x:x + width], "0123456789",
                                       dark_text=invert, horizontal_scale=2)
            except (cv2.error, OSError, RuntimeError):
                continue
            if not re.fullmatch(r"\d{1,6}", text):
                continue
            if text in readings:
                amounts[key] = int(text)
                break
            readings.add(text)
    return amounts


def _card_main_stat(frame, left, top):
    row = frame[top + 66:top + 92, left + 26:left + 128]
    white = cv2.inRange(row, (173, 173, 173), (255, 255, 255))
    _, labels, components, _ = cv2.connectedComponentsWithStats(white)
    for label, (x, y, width, height, area) in enumerate(components[1:], 1):
        if x > 42 or not (9 <= width <= 19 and 9 <= height <= 17 and area >= 48):
            continue
        badge = (labels[y:y + height, x:x + width] == label)
        fill = area / (width * height)
        upper = badge[:height // 2].mean()
        lower = badge[height // 2:].mean()
        value = row[:, x + width + 3:]
        if fill >= 0.68 and upper > lower + 0.15:
            return "healing", value
        if 0.44 <= fill <= 0.65 and lower > upper + 0.17:
            return "damage", value
    return None, None


def _read_card_amount(region):
    """Cross-check thin digits that can merge when a mask is enlarged."""
    digits = "0123456789"
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    narrow = _recognize_mask(cv2.inRange(gray, 173, 255), digits, horizontal_scale=2)
    enlarged = cv2.resize(region, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    color = next((text for row in extract_all_text_boxes(enlarged)
                  if row["confidence"] >= 0.56 and (text := "".join(row["text"].split())).isdecimal()), "")
    if narrow.isdecimal() and narrow == color:
        return int(narrow)
    if narrow or color:
        original = _read_number(region, digits)
        if original.isdecimal() and original in {narrow, color}:
            return int(original)
    return None


def read_battle_statistics(frame, player):
    """Read the result card confirmed by the player's name."""
    if not player:
        return {}
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    for left, top in _result_card_layout(view):
        name = cv2.resize(view[top:top + 26, left + 4:left + 130], None, fx=2, fy=2)
        entries = extract_all_text_boxes(name)
        if not any(_player_key(row["text"]) == player and row["confidence"] >= 0.42 for row in entries):
            continue
        values = {}
        elimination_start = 30 if top == 320 else 34
        deaths_start = {314: 95, 320: 88}.get(top, 103)
        numbers_end = 60 if top == 320 else 66
        for field, x0, x1, y0, y1 in (
            ("eliminations", elimination_start, 54, 38, numbers_end), ("deaths", deaths_start, 122, 38, numbers_end),
        ):
            region = view[top + y0:top + y1, left + x0:left + x1]
            number = _read_number(region, "0123456789")
            if not number.isdecimal():
                white = cv2.inRange(region, (165, 165, 165), (255, 255, 255))
                x, y, width, height = cv2.boundingRect(white)
                if 3 <= width <= 30 and 8 <= height <= 18:
                    number = _recognize_mask(white[y:y + height, x:x + width], "0123456789", dark_text=True)
            if number.isdecimal():
                values[field] = int(number)
        field, region = _card_main_stat(view, left, top)
        if field and (amount := _read_card_amount(region)) is not None:
            values[field] = amount
        return values
    return {}


def _read_trophy_road_gain(frame):
    hsv = cv2.cvtColor(frame[162:210, 784:897], cv2.COLOR_RGB2HSV)
    icon = cv2.inRange(hsv[19:, :39], (11, 112, 125), (43, 255, 255))
    if icon.mean() < 0.29 * 255:
        return None
    digits = cv2.inRange(hsv[:23, 48:], (36, 115, 145), (85, 255, 255))
    x, y, width, height = cv2.boundingRect(digits)
    value = None
    if 12 <= width <= 39 and 8 <= height <= 15:
        value = _parse_signed(_recognize_mask(digits[y:y + height, x:x + width], "+0123456789"))
    if value is None:
        # Keep the gap around the plus sign and isolate the brighter reward text from the animated badge.
        digits = cv2.inRange(hsv[3:21, 61:102], (32, 90, 175), (85, 255, 255))
        if cv2.countNonZero(digits) >= 48:
            value = _parse_signed(_recognize_mask(digits, "+0123456789"))
    return value if value is not None and 0 < value <= 45 else None


def read_trophy_result(frame, result):
    """Read the brawler's milestone bar and the signed rewards on the USB result screen."""
    try:
        if frame.shape[:2] != (456, 960):
            frame = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
        total = _read_trophy_bar_total(frame)
        delta_region = frame[74:100, 102:141]
        base = delta = _parse_signed(_read_number(delta_region, "+-0123456789"))
        lost = result in {"defeat", "4th", "trio_showdown_3"}
        streak_banner = cv2.cvtColor(frame[64:94, 181:308], cv2.COLOR_RGB2HSV)
        yellow = cv2.inRange(streak_banner, (18, 130, 130), (43, 255, 255))
        if delta is not None and delta >= 0 and cv2.countNonZero(yellow) > yellow.size * 0.36:
            streak_bonus = _parse_signed(_read_number(frame[65:100, 332:365], "+0123456789"))
            delta = delta + streak_bonus if streak_bonus is not None else None
        if result in {"victory", "1st", "trio_showdown_0"}:
            road = _read_trophy_road_gain(frame)
            # The account road includes the bonus even when the streak ribbon is still animating.
            if road is not None and (base is None or base <= road <= base + 15):
                delta = max(delta or 0, road)
        if lost:
            delta = _read_loss_delta(frame, delta)
        if delta is not None and (lost and delta > 0
                                  or result in {"victory", "1st", "trio_showdown_0"} and delta < 0):
            delta = None
        return TrophyReading(total, delta) if total is not None or delta is not None else None
    except (cv2.error, OSError, RuntimeError):
        return None
