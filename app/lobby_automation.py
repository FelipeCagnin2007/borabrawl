from difflib import SequenceMatcher
from collections import deque
import json
from pathlib import Path
import re
import threading
import time
from concurrent.futures import Future, TimeoutError as OCRWaitTimeout

import cv2
import numpy as np

from event_gift import EVENT_GIFT_ATTEMPTS, open_event_gift
from phone_skins import BOOTSTRAP, identify_card, skin_cache
from state_finder import (
    PHONE_CONNECTION_STATES,
    get_resource_reward_button,
    get_star_drop_type,
    get_state,
    get_starr_nova_hub_back_button_center,
    get_trophy_milestone_button,
    is_in_brawl_pass,
    is_in_brawler_selection,
    is_in_lobby,
    is_in_star_road,
    is_starr_nova_hub_screen,
)
from utils import (
    extract_text_and_positions,
    extract_all_text_boxes,
    extract_text_strings,
    count_hsv_pixels,
    load_toml_as_dict,
    load_brawlers_info,
    normalize_brawler_name,
    resolve_brawler_name_alias,
    resolve_project_path,
)

debug = load_toml_as_dict("cfg/general_config.toml")['super_debug'] == "yes"
gray_pixels_treshold = load_toml_as_dict("./cfg/bot_config.toml")['idle_pixels_minimum']
GRID_OCR_MIN_CONFIDENCE = 0.2
IDLE_RELOAD_REF_X = 960
IDLE_RELOAD_REF_Y = 620
IDLE_RESTART_STRIKES = 3
IDLE_ACTION_COOLDOWN_SECONDS = 2.0
PHONE_SELECTION_TIMEOUT = 30
PHONE_CARD_CONFIRM_SECONDS = 6
PHONE_LOBBY_TAP_SECONDS = 0.055
PHONE_LOCALIZED_SEARCH_NAMES = {"surge": ("Wattson",)}


class RosterReadError(RuntimeError):
    pass


class InventoryLobbyUnavailable(RuntimeError):
    pass


def unlocked_count(texts):
    for text in (" ".join(texts), *texts):
        match = re.search(r"brawlers?[^0-9]{0,12}(\d{1,3})\s*/\s*(\d{2,4})", text, re.IGNORECASE)
        if not match:
            continue
        count, total = match.groups()
        if len(total) == 4 and total.endswith("1"):
            total = total[:-1]  # OCR sometimes reads the closing parenthesis as a one.
        if 0 < int(count) <= int(total) <= 250:
            return int(count)
    return None


def has_owned_trophy_chip(frame, entry):
    """Recognize trophies or the purple prestige badge beside the nameplate."""
    return _owned_trophy_chip_at(frame, *_card_trophy_chip_center(frame, entry["box"]))


def _card_trophy_chip_center(frame, box):
    height, width = frame.shape[:2]
    x = box.get("top_right", box["center"])[0] - width * 0.146
    y = box["center"][1] + height * 0.022
    return x, y


def has_grid_prestige_badge(frame, x, y):
    height, width = frame.shape[:2]
    if not width * .015 < x < width * .985 or not height * .029 < y < height * .97:
        return False
    chip = frame[round(y - height * .020):round(y + height * .030),
                 round(x - width * .013):round(x + width * .011)]
    if not chip.size:
        return False
    hsv = cv2.cvtColor(chip, cv2.COLOR_RGB2HSV)
    purple = cv2.inRange(hsv, (124, 140, 62), (156, 255, 185))
    level = cv2.inRange(hsv, (0, 0, 175), (179, 95, 255))
    return cv2.countNonZero(purple) >= purple.size * .43 and cv2.countNonZero(level) >= level.size * .04


def _owned_trophy_chip_at(frame, x, y):
    height, width = frame.shape[:2]
    crop = frame[max(0, round(y - height * 0.020)):round(y + height * 0.027),
                 max(0, round(x - width * 0.018)):round(x + width * 0.027)]
    if not crop.size:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    price_row = hsv[round(hsv.shape[0] * 0.30):]
    gem = cv2.inRange(price_row, (39, 118, 125), (83, 255, 255))
    if cv2.countNonZero(gem) >= gem.size * 0.055:
        return False
    orange = cv2.inRange(hsv, (7, 125, 140), (35, 255, 255))
    if cv2.countNonZero(orange) >= orange.size * 0.11:
        return True
    prestige = cv2.inRange(hsv, (124, 140, 62), (156, 255, 185))
    level = cv2.inRange(hsv, (0, 0, 175), (179, 95, 255))
    return cv2.countNonZero(prestige) >= prestige.size * 0.16 and cv2.countNonZero(level) >= level.size * 0.035


def looks_like_idle_disconnect_dialog(frame):
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    dialog_crop = frame[int(h * 0.32):int(h * 0.62), int(w * 0.24):int(w * 0.76)]
    if dialog_crop.size == 0:
        return False
    dialog_mean = float(dialog_crop.mean())
    dialog_std = float(dialog_crop.std())
    dialog_hsv = cv2.cvtColor(dialog_crop, cv2.COLOR_RGB2HSV)
    dialog_saturation = float(dialog_hsv[:, :, 1].mean())
    return dialog_mean <= 90 and dialog_std <= 75 and dialog_saturation <= 85


def looks_like_phone_reload_dialog(frame):
    height, width = frame.shape[:2]
    panel = frame[int(height * 0.62):int(height * 0.94), int(width * 0.28):int(width * 0.72)]
    gray = cv2.inRange(panel, (24, 24, 24), (62, 62, 62))
    if cv2.countNonZero(gray) < gray.size * 0.65:
        return False
    footer = frame[int(height * 0.84):int(height * 0.94), int(width * 0.38):int(width * 0.63)]
    try:
        return any("recarreg" in text or "reload" in text for text in extract_text_strings(footer))
    except (OSError, RuntimeError):
        return False


class LobbyAutomation:

    def __init__(self, window_controller, runtime_control=None):
        self.coords_cfg = load_toml_as_dict("./cfg/lobby_config.toml")
        self.window_controller = window_controller
        self.runtime_control = runtime_control
        self.known_brawler_names = self._load_known_brawler_names()
        if getattr(type(window_controller), "brawl_ball_vision", False):
            from brawl_ball_catalog import load_catalog

            self.known_brawler_names.update(self.normalize_ocr_name(profile.name) for profile in load_catalog().roster())
        self.phone_grid_vertical_scale = getattr(type(window_controller), "brawler_grid_vertical_scale", None)
        self._skin_cache = (skin_cache(resolve_project_path("data/brawler_skins.json"))
                            if self.phone_grid_vertical_scale else None)
        self.last_verified_skin = None
        self.last_verified_power = None
        self.last_verified_prestige = None
        self.inventory_player = ""
        self.inventory_prestige = set()
        self.selecting_brawler = False
        self.collab_lobby = None
        self.selection_progress = None
        self._selection_deadline = None
        self._selection_job = None
        self._grid_reads = deque(maxlen=6)
        self._idle_strikes = 0
        self._last_idle_action_at = 0.0

    def _interrupted(self):
        runtime = getattr(self, "runtime_control", None)
        deadline = getattr(self, "_selection_deadline", None)
        if deadline is not None and time.monotonic() >= deadline:
            return True
        return runtime is not None and (runtime.should_stop() or runtime.should_pause()
                                        or getattr(runtime, "finishing_for_battery", False) is True
                                        or getattr(self, "collab_lobby", None) is not None and runtime.stopping_at_lobby)

    def _selection_step(self, detail):
        progress = getattr(self, "selection_progress", None)
        if progress:
            progress(detail)

    def _read_selection(self, decode, image):
        deadline = getattr(self, "_selection_deadline", None)
        if deadline is None:
            return decode(image)
        if self._interrupted() or (self._selection_job is not None and not self._selection_job.done()):
            return []
        job = self._selection_job = Future()

        def recognize():
            if not job.set_running_or_notify_cancel():
                return
            try:
                job.set_result(decode(image))
            except Exception as error:
                job.set_exception(error)

        threading.Thread(target=recognize, name="brawler-ocr", daemon=True).start()
        while not self._interrupted():
            try:
                return job.result(timeout=0.20)
            except OCRWaitTimeout:
                if job.done():
                    return []
        job.cancel()
        return []

    def reset_idle_recovery(self):
        self._idle_strikes = 0
        self._last_idle_action_at = 0.0

    def _timing(self, key, default):
        section = getattr(self, "coords_cfg", {}).get("lobby_timing") or {}
        try:
            return float(section.get(key, default))
        except (TypeError, ValueError):
            return default

    def _read_state(self):
        try:
            screenshot = self.window_controller.screenshot()
            if screenshot is None:
                return None
            state = get_state(screenshot)
            if state in {None, "match", "shop"} and getattr(self, "collab_lobby", None) is not None:
                if self.collab_lobby(screenshot) is not None:
                    return "lobby"
            return state
        except Exception as e:
            if debug:
                print(f"Could not read state while opening brawler menu: {e}")
            return None

    def _screenshot_bgr(self, screenshot=None):
        if screenshot is None:
            screenshot = self.window_controller.screenshot()
        if screenshot is None:
            return None
        return cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)

    def _confirm_brawler_menu_open(self, screenshot=None):
        screenshot_bgr = self._screenshot_bgr(screenshot)
        if screenshot_bgr is None:
            return False
        if is_starr_nova_hub_screen(screenshot_bgr):
            return False
        return is_in_brawler_selection(screenshot_bgr)

    def _dismiss_starr_nova_hub_if_present(self, max_attempts=5):
        dismissed = False
        for _ in range(max_attempts):
            screenshot = self.window_controller.screenshot()
            if screenshot is None:
                break
            screenshot_bgr = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)
            if not is_starr_nova_hub_screen(screenshot_bgr):
                break
            back_center = get_starr_nova_hub_back_button_center(screenshot_bgr)
            print("Starr Nova hub open during brawler selection; backing out.")
            self.window_controller.keys_up(list("wasd"))
            if back_center is not None:
                self.window_controller.click(*back_center, delay=0.08)
            else:
                self.press_back()
            time.sleep(self._timing("starr_nova_dismiss_delay", 0.35))
            dismissed = True
        return dismissed

    def _brawlers_label_click_is_safe(self, x, y, screenshot):
        height, width = screenshot.shape[:2]
        if width <= 0 or height <= 0:
            return False
        if getattr(self, "phone_grid_vertical_scale", None):
            return width * 0.035 <= x <= width * 0.17 and height * 0.415 <= y <= height * 0.54
        if x > width * 0.22:
            return False
        y_on_1080 = y * (1080.0 / height)
        # Keep OCR clicks above the bottom-left Brawl Pass banner band.
        return 360.0 <= y_on_1080 <= 500.0

    def _is_pass_panel(self, screenshot_bgr):
        if screenshot_bgr is None:
            return False
        return is_in_brawl_pass(screenshot_bgr) or is_in_star_road(screenshot_bgr)

    def _back_out_of_lobby_panel(self):
        self.press_back()
        time.sleep(self._timing("back_panel_delay", 0.35))

    def _brawler_button_points(self):
        calibrated = getattr(type(self.window_controller), "lobby_brawler_button", None)
        if calibrated is not None:
            x, y = calibrated
            return ((x, y), (x, y - 24), (x, y + 24))
        cfg_x, cfg_y = tuple(self.coords_cfg.get("lobby", {}).get("brawler_btn", (110, 490)))
        if cfg_y < 400:
            cfg_x, cfg_y = cfg_x, 430
        return (
            (96, 430),
            (112, 420),
            (122, 420),
            (132, 455),
            (100, 455),
            (98, 420),
            (76, 420),
            (cfg_x, cfg_y),
            (110, 490),
            (128, 500),
        )

    def _ensure_lobby_before_brawler_click(self, max_attempts=4):
        for _ in range(max_attempts):
            if self._interrupted():
                return False
            state = self._read_state()
            screenshot = self.window_controller.screenshot()
            if state == "phone_dialog" and getattr(self, "collab_lobby", None) is not None:
                return False
            if self._dismiss_phone_dialog(screenshot):
                continue
            if state in (None, "lobby"):
                return True
            if state == "brawler_selection" or self._confirm_brawler_menu_open(screenshot):
                return True
            if state == "shop" and self.is_probably_brawler_selection_screen(screenshot):
                return True
            self._back_out_of_lobby_panel()
        return self._read_state() in (None, "lobby")

    def _try_open_brawler_via_ocr(self):
        if not self.click_visible_brawler_menu_button():
            return False
        time.sleep(self._timing("menu_open_delay", 0.35))
        self._dismiss_starr_nova_hub_if_present()
        state = self._read_state()
        if state == "brawler_selection" or self._confirm_brawler_menu_open():
            return True
        if state == "shop" and self.is_probably_brawler_selection_screen():
            return True
        if state == "shop":
            self._back_out_of_lobby_panel()
        return False

    def open_brawler_selection(self, attempts=None):
        if self._interrupted():
            return False
        wr = self.window_controller.width_ratio
        hr = self.window_controller.height_ratio
        brawler_button_points = self._brawler_button_points()
        if attempts is None:
            attempts = len(brawler_button_points)
        menu_retry_delay = self._timing("menu_retry_delay", 0.35)
        calibrated = getattr(type(self.window_controller), "lobby_brawler_button", None)

        if calibrated is not None and self._prestige_picker():
            image = self.window_controller.screenshot()
            if self._prestige_grid_visible(image):
                return True
            if image is not None and is_in_lobby(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                x, y = brawler_button_points[0]
                if self.window_controller.click(int(x * wr), int(y * hr), delay=PHONE_LOBBY_TAP_SECONDS):
                    deadline = time.monotonic() + .85
                    while time.monotonic() < deadline and not self._interrupted():
                        if self._prestige_grid_visible(self.window_controller.screenshot()):
                            return True
                        time.sleep(.04)

        self._dismiss_starr_nova_hub_if_present()

        state = self._read_state()
        if state == "brawler_selection" or self._confirm_brawler_menu_open():
            return True
        if state != "lobby" and (state == "shop" or calibrated is not None) and self.is_probably_brawler_selection_screen():
            return True
        if state == "shop":
            self._back_out_of_lobby_panel()
            state = self._read_state()

        if calibrated is None and state in (None, "lobby") and self._try_open_brawler_via_ocr():
            return True

        for attempt in range(attempts):
            if self._interrupted():
                return False
            if not self._ensure_lobby_before_brawler_click():
                continue
            if calibrated is not None:
                lobby_view = self._screenshot_bgr()
                if lobby_view is not None and not is_in_lobby(lobby_view) and self.is_probably_brawler_selection_screen():
                    return True

            x, y = brawler_button_points[min(attempt, len(brawler_button_points) - 1)]
            click_x = int(x * wr)
            click_y = int(y * hr)
            if calibrated is not None:
                self.window_controller.click(click_x, click_y, delay=PHONE_LOBBY_TAP_SECONDS)
            else:
                self.window_controller.click(click_x, click_y)
            time.sleep(menu_retry_delay)

            state = self._read_state()
            screenshot = self.window_controller.screenshot()
            if calibrated is not None and state != "brawler_selection":
                for _ in range(3):
                    if self.is_probably_brawler_selection_screen(screenshot):
                        return True
                    if self._interrupted():
                        return False
                    time.sleep(0.18)
                    screenshot = self.window_controller.screenshot()
                state = self._read_state()
            screenshot_bgr = self._screenshot_bgr(screenshot)
            nova_hub = screenshot_bgr is not None and is_starr_nova_hub_screen(screenshot_bgr)
            brawler_open = self._confirm_brawler_menu_open(screenshot)
            if nova_hub:
                self._dismiss_starr_nova_hub_if_present()
                continue
            if brawler_open or state == "brawler_selection":
                return True
            if (state == "shop" or calibrated is not None) and self.is_probably_brawler_selection_screen(screenshot):
                return True
            if state == "shop":
                time.sleep(self._timing("menu_open_delay", 0.35))
                if self._confirm_brawler_menu_open():
                    return True
                if self.is_probably_brawler_selection_screen():
                    return True
                panel_kind = "pass" if self._is_pass_panel(screenshot_bgr) else "shop"
                print(
                    f"Brawler menu click opened lobby {panel_kind} panel; "
                    "backing out and retrying Brawlers."
                )
                self._back_out_of_lobby_panel()
                if calibrated is not None and self._read_state() == "lobby" and self._try_open_brawler_via_ocr():
                    return True
                continue
            if state is None:
                continue

        if not self._interrupted() and self._read_state() in (None, "lobby") and self._try_open_brawler_via_ocr():
            return True

        return False

    @staticmethod
    def _load_known_brawler_names():
        try:
            names = {
                LobbyAutomation.normalize_ocr_name(name)
                for name in load_brawlers_info().keys()
                if name
            }
            from utils import load_brawler_name_aliases

            load_brawler_name_aliases()
            try:
                raw_aliases = json.loads(
                    Path(resolve_project_path("cfg/names.json")).read_text(encoding="utf-8")
                )
            except Exception:
                raw_aliases = {}
            for canonical, aliases in raw_aliases.items():
                if canonical:
                    names.add(LobbyAutomation.normalize_ocr_name(canonical))
                if isinstance(aliases, list):
                    for alias in aliases:
                        if alias:
                            names.add(LobbyAutomation.normalize_ocr_name(alias))
            return names
        except Exception:
            return set()

    def is_probably_brawler_selection_screen(self, screenshot=None):
        try:
            if screenshot is None:
                screenshot = self.window_controller.screenshot()
            if screenshot is None:
                return False
            if getattr(self, "phone_grid_vertical_scale", None):
                if self._read_grid_count(screenshot) is not None:
                    return True
                controls = " ".join(self._read_phone_text_region(screenshot, (0.40, 0.015, 0.875, 0.09)))
                if not any(word in controls for word in ("procurar", "search", "raridade", "rarity")):
                    return False
                heading = " ".join(self._read_phone_text_region(screenshot, (0.015, 0.09, 0.94, 0.162)))
                return "brawler" in heading
            results = extract_text_and_positions(screenshot)
        except Exception:
            return False

        known_names = getattr(self, "known_brawler_names", None)
        if known_names is None:
            known_names = self._load_known_brawler_names()
            self.known_brawler_names = known_names

        normalized_texts = {
            self.resolve_ocr_typos(self.normalize_ocr_name(text))
            for text in results.keys()
        }
        known_hits = len(normalized_texts & known_names)
        selection_words = {
            "brawlers",
            "brawler",
            "sortby",
            "leasttrophies",
            "mosttrophies",
            "trophies",
            "locked",
            "upgrade",
        }
        selection_word_hits = len(normalized_texts & selection_words)

        # Brawl Pass/shop panels can also be classified as "shop", but the
        # brawler selector exposes a grid/list of real brawler names. Trust OCR
        # only when it sees enough of that grid, so a single offer name does not
        # bypass the retry/back-out recovery.
        return known_hits >= 2 or (known_hits >= 1 and selection_word_hits >= 1)

    def click_visible_brawler_menu_button(self):
        try:
            screenshot = self.window_controller.screenshot()
            if screenshot is None:
                return False
            results = extract_text_and_positions(screenshot)
        except Exception:
            return False

        for text, box in results.items():
            normalized = self.normalize_ocr_name(text)
            if normalized not in {"brawlers", "brawler"}:
                continue
            center = box.get("center")
            if not center:
                continue
            x, y = center
            if x > screenshot.shape[1] * 0.35:
                continue
            if not self._brawlers_label_click_is_safe(x, y, screenshot):
                continue
            self.window_controller.click(int(x), int(y))
            return True
        return False

    def check_for_idle(self, frame):
        general_config = load_toml_as_dict("cfg/general_config.toml")
        bot_config = load_toml_as_dict("./cfg/bot_config.toml")
        debug_enabled = str(general_config.get("super_debug", "no")).lower() in ("yes", "true", "1")
        gray_pixels_threshold = float(
            bot_config.get("idle_pixels_minimum", gray_pixels_treshold) or gray_pixels_treshold
        )
        wr = self.window_controller.width_ratio or 1.0
        hr = self.window_controller.height_ratio or 1.0
        x_start, x_end = int(700 * wr), int(1220 * wr)
        y_start, y_end = int(470 * hr), int(620 * hr)
        gray_pixels = count_hsv_pixels(frame[y_start:y_end, x_start:x_end], (0, 0, 18), (10, 20, 100))
        phone_button = getattr(type(self.window_controller), "idle_reload_button", None)
        if phone_button is None:
            dialog_shape_match = looks_like_idle_disconnect_dialog(frame)
            dialog_detected = dialog_shape_match or gray_pixels > gray_pixels_threshold
        else:
            dialog_shape_match = dialog_detected = looks_like_phone_reload_dialog(frame)
        if debug_enabled:
            print(
                f"idle check: gray_pixels={gray_pixels} threshold={gray_pixels_threshold} "
                f"dialog={dialog_shape_match}"
            )
        if not dialog_detected:
            self._idle_strikes = 0
            return None

        now = time.time()
        if now - self._last_idle_action_at < IDLE_ACTION_COOLDOWN_SECONDS:
            return None

        self._idle_strikes += 1
        self._last_idle_action_at = now
        if self._idle_strikes >= IDLE_RESTART_STRIKES:
            print(
                f"Idle disconnect still present after {self._idle_strikes} attempts; "
                "restarting Brawl Stars."
            )
            return "restart"

        print("Idle disconnect detected; pressing Reload.")
        self.window_controller.keys_up(list("wasd"))
        x, y = phone_button or (IDLE_RELOAD_REF_X, IDLE_RELOAD_REF_Y)
        self.window_controller.click(int(x * wr), int(y * hr))
        return "clicked"

    @staticmethod
    def _select_button_words():
        return {"select", "selegt", "selec", "selct", "selert", "selecionar"}

    def _read_phone_text_region(self, screenshot, bounds):
        height, width = screenshot.shape[:2]
        left, top, right, bottom = bounds
        crop = screenshot[int(top * height):int(bottom * height), int(left * width):int(right * width)]
        grayscale = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        fitted = cv2.resize(grayscale, None, fx=1, fy=self.phone_grid_vertical_scale)
        return self._read_selection(extract_text_strings, fitted)

    def _read_grid_count(self, image):
        height = image.shape[0]
        header = image[round(height * 0.095):round(height * 0.168), :]
        fitted = cv2.resize(cv2.cvtColor(header, cv2.COLOR_RGB2GRAY), None, fx=1.7, fy=1.4)
        return unlocked_count(self._read_selection(extract_text_strings, fitted))

    def _grid_region_bounds(self, full_h, full_w):
        if getattr(self, "phone_grid_vertical_scale", None):
            return int(full_w * 0.008), int(full_h * 0.15), int(full_w * 0.995), int(full_h * 0.96)
        # Brawler cards start around x=420 on a 1920-wide reference screen.
        return (
            int(full_w * 0.17),
            int(full_h * 0.12),
            int(full_w * 0.995),
            int(full_h * 0.92),
        )

    def _map_ocr_box_to_full_screen(self, box, ocr_scale, x0, y0, vertical_scale=None):
        vertical_scale = vertical_scale or ocr_scale
        mapped = {}
        for corner in ("top_left", "top_right", "bottom_left", "bottom_right"):
            if corner in box:
                px, py = box[corner]
                mapped[corner] = (px / ocr_scale + x0, py / vertical_scale + y0)
        cx, cy = box["center"]
        mapped["center"] = (cx / ocr_scale + x0, cy / vertical_scale + y0)
        return mapped

    def _run_easyocr_on_brawler_grid(self, screenshot_full, ocr_scale, *, include_left=False, bounds=None):
        full_h, full_w = screenshot_full.shape[:2]
        x0, y0, x1, y1 = bounds or self._grid_region_bounds(full_h, full_w)
        vertical_scale = getattr(self, "phone_grid_vertical_scale", None)
        if vertical_scale and not include_left:
            x0 = int(full_w * 0.454)
        crop = screenshot_full[y0:y1, x0:x1]
        grid_reads = getattr(self, "_grid_reads", None)
        thumbnail = None
        if vertical_scale:
            crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            ocr_scale = max(1.15, ocr_scale)
            if grid_reads is not None:
                thumbnail = cv2.resize(crop, (120, 52), interpolation=cv2.INTER_AREA)
                for cached_at, cached_bounds, previous, pixels, labels, entries in reversed(grid_reads):
                    if ((cached_bounds == (x0, y0, x1, y1, ocr_scale) and previous.shape == screenshot_full.shape)
                            and time.monotonic() - cached_at < 150
                            and cv2.absdiff(pixels, thumbnail).mean() <= 2
                            and all(self._phone_grid_label_still_in_place(previous, screenshot_full, label)
                                    for label in labels)):
                        return entries
        vertical_scale = ocr_scale * (vertical_scale or 1)
        scaled = cv2.resize(
            crop,
            (max(1, int(crop.shape[1] * ocr_scale)), max(1, int(crop.shape[0] * vertical_scale))),
            interpolation=cv2.INTER_CUBIC if ocr_scale > 1.0 else cv2.INTER_AREA,
        )
        entries = []
        for item in self._read_selection(extract_all_text_boxes, scaled):
            entries.append({
                "text": item["text"],
                "confidence": item["confidence"],
                "box": self._map_ocr_box_to_full_screen(item["box"], ocr_scale, x0, y0, vertical_scale),
            })
        if thumbnail is not None:
            labels = [item["box"] for item in entries if item["confidence"] >= GRID_OCR_MIN_CONFIDENCE
                      and self._normalize_grid_label(item["text"]) in self.known_brawler_names]
            if len(labels) >= 3:
                grid_reads.append((time.monotonic(), (x0, y0, x1, y1, ocr_scale),
                                   screenshot_full, thumbnail, labels, entries))
        return entries

    def _is_probable_grid_label(self, text_box, full_h, full_w):
        cx, cy = text_box["center"]
        gx0, gy0, gx1, gy1 = self._grid_region_bounds(full_h, full_w)
        return gx0 <= cx <= gx1 and gy0 <= cy <= gy1

    @staticmethod
    def _ocr_digit_fixes():
        return str.maketrans({
            "0": "o",
            "1": "l",
            "8": "b",
            "5": "s",
            "|": "l",
        })

    def _normalize_grid_label(self, raw_text):
        normalized = self.resolve_ocr_typos(self.normalize_ocr_name(raw_text))
        normalized = self._ocr_name_from_brawler_ref(normalized)
        if len(normalized) <= 8:
            fixed = normalized.translate(self._ocr_digit_fixes())
            fixed = self.resolve_ocr_typos(fixed)
            fixed = self._ocr_name_from_brawler_ref(fixed)
            if fixed in self.known_brawler_names:
                return fixed
        return normalized

    def _detected_name_closer_to_other_brawler(self, detected_name, target_name):
        known = getattr(self, "known_brawler_names", None)
        if not known:
            return False
        target_norm = normalize_brawler_name(target_name)
        target_score = self.name_match_score(detected_name, target_name)
        for known_name in known:
            if known_name == target_name:
                continue
            if normalize_brawler_name(known_name) == target_norm:
                continue
            if self.name_match_score(detected_name, known_name) > target_score + 0.08:
                return True
        return False

    def _is_confident_grid_name_match(self, detected_name, target_name):
        if not self.names_match(detected_name, target_name):
            return False
        return not self._detected_name_closer_to_other_brawler(detected_name, target_name)

    @staticmethod
    def _grid_page_signature(entries):
        labels = [str(entry.get("text", "")).strip().lower() for entry in entries if entry.get("text")]
        return tuple(sorted(labels[:24]))

    @staticmethod
    def _is_brawler_grid_end(ocr_labels):
        blob = LobbyAutomation.normalize_ocr_name(" ".join(ocr_labels))
        return "comingsoon" in blob or "brawlerscoming" in blob

    def _collect_easyocr_grid_matches(self, screenshot_full, target_key, ocr_scale, debug_enabled=False, entries=None):
        if entries is None:
            entries = self._run_easyocr_on_brawler_grid(screenshot_full, ocr_scale)
        if debug_enabled:
            print(
                "EasyOCR grid texts:",
                [f"{entry['text']} ({entry['confidence']:.2f})" for entry in entries],
            )
        full_h, full_w = screenshot_full.shape[:2]
        matches = []
        for entry in entries:
            raw_text = str(entry.get("text", "")).strip()
            if not raw_text:
                continue
            if float(entry.get("confidence", 0) or 0) < GRID_OCR_MIN_CONFIDENCE:
                continue
            detected_name = self._normalize_grid_label(raw_text)
            if not detected_name:
                continue
            if not self._is_confident_grid_name_match(detected_name, target_key):
                continue
            if not self._is_probable_grid_label(entry["box"], full_h, full_w):
                continue
            score = self.name_match_score(detected_name, target_key) + min(entry["confidence"], 0.99) * 0.05
            matches.append((score, detected_name, entry["box"], entry["text"]))

        if not matches and len(target_key) <= 6:
            for entry in entries:
                raw_text = str(entry.get("text", "")).strip()
                if not raw_text:
                    continue
                if float(entry.get("confidence", 0) or 0) < GRID_OCR_MIN_CONFIDENCE:
                    continue
                detected_name = self._normalize_grid_label(raw_text)
                if not detected_name:
                    continue
                if self.bounded_edit_distance(detected_name, target_key, 1) > 1:
                    continue
                if not self._is_probable_grid_label(entry["box"], full_h, full_w):
                    continue
                score = self.name_match_score(detected_name, target_key) + min(entry["confidence"], 0.99) * 0.05
                matches.append((score, detected_name, entry["box"], entry["text"]))

        matches.sort(key=lambda item: (-item[0], item[2]["center"][1], item[2]["center"][0]))
        return matches

    def _text_box_click_position(self, text_box, full_h, full_w, lift_factor=2.8):
        cx, cy = text_box["center"]
        click_x = int(cx)

        top_left = text_box.get("top_left")
        bottom_left = text_box.get("bottom_left")
        if top_left is not None and bottom_left is not None:
            top_right = text_box.get("top_right", top_left)
            bottom_right = text_box.get("bottom_right", bottom_left)
            tl_y = min(top_left[1], top_right[1])
            bl_y = max(bottom_left[1], bottom_right[1])
            label_h = max(bl_y - tl_y, full_h * 0.018)
            click_y = int(tl_y - label_h * lift_factor)
            click_y = max(int(full_h * 0.08), min(full_h - 1, click_y))
            return click_x, click_y

        click_y = int(cy - full_h * 0.09)
        click_y = max(0, min(full_h - 1, click_y))
        return click_x, click_y

    def _press_select_button(self):
        select_x, select_y = self.coords_cfg["lobby"]["select_btn"][0], self.coords_cfg["lobby"]["select_btn"][1]
        if getattr(self, "phone_grid_vertical_scale", None):
            return self.window_controller.click(select_x, select_y, delay=PHONE_LOBBY_TAP_SECONDS,
                                               already_include_ratio=False)
        return self.window_controller.click(select_x, select_y, already_include_ratio=False)

    @staticmethod
    def _phone_grid_label_still_in_place(before, after, text_box):
        corners = [text_box[key] for key in ("top_left", "top_right", "bottom_left", "bottom_right") if key in text_box]
        if len(corners) < 2:
            return False
        xs, ys = zip(*corners)
        height, width = before.shape[:2]
        x0, x1 = max(0, int(min(xs)) - 2), min(width, int(max(xs)) + 3)
        y0, y1 = max(0, int(min(ys)) - 2), min(height, int(max(ys)) + 3)
        if x1 - x0 < 8 or y1 - y0 < 7:
            return False
        # Animations can change unrelated portraits while the name stays in the same place.
        old_letters = cv2.cvtColor(before[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY) >= 190
        new_letters = cv2.cvtColor(after[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY) >= 190
        union = np.count_nonzero(old_letters | new_letters)
        return union >= 18 and np.count_nonzero(old_letters & new_letters) >= 0.82 * union

    def _wait_for_phone_detail(self, previous=None):
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline and not self._interrupted():
            screenshot = self.window_controller.screenshot()
            if screenshot is not None and screenshot is not previous and self._select_button_visible(screenshot):
                return screenshot
            time.sleep(0.06)
        return None

    def _verified_phone_detail(self, screenshot, target_key):
        self._selection_step("Confirmando o cartão")
        if self._verify_brawler_detail_card(screenshot, target_key):
            return screenshot
        if getattr(self, "_last_detail_texts", None) == []:
            # The yellow button can appear before the name finishes rendering.
            fresh = self._wait_for_phone_detail(previous=screenshot)
            if fresh is not None and self._verify_brawler_detail_card(fresh, target_key):
                return fresh
        return None

    def _select_verified_phone_card(self, screenshot, target_key):
        from phone_trophies import read_brawler_card_power_level

        if self._interrupted() or self._press_select_button() is False:
            return False
        power = self._read_selection(read_brawler_card_power_level, screenshot)
        self._selection_step("Confirmando a volta ao lobby")
        if not self._confirm_phone_lobby(target_key):
            return False
        self.last_verified_power = power if type(power) is int else None
        return True

    def _attempt_easyocr_pick(self, brawler, target_key, screenshot_full, matches, debug_enabled=False):
        full_h, full_w = screenshot_full.shape[:2]
        lift_factors = (2.8, 3.5, 2.2, 4.0)
        phone_layout = bool(getattr(self, "phone_grid_vertical_scale", None))
        grid = (slice(round(full_h * 0.17), round(full_h * 0.84), 3),
                slice(round(full_w * 0.22), round(full_w * 0.91), 3))
        opened_detail = False

        for _, detected_name, text_box, raw_text in matches[:3]:
            for lift_factor in lift_factors:
                if self._interrupted():
                    return False
                if opened_detail:
                    self.press_back()
                    time.sleep(self._timing("detail_back_delay", 0.25))
                    opened_detail = False
                if phone_layout:
                    refreshed = self.window_controller.screenshot()
                    if refreshed is None or refreshed.shape != screenshot_full.shape:
                        return False
                    if (cv2.absdiff(refreshed[grid], screenshot_full[grid]).mean() > 8
                            and not self._phone_grid_label_still_in_place(screenshot_full, refreshed, text_box)):
                        return False

                click_x, click_y = self._text_box_click_position(
                    text_box,
                    full_h,
                    full_w,
                    lift_factor=lift_factor,
                )
                if phone_layout:
                    click_x = max(round(full_w * 0.025), click_x - round(full_w * 0.043))
                    if self.window_controller.click(click_x, click_y, delay=PHONE_LOBBY_TAP_SECONDS) is False:
                        continue
                else:
                    self.window_controller.click(click_x, click_y)
                print(
                    f"EasyOCR found {raw_text!r} for {brawler}; "
                    f"clicking ({click_x}, {click_y}), lift={lift_factor}"
                )
                if phone_layout:
                    verify_screenshot = self._wait_for_phone_detail(previous=refreshed)
                    verify_state = None
                    card_is_open = verify_screenshot is not None
                else:
                    time.sleep(self._timing("pick_tap_delay", 0.35))
                    verify_screenshot = self.window_controller.screenshot()
                    verify_state = get_state(verify_screenshot)
                    card_is_open = verify_state in ("brawler_selection", "shop")
                    if not card_is_open:
                        card_is_open = self._select_button_visible(verify_screenshot)
                        if card_is_open and debug_enabled:
                            print(f"Brawler card detected by EasyOCR SELECT text (state was {verify_state}).")
                if not card_is_open:
                    if debug_enabled:
                        print(f"Brawler card did not open after tap (state={verify_state}).")
                    continue

                opened_detail = True
                if phone_layout:
                    verified = self._verified_phone_detail(verify_screenshot, target_key)
                    if verified is not None:
                        if not self._select_verified_phone_card(verified, target_key):
                            return False
                        if getattr(getattr(self, "runtime_control", None), "prestige", None) is not None and (
                                has_grid_prestige_badge(refreshed, *_card_trophy_chip_center(refreshed, text_box))):
                            self.last_verified_prestige = self.last_verified_prestige or 1
                        print(f"Selected brawler {brawler}")
                        return True
                else:
                    self._selection_step("Confirmando o cartão")
                    if self._verify_brawler_detail_card(verify_screenshot, target_key):
                        if self._interrupted():
                            return False
                        self._press_select_button()
                        time.sleep(self._timing("pick_verify_delay", 0.35))
                        print(f"Selected brawler {brawler}")
                        return True

                card_texts = getattr(self, "_last_detail_texts", ())
                print(
                    f"EasyOCR detail texts {card_texts} did not confirm '{brawler}' "
                    f"(matched label {detected_name!r})."
                )

        if opened_detail:
            self.press_back()
            time.sleep(self._timing("detail_back_delay", 0.25))
        return False

    def _select_button_visible(self, screenshot):
        full_h, full_w = screenshot.shape[:2]
        if getattr(self, "phone_grid_vertical_scale", None):
            button = screenshot[int(full_h * 0.86):int(full_h * 0.965), int(full_w * 0.068):int(full_w * 0.263)]
            hsv = cv2.cvtColor(button, cv2.COLOR_RGB2HSV)
            yellow = cv2.inRange(hsv, (18, 85, 125), (39, 255, 255))
            if cv2.countNonZero(yellow) <= yellow.size * 0.42:
                return False
            if getattr(self, "collab_lobby", None) is None:
                return True
            words = self._read_selection(extract_text_strings, cv2.resize(button, None, fx=2, fy=2))
            return any(self.normalize_ocr_name(word) in self._select_button_words() for word in words)
        bottom = screenshot[int(full_h * 0.82):, :]
        try:
            texts = extract_text_strings(bottom)
        except Exception:
            return False
        select_words = self._select_button_words()
        return any(self.normalize_ocr_name(text) in select_words for text in texts)

    def _detail_card_texts(self, screenshot):
        if getattr(self, "phone_grid_vertical_scale", None):
            return self._read_phone_text_region(screenshot, (0.06, 0.12, 0.36, 0.34))
        full_h, full_w = screenshot.shape[:2]
        detail_regions = (
            (0.04, 0.38, 0.0, 0.72),
            (0.10, 0.62, 0.0, 0.52),
            (0.0, 0.25, 0.0, 1.0),
        )
        texts = []
        for y0, y1, x0, x1 in detail_regions:
            crop = screenshot[
                int(full_h * y0):int(full_h * y1),
                int(full_w * x0):int(full_w * x1),
            ]
            try:
                texts.extend(extract_text_strings(crop))
            except Exception:
                continue
        return texts

    def _verify_brawler_detail_card(self, screenshot, target_key):
        texts = self._last_detail_texts = self._detail_card_texts(screenshot)
        if getattr(self, "phone_grid_vertical_scale", None):
            cache = getattr(self, "_skin_cache", None)
            verified, skin = identify_card(texts, target_key, self.known_brawler_names,
                                           cache.aliases if cache else BOOTSTRAP, self._normalize_grid_label)
            if verified:
                self.last_verified_skin = skin
            return verified
        for text in texts:
            normalized = self.resolve_ocr_typos(self.normalize_ocr_name(text))
            if self.names_match(normalized, target_key):
                return True

        if not self._select_button_visible(screenshot):
            return False

        for text in texts:
            normalized = self.resolve_ocr_typos(self.normalize_ocr_name(text))
            if normalized in self.known_brawler_names and not self.names_match(normalized, target_key):
                return False

        return True

    def _confirm_phone_lobby(self, target_key):
        started = time.monotonic()
        deadline = started + 5
        tried_again = False
        stable_frames = 0
        last_id = self.window_controller.get_latest_frame_id()
        while time.monotonic() < deadline and not self._interrupted():
            frame = self.window_controller.capture_frame()
            if frame.number == last_id:
                time.sleep(0.05)
                continue
            last_id = frame.number
            if self._selection_lobby_visible(frame.game):
                stable_frames += 1
                if stable_frames >= 2:
                    return True
            else:
                stable_frames = 0
                if not tried_again and time.monotonic() >= started + .45 and self._select_button_visible(frame.game):
                    tried_again = True
                    if self._verify_brawler_detail_card(frame.game, target_key) and not self._interrupted():
                        # The same coordinates open Brawl Pass once the lobby appears.
                        current = self.window_controller.capture_frame().game
                        if self._select_button_visible(current) and not self._selection_lobby_visible(current):
                            self._press_select_button()
            time.sleep(0.07)
        return False

    def _selection_lobby_visible(self, image):
        if getattr(self, "collab_lobby", None) is not None:
            return self.collab_lobby(image) is not None
        return is_in_lobby(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    def _dismiss_open_detail_card(self):
        screenshot = self.window_controller.screenshot()
        if screenshot is None:
            return False
        if self._select_button_visible(screenshot):
            self.press_back()
            time.sleep(self._timing("detail_back_delay", 0.25))
            return True
        return False

    def _wait_for_grid_settle(self, stable_frames=1, delay=None, diff_threshold=6.5, timeout=None):
        started = time.monotonic()
        learning = getattr(getattr(self, "runtime_control", None), "lobby_learning", None)
        if delay is None:
            delay = self._timing("grid_settle_delay", 0.06)
        if timeout is None:
            timeout = self._timing("grid_settle_timeout", 0.45)
            if learning is not None:
                timeout = learning.wait("grid_settled", timeout, minimum=.21)
        previous = None
        previous_frame = None
        stable = 0
        phone_grid = bool(getattr(self, "phone_grid_vertical_scale", None))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._interrupted():
            frame = self.window_controller.screenshot()
            if frame is None or phone_grid and frame is previous_frame:
                time.sleep(delay)
                continue
            previous_frame = frame
            crop = frame[int(frame.shape[0] * 0.16):int(frame.shape[0] * 0.92)]
            if phone_grid:
                crop = crop[::4, ::4]
            crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            if previous is not None:
                diff = float(np.mean(cv2.absdiff(previous, crop)))
                if diff <= diff_threshold:
                    stable += 1
                    if stable >= stable_frames:
                        if learning is not None:
                            learning.record("grid_settled", started, True)
                        return
                else:
                    stable = 0
            previous = crop
            time.sleep(delay)
        if learning is not None and not self._interrupted():
            learning.record("grid_settled", started, False)

    def _scroll_brawler_grid(self, wr, hr, direction="down"):
        scroll_x = int(getattr(type(self.window_controller), "brawler_grid_scroll_x", 320) * wr)
        if getattr(self, "phone_grid_vertical_scale", None):
            height, width = self.window_controller.screenshot().shape[:2]
            # Leave one complete column in view between inventory pages. Partially
            # visible tiles can lose the trophy chip or the name at either edge.
            left = round(width * 0.60)
            right = round(width * 0.83)
            start, end = (left, right) if direction == "up" else (right, left)
            self.window_controller.swipe(start, round(height * 0.69), end, round(height * 0.69), duration=0.38)
            self._wait_for_grid_settle(stable_frames=2)
            return
        if direction == "up":
            start_y = int(570 * hr)
            end_y = int(790 * hr)
        else:
            start_y = int(790 * hr)
            end_y = int(570 * hr)
        swipe_duration = self._timing("scroll_swipe_duration", 0.22)
        self.window_controller.swipe(
            scroll_x, start_y, scroll_x, end_y, duration=swipe_duration
        )
        self._wait_for_grid_settle()

    def _apply_brawler_sort(self, mode="lowest"):
        wr = self.window_controller.width_ratio
        hr = self.window_controller.height_ratio
        sort_y = 426 if str(mode).lower() == "lowest" else 368
        self.window_controller.click(int(1210 * wr), int(45 * hr))
        time.sleep(self._timing("sort_open_delay", 0.25))
        self.window_controller.click(int(1210 * wr), int(sort_y * hr))
        time.sleep(self._timing("sort_apply_delay", 0.35))

    def _select_brawler_on_open_grid(self, brawler, *, max_scrolls=None, sort_applied=False):
        if max_scrolls is None:
            max_scrolls = int(self._timing("default_max_scrolls", 90))
        general_config = load_toml_as_dict("cfg/general_config.toml")
        debug_enabled = str(general_config.get("super_debug", "no")).lower() in ("yes", "true", "1")
        try:
            ocr_scale = float(general_config.get("ocr_scale_down_factor", 0.65))
        except (TypeError, ValueError):
            ocr_scale = 0.65
        ocr_scale = max(0.35, min(1.0, ocr_scale))
        target_key = self._brawler_target_key(brawler)
        phone_layout = bool(getattr(self, "phone_grid_vertical_scale", None))
        grid_ocr_scale = max(ocr_scale, 0.75)
        if len(target_key) <= 5:
            grid_ocr_scale = max(grid_ocr_scale, 0.95)
        if phone_layout:
            grid_ocr_scale = max(grid_ocr_scale, 1.35)
        if sort_applied:
            max_scrolls = min(max_scrolls, int(self._timing("sorted_max_scrolls", 90)))

        same_screen_attempts = 0
        max_same_screen_attempts = 3
        scroll_direction = "down"
        previous_page_signature = None
        unchanged_pages = 0
        for scroll_index in range(max_scrolls):
            if self._interrupted():
                return False
            self._dismiss_open_detail_card()

            screenshot_full = self.window_controller.screenshot()
            if self._dismiss_phone_dialog(screenshot_full):
                continue
            if phone_layout and is_in_lobby(cv2.cvtColor(screenshot_full, cv2.COLOR_RGB2BGR)):
                if not self.open_brawler_selection():
                    return False
                continue
            self._selection_step("Identificando os brawlers da lista")
            entries = self._run_easyocr_on_brawler_grid(screenshot_full, grid_ocr_scale, include_left=phone_layout)
            matches = self._collect_easyocr_grid_matches(
                screenshot_full,
                target_key,
                grid_ocr_scale,
                debug_enabled=debug_enabled,
                entries=entries,
            )
            if not matches and phone_layout:
                readable_names = {
                    self._normalize_grid_label(entry["text"])
                    for entry in entries if entry["confidence"] >= GRID_OCR_MIN_CONFIDENCE
                } & self.known_brawler_names
                # Scroll a readable page when the requested name is off screen.
                if len(readable_names) < 2:
                    entries = self._run_easyocr_on_brawler_grid(screenshot_full, 1.75, include_left=True)
                    matches = self._collect_easyocr_grid_matches(
                        screenshot_full, target_key, 1.75, debug_enabled=debug_enabled, entries=entries,
                    )
            page_signature = self._grid_page_signature(entries)
            page_labels = [entry["text"] for entry in entries]

            if matches:
                scroll_reason = "pick_failed"
                search_deadline = self._selection_deadline
                if phone_layout and search_deadline is not None:
                    # Reserve enough time to verify the card when a slow search just finished.
                    self._selection_deadline = max(search_deadline, time.monotonic() + PHONE_CARD_CONFIRM_SECONDS)
                try:
                    selected = self._attempt_easyocr_pick(
                        brawler, target_key, screenshot_full, matches, debug_enabled=debug_enabled,
                    )
                finally:
                    self._selection_deadline = search_deadline
                if selected:
                    return True

                same_screen_attempts += 1
                if same_screen_attempts < max_same_screen_attempts:
                    print(
                        f"EasyOCR found {brawler} on screen; retrying pick "
                        f"({same_screen_attempts}/{max_same_screen_attempts}) before scrolling."
                    )
                    time.sleep(0.2)
                    continue

                print(
                    f"Could not pick {brawler} after {max_same_screen_attempts} EasyOCR attempts; scrolling."
                )
                same_screen_attempts = 0
            else:
                same_screen_attempts = 0
                scroll_reason = "no_matches"
                if debug_enabled:
                    print(f"EasyOCR did not find '{brawler}' on the current brawler grid page.")

            wr = self.window_controller.width_ratio
            hr = self.window_controller.height_ratio
            if page_signature == previous_page_signature:
                unchanged_pages += 1
            else:
                unchanged_pages = 0
            previous_page_signature = page_signature

            if self._is_brawler_grid_end(page_labels):
                if scroll_direction == "down":
                    scroll_direction = "up"
                    unchanged_pages = 0
                    previous_page_signature = None
                else:
                    break

            if unchanged_pages >= 2:
                if scroll_direction == "down":
                    scroll_direction = "up"
                    unchanged_pages = 0
                    previous_page_signature = None
                else:
                    break

            self._scroll_brawler_grid(wr, hr, direction=scroll_direction)

        print(
            f"WARNING: Brawler '{brawler}' was not found after {max_scrolls} scroll attempts. "
            "The bot will continue with the currently selected brawler."
        )
        return False

    @staticmethod
    def _phone_brawler_search_state(frame):
        if frame is None:
            return None
        height, width = frame.shape[:2]

        def area(left, top, right, bottom):
            crop = frame[round(top * height):round(bottom * height), round(left * width):round(right * width)]
            return cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)

        magnifier = area(.72, .018, .755, .079)
        white = cv2.inRange(magnifier, (0, 0, 178), (179, 75, 255))
        if cv2.countNonZero(white) < white.size * .18:
            return None
        clear_button = area(.842, .025, .877, .077)
        red = cv2.inRange(clear_button, (0, 155, 110), (13, 255, 255))
        red |= cv2.inRange(clear_button, (169, 155, 110), (179, 255, 255))
        filtered = cv2.countNonZero(red) >= red.size * .21
        keys = area(.08, .60, .88, .90)
        neutral = cv2.inRange(keys, (0, 0, 0), (179, 71, 139))
        keyboard = cv2.countNonZero(neutral) >= neutral.size * .58
        return keyboard, filtered

    def _prestige_picker(self):
        runtime = getattr(self, "runtime_control", None)
        return getattr(runtime, "prestige", None) is not None and bool(getattr(self, "phone_grid_vertical_scale", None))

    def _prestige_grid_visible(self, image):
        if self._phone_brawler_search_state(image) != (False, False):
            return False
        height, width = image.shape[:2]
        return sum(_owned_trophy_chip_at(image, x * width, y * height) for x, y in (
            (.206, .377), (.416, .377), (.206, .652), (.416, .652),
            (.47, .377), (.676, .377), (.47, .652), (.676, .652),
        )) >= 2

    def _wait_for_phone_search(self, keyboard, filtered, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._interrupted():
            frame = self.window_controller.screenshot()
            state = self._phone_brawler_search_state(frame)
            if state is not None and state[0] == keyboard and (filtered is None or state[1] == filtered):
                return frame
            time.sleep(.07)
        return None

    def _clear_phone_brawler_search(self):
        frame = self.window_controller.screenshot()
        state = self._phone_brawler_search_state(frame)
        if state is None:
            return False
        keyboard, filtered = state
        if keyboard:
            self.window_controller.android_back()
            frame = self._wait_for_phone_search(False, None, .8)
            if frame is None:
                return False
            _, filtered = self._phone_brawler_search_state(frame)
        if not filtered:
            return True
        height, width = frame.shape[:2]
        self.window_controller.click(round(.86 * width), round(.044 * height), delay=PHONE_LOBBY_TAP_SECONDS)
        return self._wait_for_phone_search(False, False, .8) is not None

    def _search_phone_brawler(self, brawler):
        controller = self.window_controller
        if not hasattr(type(controller), "submit_lobby_search") or self._interrupted():
            return False
        from brawl_ball_catalog import load_catalog

        target_key = self._brawler_target_key(brawler)
        profile = load_catalog().get(target_key)
        query = profile.name if profile else str(brawler).strip()
        # A paired name can use a localized conjunction, such as Larry e Lawrie.
        query = query.split(" & ", 1)[0]
        queries = (query, *PHONE_LOCALIZED_SEARCH_NAMES.get(target_key, ()))
        return any(self._search_phone_brawler_query(brawler, target_key, term) for term in queries)

    def _search_phone_brawler_query(self, brawler, target_key, query):
        if self._interrupted() or not self._clear_phone_brawler_search():
            return False
        controller = self.window_controller
        self._selection_step("Buscando pelo nome no jogo")
        height, width = controller.screenshot().shape[:2]
        controller.click(round(.79 * width), round(.048 * height), delay=PHONE_LOBBY_TAP_SECONDS)
        selected = False
        try:
            if self._wait_for_phone_search(True, False, 1.1) is None:
                return False
            native = getattr(type(controller), "submit_lobby_search_native", None) if self._prestige_picker() else None
            sent = native(controller, query) if native is not None else False
            frame = self._wait_for_phone_search(False, True, .65) if sent else None
            if frame is None:
                if sent and self._phone_brawler_search_state(controller.screenshot()) != (True, False):
                    return False
                submitted = (controller.submit_lobby_search(query, replace=True) if sent else
                             controller.submit_lobby_search(query))
                if submitted:
                    frame = self._wait_for_phone_search(False, True, 1.35)
            if frame is None:
                return False
            # The first filtered owned tile has a trophy chip at its lower left.
            # Verify the larger name on the detail card before selecting it.
            grid_deadline = time.monotonic() + .75
            while (not _owned_trophy_chip_at(frame, .206 * width, .377 * height)
                   and time.monotonic() < grid_deadline and not self._interrupted()):
                time.sleep(.07)
                updated = controller.screenshot()
                if self._phone_brawler_search_state(updated) == (False, True):
                    frame = updated
            if self._interrupted():
                return False
            if _owned_trophy_chip_at(frame, .206 * width, .377 * height):
                controller.click(round(.276 * width), round(.267 * height), delay=PHONE_LOBBY_TAP_SECONDS)
                card = self._wait_for_phone_detail(previous=frame)
                if card is not None:
                    verified = self._verified_phone_detail(card, target_key)
                    if verified is not None:
                        selected = self._select_verified_phone_card(verified, target_key)
                        if selected and getattr(getattr(self, "runtime_control", None), "prestige", None) is not None and (
                                has_grid_prestige_badge(frame, .206 * width, .377 * height)):
                            self.last_verified_prestige = self.last_verified_prestige or 1
                        return selected
                    self.press_back()
                    frame = self._wait_for_phone_search(False, True, .85)
                    if frame is None:
                        return False
            bounds = (round(.19 * width), round(.29 * height), round(.89 * width), round(.386 * height))
            entries = self._run_easyocr_on_brawler_grid(frame, 1.65, include_left=True, bounds=bounds)
            matches = self._collect_easyocr_grid_matches(frame, target_key, 1.65, entries=entries)
            if matches:
                selected = self._attempt_easyocr_pick(brawler, target_key, frame, matches)
            return selected
        finally:
            if selected:
                print(f"Busca do jogo confirmou {brawler}.")
            elif not self._interrupted():
                self._clear_phone_brawler_search()

    def select_brawler(self, brawler):
        phone = bool(getattr(self, "phone_grid_vertical_scale", None))
        if phone:
            self.last_verified_skin = None
            self.last_verified_power = None
            self.last_verified_prestige = None
            self._selection_deadline = time.monotonic() + PHONE_SELECTION_TIMEOUT
        try:
            self.window_controller.screenshot()
            self._selection_step("Abrindo a lista de brawlers")
            if not self.open_brawler_selection():
                print(f"WARNING: Could not open brawler selection menu for '{brawler}'.")
                if not phone:
                    self.press_back()
                return False
            learning = getattr(getattr(self, "runtime_control", None), "lobby_learning", None)
            if not phone:
                return self._select_brawler_on_open_grid(brawler)
            routes = (("grid", self._select_brawler_on_open_grid), ("search", self._search_phone_brawler))
            if learning is None or learning.prefer_grid() is not True:
                routes = routes[::-1]
            for route, select in routes:
                if self._interrupted():
                    return False
                started = time.monotonic()
                selected = select(brawler)
                if learning is not None:
                    learning.record("brawler_route", started, selected, route=route)
                if selected:
                    return True
            return False
        finally:
            if phone:
                self._selection_deadline = None

    def refresh_phone_skins(self):
        if self._skin_cache is not None:
            self._skin_cache.refresh_in_lobby()

    def owned_brawlers_on_page(self, image, entries):
        found = set()
        for entry in entries:
            if entry["confidence"] < 0.35 or not has_owned_trophy_chip(image, entry):
                continue
            name = self._normalize_grid_label(entry["text"])
            if name in self.known_brawler_names:
                found.add(name)
                if getattr(getattr(self, "runtime_control", None), "prestige", None) is not None and (
                        has_grid_prestige_badge(image, *_card_trophy_chip_center(image, entry["box"]))):
                    self.inventory_prestige.add(name)
            elif len(name) >= 5:
                matches = {self.resolve_ocr_typos(candidate) for candidate in self.known_brawler_names
                           if SequenceMatcher(None, name, candidate).ratio() >= 0.90}
                if len(matches) == 1:
                    found.update(matches)
        return found

    def _dismiss_phone_dialog(self, image):
        if not getattr(self, "phone_grid_vertical_scale", None) or self._interrupted():
            return False
        from phone_dialog import dismiss_phone_dialog
        if getattr(self, "collab_lobby", None) is not None:
            from state_finder import get_phone_team_decline_button

            if image is None or get_phone_team_decline_button(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)) is not None:
                return False

        return dismiss_phone_dialog(self.window_controller, image, self._interrupted)

    def _phone_detail_visible(self, image):
        labels = [self.normalize_ocr_name(text) for text in
                  self._read_phone_text_region(image, (0.74, 0.38, 0.98, 0.74))]
        return (any("poder" in label or "power" in label for label in labels)
                and any("ataque" in label or "attack" in label or "super" in label for label in labels))

    def _wait_for_inventory_lobby(self, timeout, *, close_grid=False):
        deadline = time.monotonic() + timeout
        next_return = 0.0
        managed = getattr(self, "runtime_control", None)
        reconnect = getattr(managed, "recover_game_connection", None)
        recovery = getattr(managed, "lobby_recovery", None)
        reconnecting = False
        claw_seen = False
        event_gift_attempt = 0
        drops = {"daily_star_drop", "star_drop", "nova_star_drop"}
        while not self._interrupted() and time.monotonic() < deadline:
            try:
                state = self._read_state()
            except ConnectionError:
                if not reconnecting and not (claw_seen and recovery and recovery.cover):
                    raise
                # A relaunch may briefly hide the landscape capture.
                time.sleep(0.25)
                continue
            if state == "lobby":
                if reconnect is not None:
                    reconnect(state)
                if recovery and recovery.cover and managed.lobby_action(state) == "hold":
                    time.sleep(0.25)
                    continue
                return True
            if state in PHONE_CONNECTION_STATES and reconnect is not None:
                if recovery is not None and managed.lobby_action(state) == "handle":
                    reconnect(state, local_retry=True)
                else:
                    reconnect(state)
                if not reconnecting:
                    reconnecting = True
                    # Loading can outlast the regular timeout. Extend once.
                    deadline = time.monotonic() + max(timeout, 112)
            elif state == "claw_reward" and managed is not None:
                if not claw_seen:
                    claw_seen = True
                    deadline = max(deadline, time.monotonic() + 75)
                managed.lobby_action(state)
            elif claw_seen and recovery and recovery.cover and state in {None, "match"}:
                # Loading can change orientation between the state read and a screenshot.
                time.sleep(0.25)
                continue
            elif state == "phone_dialog":
                self._dismiss_phone_dialog(self.window_controller.screenshot())
            elif (close_grid and (not reconnecting or state in drops | {
                    "brawler_selection", "trophy_milestone", "resource_reward", "shop",
            }) and time.monotonic() >= next_return):
                image = self.window_controller.screenshot()
                if image is None:
                    time.sleep(0.25)
                    continue
                height, width = image.shape[:2]
                button = None
                hold = 0
                if state in drops:
                    drop_type = get_star_drop_type(self._screenshot_bgr(image))
                    if drop_type:
                        if drop_type == "event_gift":
                            if not self._interrupted():
                                open_event_gift(self.window_controller, width, height, event_gift_attempt)
                                event_gift_attempt = (event_gift_attempt + 1) % EVENT_GIFT_ATTEMPTS
                                next_return = time.monotonic() + .35
                        else:
                            event_gift_attempt = 0
                            button = (round(width * .525), round(height * .557)) if drop_type == "chaos" else (
                                round(width * .503), round(height * .486))
                            hold = {"starr_nova_hold": 5, "daily_hold": 1.15, "angelic": 1.15,
                                    "demonic": 1.15}.get(drop_type, 0)
                elif state == "brawler_selection" or self.is_probably_brawler_selection_screen(image):
                    button = round(width * 0.088), round(height * 0.042)
                elif state == "trophy_milestone":
                    button = get_trophy_milestone_button(self._screenshot_bgr(image))
                elif state == "resource_reward":
                    button = get_resource_reward_button(self._screenshot_bgr(image), phone=True)
                elif state in {"shop", None} and self._phone_detail_visible(image):
                    button = round(width * 0.965), round(height * 0.046)
                if button is not None and not self._interrupted():
                    if hold:
                        self.window_controller.long_press(*button, duration=hold)
                    else:
                        self.window_controller.click(*button)
                    next_return = time.monotonic() + 0.70
            time.sleep(0.25)
        return False

    def scan_owned_brawlers(self, *, previous=(), required=()):
        """Verify the requested unlocked cards, or the whole roster when unspecified."""
        self.inventory_prestige = set()
        stored = ()
        if not self.phone_grid_vertical_scale:
            raise RuntimeError("A conferência do elenco precisa do Samsung conectado.")
        self._selection_step("Aguardando o lobby para conferir o elenco")
        if not self._wait_for_inventory_lobby(30, close_grid=True):
            raise InventoryLobbyUnavailable("Deixe o Brawl Stars no lobby para conferir os brawlers desbloqueados.")
        if getattr(type(self.window_controller), "brawl_ball_vision", False):
            from phone_trophies import read_lobby_player

            player = ""
            for attempt in range(3):
                observed = read_lobby_player(self.window_controller.screenshot())
                if observed:
                    player = observed
                    stored = self._read_verified_inventory(player)
                    if stored or (previous and player == self.inventory_player):
                        break
                if self._interrupted():
                    break
                if attempt < 2:
                    time.sleep(0.20)
            if self.inventory_player and player != self.inventory_player:
                previous = ()
            self.inventory_player = player
            if player:
                self.window_controller.lobby_player = player
                if not previous:
                    previous = stored
        self.refresh_phone_skins()
        self._selection_deadline = time.monotonic() + 120
        opened = False
        try:
            opened = self.open_brawler_selection()
            if not opened:
                raise RosterReadError("A lista de brawlers não abriu para conferência.")
            self._selection_step("Conferindo o contador da conta")
            image = self.window_controller.screenshot()
            counts = []
            for _ in range(3):
                image = self.window_controller.screenshot()
                count = self._read_grid_count(image)
                if count is not None:
                    counts.append(count)
                    if counts.count(count) >= 2:
                        break
                time.sleep(0.18)
            if not counts or counts.count(counts[-1]) < 2:
                raise RosterReadError("Não foi possível confirmar o contador de brawlers desbloqueados.")
            expected = counts[-1]
            required = set(required)
            if previous and (len(previous) == expected or required and required.issubset(previous)):
                return previous
            # A larger inventory keeps the cards already verified for this account/build.
            found = set(previous if required else stored if len(stored) < expected else ())
            signatures = {}
            for _ in range(26):
                if self._interrupted():
                    break
                image = self.window_controller.screenshot()
                if self._dismiss_phone_dialog(image):
                    continue
                if not self.is_probably_brawler_selection_screen(image) and self._phone_detail_visible(image):
                    self.press_back()
                    self._wait_for_grid_settle(stable_frames=2)
                    continue
                entries = self._run_easyocr_on_brawler_grid(image, 1.75, include_left=True)
                found.update(self.owned_brawlers_on_page(image, entries))
                # The same nameplate can resolve differently depending on scale.
                # Keep the trophy-chip check on every reading.
                if len(found) < expected and any(has_owned_trophy_chip(image, entry) for entry in entries):
                    for scale in (1.25, 1.45):
                        alternate = self._run_easyocr_on_brawler_grid(image, scale, include_left=True)
                        found.update(self.owned_brawlers_on_page(image, alternate))
                        if len(found) >= expected or required and required.issubset(found) or self._interrupted():
                            break
                self._selection_step(f"Conferindo brawlers desbloqueados · {len(found)}/{expected}")
                if len(found) >= expected or required and required.issubset(found):
                    break
                if self._dismiss_phone_dialog(self.window_controller.screenshot()):
                    continue
                signature = self._grid_page_signature(entries)
                if signature:
                    signatures[signature] = signatures.get(signature, 0) + 1
                    if signatures[signature] >= 3:
                        break
                self._scroll_brawler_grid(self.window_controller.width_ratio, self.window_controller.height_ratio)
            if len(found) != expected and not (required & found):
                raise RosterReadError(f"Identifiquei {len(found)} de {expected} brawlers desbloqueados.")
            return tuple(sorted(found))
        finally:
            self._selection_deadline = None
            if (opened and not self._interrupted() and not self._wait_for_inventory_lobby(8, close_grid=True)
                    and not self._interrupted()):
                raise RuntimeError("A conferência encontrou a grade, mas o retorno ao lobby não foi confirmado.")

    def _read_verified_inventory(self, player):
        try:
            saved = json.loads(Path(resolve_project_path("data/validation_roster.json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        if (not isinstance(saved, dict) or saved.get("player") != player
                or saved.get("game_build") != self.window_controller.game_build):
            return ()
        names = saved.get("brawlers", ())
        if not isinstance(names, list) or any(not isinstance(name, str) or name not in self.known_brawler_names
                                              for name in names):
            return ()
        return tuple(dict.fromkeys(names))

    def recover_brawler_selection(self):
        if self._interrupted():
            return False
        screenshot = self.window_controller.screenshot()
        state = self._read_state() if getattr(self, "collab_lobby", None) is not None else get_state(screenshot)
        if state == "lobby":
            return True
        if self._select_button_visible(screenshot):
            self.press_back()
            time.sleep(self._timing("detail_back_delay", 0.25))
            return True
        if getattr(self, "phone_grid_vertical_scale", None) and self.is_probably_brawler_selection_screen(screenshot):
            return self._wait_for_inventory_lobby(8, close_grid=True)
        if state == "brawler_selection" or self._confirm_brawler_menu_open(screenshot):
            self._scroll_brawler_grid(self.window_controller.width_ratio, self.window_controller.height_ratio,
                                      direction="up")
            return True
        # A grid the general detector calls a shop can be re-read from the same position.
        return state == "shop"

    def _select_sorted_trophy_brawler(self, *, sort_y, sort_label, recovery_label):
        wr = self.window_controller.width_ratio
        hr = self.window_controller.height_ratio

        tap_delay = self._timing("pick_tap_delay", 0.35)
        confirm_delay = self._timing("select_confirm_delay", 0.35)

        def tap(x, y, wait=None):
            if wait is None:
                wait = tap_delay
            self.window_controller.click(int(x * wr), int(y * hr))
            time.sleep(wait)

        print(f"Selecting next brawler by sorting {sort_label}.")
        self._dismiss_starr_nova_hub_if_present()
        if not self.open_brawler_selection():
            print(f"WARNING: Could not open brawler selection menu for {recovery_label.lower()} pick.")
            self.press_back()
            return False
        self._dismiss_starr_nova_hub_if_present()
        tap(1210, 45)   # sort dropdown
        tap(1210, sort_y, self._timing("sort_apply_delay", 0.35))
        tap(422, 359, confirm_delay)   # first brawler card after sorting
        tap(260, 991, confirm_delay)   # Select
        if self.ensure_lobby_after_selection():
            return True

        print(f"{recovery_label} brawler selection did not return to lobby; trying one recovery pass.")
        self.press_back()
        time.sleep(self._timing("menu_retry_delay", 0.35))
        tap(260, 991, confirm_delay)   # Select again if the brawler details screen is still open
        return self.ensure_lobby_after_selection()

    def _select_sorted_queue_brawler(self, brawler, *, mode="lowest"):
        brawler_name = str(brawler or "").strip()
        if not brawler_name:
            if mode == "highest":
                return self._select_sorted_trophy_brawler(
                    sort_y=368,
                    sort_label="most trophies",
                    recovery_label="Highest-trophy",
                )
            return self._select_sorted_trophy_brawler(
                sort_y=426,
                sort_label="lowest trophies",
                recovery_label="Lowest-trophy",
            )

        sort_label = "lowest trophies" if mode == "lowest" else "most trophies"
        print(f"Selecting queued brawler {brawler_name} after {sort_label} sort.")
        self._dismiss_starr_nova_hub_if_present()
        if not self.open_brawler_selection():
            print(f"WARNING: Could not open brawler selection menu for '{brawler_name}'.")
            self.press_back()
            return False
        self._dismiss_starr_nova_hub_if_present()
        self._apply_brawler_sort(mode)
        if self._select_brawler_on_open_grid(brawler_name, sort_applied=True):
            return True
        self.press_back()
        return False

    def select_highest_trophy_brawler(self, brawler=None):
        if brawler:
            return self._select_sorted_queue_brawler(brawler, mode="highest")
        return self._select_sorted_trophy_brawler(
            sort_y=368,
            sort_label="most trophies",
            recovery_label="Highest-trophy",
        )

    def select_lowest_trophy_brawler(self, brawler=None):
        if brawler:
            return self._select_sorted_queue_brawler(brawler, mode="lowest")
        return self._select_sorted_trophy_brawler(
            sort_y=426,
            sort_label="lowest trophies",
            recovery_label="Lowest-trophy",
        )

    def ensure_lobby_after_selection(self, timeout=6.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._interrupted():
                return False
            try:
                state = get_state(self.window_controller.screenshot())
            except Exception as e:
                print(f"Could not verify lobby after brawler selection: {e}")
                return False
            if state == "lobby":
                return True
            if state == "brawler_selection":
                # The card opened but Select may not have registered yet.
                self.window_controller.click(
                    int(260 * self.window_controller.width_ratio),
                    int(991 * self.window_controller.height_ratio),
                )
            elif state == "match":
                # Immediately after selecting a brawler, "match" usually means
                # an unrecognized brawler details/stats screen, not a real game.
                self.press_back()
            time.sleep(self._timing("lobby_return_poll", 0.35))
        return False

    def press_back(self):
        if hasattr(self.window_controller, "android_back") and self.window_controller.android_back():
            return
        self.window_controller.click(
            int(100 * self.window_controller.width_ratio),
            int(60 * self.window_controller.height_ratio),
        )

    @staticmethod
    def resolve_ocr_typos(potential_brawler_name: str) -> str:
        """
        Matches well known 'typos' from OCR to the correct brawler's name
        or returns the original string
        """

        return resolve_brawler_name_alias(potential_brawler_name)

    def _ocr_name_from_brawler_ref(self, brawler: str) -> str:
        requested = normalize_brawler_name(str(brawler or ""))
        if not requested:
            return self.normalize_ocr_name(brawler)
        for name in load_brawlers_info().keys():
            if normalize_brawler_name(name) == requested:
                return self.normalize_ocr_name(name)
        return self.normalize_ocr_name(brawler)

    def _brawler_target_key(self, brawler: str) -> str:
        return self._ocr_name_from_brawler_ref(brawler)

    @staticmethod
    def normalize_ocr_name(value: str) -> str:
        normalized = str(value).lower().strip()
        for symbol in (" ", ".", "&", "'", "`", "_", "[", "]", "(", ")", "@", "#", "|", "!", "·"):
            normalized = normalized.replace(symbol, "")
        return normalized

    @staticmethod
    def bounded_edit_distance(left: str, right: str, limit: int) -> int:
        if abs(len(left) - len(right)) > limit:
            return limit + 1
        previous = list(range(len(right) + 1))
        for i, left_char in enumerate(left, 1):
            current = [i]
            best = current[0]
            for j, right_char in enumerate(right, 1):
                cost = 0 if left_char == right_char else 1
                value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
                current.append(value)
                best = min(best, value)
            if best > limit:
                return limit + 1
            previous = current
        return previous[-1]

    @classmethod
    def names_match(cls, detected_name: str, target_name: str) -> bool:
        detected_name = str(detected_name or "").strip()
        target_name = str(target_name or "").strip()
        if not detected_name or not target_name:
            return False
        if detected_name == target_name:
            return True
        if normalize_brawler_name(detected_name) == normalize_brawler_name(target_name):
            return True
        if len(target_name) <= 2 or len(detected_name) <= 2:
            return False
        shorter, longer = (
            (target_name, detected_name)
            if len(target_name) <= len(detected_name)
            else (detected_name, target_name)
        )
        if len(shorter) >= 4 and shorter in longer and len(shorter) / len(longer) >= 0.72:
            return True
        if len(target_name) <= 4:
            limit = 1
            if cls.bounded_edit_distance(detected_name, target_name, limit) > limit:
                return False
            return detected_name[0] == target_name[0]
        limit = 2 if len(target_name) >= 8 else 1
        if cls.bounded_edit_distance(detected_name, target_name, limit) <= limit:
            return True
        return len(target_name) >= 5 and SequenceMatcher(None, detected_name, target_name).ratio() >= 0.84

    @classmethod
    def name_match_score(cls, detected_name: str, target_name: str) -> float:
        if detected_name == target_name:
            return 2.0
        ratio = SequenceMatcher(None, detected_name, target_name).ratio()
        distance = cls.bounded_edit_distance(detected_name, target_name, 3)
        return ratio - (distance * 0.05)
