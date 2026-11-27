"""Read and select a verified Android event from the lobby."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import time
import unicodedata

import cv2

from circuit_rules import BALL, EVENTS, TRIO
from phone_skins import skin_cache
from state_finder import is_in_lobby
from utils import extract_all_text_boxes, resolve_project_path


def _text(label):
    value = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9]", "", value)


_LABELS = {mode: spec.labels for mode, spec in EVENTS.items()}


def _is_mode(label, mode):
    token = _text(label)
    if any(variant in token for variant in ("5V5", "5X5", "2V2", "2X2", "RANQUEADO", "RANKED")):
        return False
    return any(abs(len(token) - len(known)) <= 1 and SequenceMatcher(None, token, known).ratio() >= 0.88
               for known in _LABELS.get(mode, ()))


@dataclass(frozen=True)
class Event:
    mode: str
    map_name: str = ""
    map_id: int | None = None


def lobby_event(frame):
    if frame is None or not is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        return None
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    region = view[395:442, 520:724]
    entries = extract_all_text_boxes(cv2.resize(region, None, fx=2, fy=2))
    for entry in entries:
        _, y = entry["box"]["center"]
        if y >= 52 or entry["confidence"] < 0.36:
            continue
        for mode in _LABELS:
            if _is_mode(entry["text"], mode):
                names = [item["text"] for item in entries if item["box"]["center"][1] >= 52
                         and item["confidence"] >= 0.42 and not _is_mode(item["text"], mode)]
                title = " ".join(names)
                return Event(mode, title, skin_cache(resolve_project_path("data/brawler_skins.json")).map_id(mode, title))
    return None


def _trophy_tab(frame):
    height = frame.shape[0]
    top = round(height * 0.90)
    footer = cv2.resize(frame[top:], None, fx=1.75, fy=1.75, interpolation=cv2.INTER_CUBIC)
    for entry in extract_all_text_boxes(footer):
        if entry["confidence"] >= 0.37 and _text(entry["text"]) in {"TROFEUS", "TROPHIES", "TROFEOS"}:
            x, y = entry["box"]["center"]
            return x / 1.75, top + y / 1.75
    return None


def _new_trophy_card(frame, tab, labels):
    if tab is None:
        return None
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    def yellow(center, width_ratio, height_ratio):
        x, y = map(round, center)
        w, h = round(width * width_ratio), round(height * height_ratio)
        crop = hsv[max(0, y - h):y + h, max(0, x - w):x + w]
        return cv2.inRange(crop, (15, 105, 155), (40, 255, 255)).mean() / 255 if crop.size else 0

    if yellow(tab, .034, .019) < .07:
        return None
    for item in labels:
        center = item["box"]["center"]
        token = _text(item["text"])
        new = token in {"NEW", "NUEVO"} or token.startswith("NOVO") and len(token) <= 5
        # The reveal banner fills the card. A small NEW badge elsewhere does not.
        if new and item.get("confidence", 1) >= .25 and yellow(center, .041, .059) >= .48:
            return center
    return None


class EventMenu:
    def __init__(self, controller, interrupted, *, learning=None):
        self.controller = controller
        self.interrupted = interrupted
        self.learning = learning
        self.unavailable = set()
        self.known_menu = None

    def is_stalled_menu(self, frame):
        if self.known_menu is None or frame is None:
            return False
        return cv2.absdiff(self.known_menu, cv2.resize(frame, (32, 18))).mean() <= 9

    def _wait(self, seconds=0.42):
        deadline = time.monotonic() + seconds
        while not self.interrupted() and time.monotonic() < deadline:
            time.sleep(0.06)
        return not self.interrupted()

    def _visible_event(self):
        return lobby_event(self.controller.screenshot())

    def _transition(self, image, seconds):
        if self.learning is None or image is None:
            return self._wait(seconds)
        started = time.monotonic()
        initial = cv2.resize(image, (32, 18))
        early = started + self.learning.event_wait(min(.28, seconds - .08))
        deadline = started + seconds
        previous = None
        while not self.interrupted() and time.monotonic() < deadline:
            frame = self.controller.latest()
            if frame is not None and frame.timestamp >= time.time() - (time.monotonic() - started):
                pixels = cv2.resize(frame.raw, (32, 18))
                changed = cv2.absdiff(initial, pixels).mean() >= 8
                if (changed and previous is not None and frame.number != previous[0]
                        and cv2.absdiff(previous[1], pixels).mean() < 4 and time.monotonic() >= early):
                    self.learning.record("event_transition", started, True)
                    return True
                previous = frame.number, pixels
            time.sleep(.05)
        if not self.interrupted():
            self.learning.record("event_transition", started, False)
            return True
        return False

    def select(self, mode, current=None):
        return self.select_any((mode,), current)

    def select_any(self, modes, current=None):
        """Search the trophy carousel once and accept a mode verified in the lobby."""
        self.unavailable.clear()
        self.known_menu = None
        modes = tuple(dict.fromkeys(modes))
        if not modes:
            return None
        current = current or self._visible_event()
        if current and current.mode == modes[0]:
            return current
        fallback = current.mode if current and current.mode in modes else None
        search = tuple(mode for mode in modes if mode != fallback)
        frame = self.controller.screenshot()
        if self.interrupted() or not is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            return None
        height, width = frame.shape[:2]
        self.controller.click(width * 0.64, height * 0.90)
        if not self._transition(frame, 0.58):
            return None
        menu = self.controller.screenshot()
        tab = _trophy_tab(menu)
        if tab is not None and not self.interrupted():
            self.controller.click(*tab)
            if not self._transition(menu, 0.58):
                return None
        grouped = False
        pages = 8
        previous_page = None
        same_page = 0
        verified_menu = False
        last_clicked = None
        for page in range(pages):
            if self.interrupted():
                return None
            frame = self.controller.screenshot()
            if is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                event = lobby_event(frame)
                if event is None and self._wait(.25):
                    event = self._visible_event()
                return event if event and event.mode in modes else None
            top, bottom = round(height * .17), round(height * .81)
            crop = frame[top:bottom]
            thumb = cv2.resize(crop, (40, 20), interpolation=cv2.INTER_AREA)
            if previous_page is not None and cv2.absdiff(previous_page, thumb).mean() < 3:
                same_page += 1
            else:
                same_page = 0
            if verified_menu and same_page >= 2:
                break
            previous_page = thumb
            entries = [{**item, "box": {**item["box"],
                        "center": (item["box"]["center"][0], item["box"]["center"][1] + top)}}
                       for item in extract_all_text_boxes(crop)]
            labels = [item for item in entries if item["confidence"] >= 0.37]
            exact = next((item for mode in search for item in labels if _is_mode(item["text"], mode)), None)
            if exact is None and BALL in search and tab is not None and not grouped:
                # The compact card can be hard to read. The lobby still has to
                # confirm the mode before the rotation is allowed to play.
                exact = next((item for item in entries if item["confidence"] >= 0.22
                              and _is_mode(_text(item["text"]).replace("BRAWIL", "BRAWL"), BALL)), None)
            if exact is None and TRIO in search:
                choices = {"TRIPLO", "TRIO", "TRZO"} if grouped else {"COMBATE", "SHOWDOWN", "SUPERVIVENCIA"}
                exact = next((item for item in labels if _text(item["text"]) in choices), None)
                if exact is not None:
                    grouped = True
            if exact is not None:
                x, y = exact["box"]["center"]
                if 0.08 * height <= y <= 0.94 * height:
                    self.known_menu = cv2.resize(frame, (32, 18))
                    if last_clicked is not None and cv2.absdiff(last_clicked, self.known_menu).mean() <= 3:
                        self._wait(.18)
                        continue
                    last_clicked = self.known_menu
                    self.controller.click(x, y)
                    if self._transition(frame, 0.64):
                        previous_page = None
                        continue
                    return None
            if not grouped and (unopened := _new_trophy_card(frame, tab, entries)) is not None:
                self.known_menu = cv2.resize(frame, (32, 18))
                if last_clicked is not None and cv2.absdiff(last_clicked, self.known_menu).mean() <= 3:
                    self._wait(.18)
                    continue
                last_clicked = self.known_menu
                self.controller.click(*unopened)
                if self._transition(frame, 0.58):
                    previous_page = None
                    continue
                return None
            if grouped:
                if not self._wait():
                    return None
                continue
            tokens = {_text(item["text"]) for item in labels}
            heading = any("EVENTO" in token or "EVENT" in token for token in tokens)
            known_card = any(_is_mode(item["text"], candidate) for item in labels for candidate in _LABELS)
            verified_menu = verified_menu or tab is not None or heading or known_card
            if not verified_menu:
                break
            self.known_menu = cv2.resize(frame, (32, 18))
            if page < pages - 1:
                # Keep adjacent cards in view even if the carousel coasts after release.
                self.controller.swipe(width * 0.72, height * 0.50, width * 0.38, height * 0.50, duration=0.32)
                if not self._transition(frame, .5):
                    return None
        if self.interrupted():
            return None
        final = self._visible_event()
        if final is None and not is_in_lobby(cv2.cvtColor(self.controller.screenshot(), cv2.COLOR_RGB2BGR)):
            self.controller.android_back()
            if not self._transition(frame, .58):
                return None
            final = self._visible_event()
        if final is not None:
            self.known_menu = None
        if final and final.mode in search:
            return final
        if verified_menu:
            self.unavailable.update(search)
        return final if final and final.mode == fallback else None
