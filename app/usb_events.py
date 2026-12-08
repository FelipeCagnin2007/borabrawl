"""Read and select a verified Android event from the lobby."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import time
import unicodedata

import cv2
import numpy as np

from circuit_rules import BALL, EVENTS, TRIO
from phone_skins import skin_cache
from state_finder import is_in_lobby
from utils import extract_all_text_boxes, resolve_project_path


def _text(label):
    value = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9]", "", value)


_LABELS = {mode: spec.labels for mode, spec in EVENTS.items()}
_CAROUSEL_TIMERS = ((.189, .233), (.539, .588))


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
    map_verified: bool = False


def lobby_event(frame, *, team_lobby=False):
    if frame is None or not team_lobby and not is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        return None
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    region = view[393:450, 390:717] if team_lobby else view[395:442, 520:724]
    entries = extract_all_text_boxes(cv2.resize(region, None, fx=2, fy=2))
    if team_lobby and any(any(variant in _text(item["text"]) for variant in ("5V5", "5X5", "2V2", "2X2"))
                          for item in entries if item["confidence"] >= .36):
        return None
    catalog = skin_cache(resolve_project_path("data/brawler_skins.json"))
    for entry in entries:
        x, y = entry["box"]["center"]
        if y >= (80 if team_lobby else 52) or entry["confidence"] < 0.36:
            continue
        for mode in _LABELS:
            if _is_mode(entry["text"], mode):
                names = [item["text"] for item in entries if item["box"]["center"][1] >= (y + 9 if team_lobby else 52)
                         and (not team_lobby or abs(item["box"]["center"][0] - x) <= 185)
                         and item["confidence"] >= 0.42 and not _is_mode(item["text"], mode)]
                title = " ".join(names)
                identifier = catalog.map_id(mode, title)
                if identifier is None and not team_lobby:
                    # The purple map caption can disappear when OCR reads the whole event button at once.
                    line = cv2.cvtColor(view[419:441, 519:680], cv2.COLOR_RGB2GRAY)
                    enlarged = cv2.resize(line, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                    text = " ".join(item["text"] for item in extract_all_text_boxes(enlarged)
                                    if item["confidence"] >= .38 and len(_text(item["text"])) >= 3)
                    if mapped := catalog.map_id(mode, text):
                        title, identifier = text, mapped
                    elif not title:
                        title = text
                return Event(mode, title, identifier)
    return None


def lobby_rotation_seconds(frame):
    if frame is None:
        return 0
    view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
    crop = cv2.cvtColor(view[373:396, 595:742], cv2.COLOR_RGB2GRAY)
    enlarged = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    for candidate in extract_all_text_boxes(enlarged):
        label = re.sub(r"\s+", "", candidate["text"].casefold())
        if candidate["confidence"] < .24 or "mapaem" not in label:
            continue
        digits = label.split("mapaem", 1)[1].translate(str.maketrans({"a": "4", "o": "0", "l": "1"}))
        minutes = re.search(r"(\d{1,3})m", digits)
        if minutes:
            # Only the complete minutes provide a safe lower bound.
            return int(minutes[1]) * 60
    return 0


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


def _event_card(entries, modes, *, compact, grouped):
    labels = tuple(item for item in entries if item["confidence"] >= .37)
    if grouped:
        names = {"TRIPLO", "TRIO", "TRZO"}
        trio = next((item for item in labels if _is_mode(item["text"], TRIO) or _text(item["text"]) in names), None)
        return trio, True
    for mode in modes:
        exact = next((item for item in labels if _is_mode(item["text"], mode)), None)
        if exact is not None:
            return exact, False
        if mode == BALL and compact:
            exact = next((item for item in entries if item["confidence"] >= .22
                          and _is_mode(_text(item["text"]).replace("BRAWIL", "BRAWL"), BALL)), None)
            if exact is not None:
                return exact, False
        if mode == TRIO:
            names = {"COMBATE", "SHOWDOWN", "SUPERVIVENCIA"}
            group = next((item for item in labels if _text(item["text"]) in names), None)
            if group is not None:
                return group, True
    return None, False


def _carousel_text(frame):
    height = frame.shape[0]
    top, bottom = round(height * .17), round(height * .81)
    return [{**item, "box": {**item["box"], "center": (item["box"]["center"][0], item["box"]["center"][1] + top)}}
            for item in extract_all_text_boxes(frame[top:bottom])]


def _active_trophy_tab(frame):
    height, width = frame.shape[:2]
    y0, y1 = round(height * .932), round(height * .977)
    x0, x1 = round(width * .295), round(width * .378)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (16, 120, 155), (43, 255, 255))
    return (width * .337, height * .950) if .12 <= yellow.mean() / 255 <= .5 else None


def _ranked_carousel_text(frame):
    if _active_trophy_tab(frame) is None:
        return _carousel_text(frame)
    height, width = frame.shape[:2]
    stripes = []
    source_rows = []
    offset = 0
    for start, end in (*_CAROUSEL_TIMERS, (.241, .313), (.425, .493), (.594, .665)):
        top, bottom = round(start * height), round(end * height)
        gray = cv2.cvtColor(frame[top:bottom], cv2.COLOR_RGB2GRAY)
        stripes.append(cv2.copyMakeBorder(gray, 0, 8, 0, 0, cv2.BORDER_CONSTANT, value=30))
        source_rows.append((offset, offset + len(gray), top))
        offset += len(gray) + 8
    entries = []
    for item in extract_all_text_boxes(np.vstack(stripes)):
        x, y = item["box"]["center"]
        for start, end, top in source_rows:
            if start <= y < end:
                entries.append({**item, "box": {"center": (x, y - start + top)}})
                break
    titles = [item for item in entries if item["confidence"] >= .37 and not any(
        start <= item["box"]["center"][1] / height <= end for start, end in _CAROUSEL_TIMERS
    )]
    if len(titles) < 2 and not any(_is_mode(item["text"], mode) for item in titles for mode in _LABELS):
        return _carousel_text(frame)
    # A new-event reveal can cover a title and sit outside the title bands.
    content = cv2.cvtColor(frame[round(height * .23):round(height * .84)], cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(content, (15, 105, 155), (40, 255, 255))
    _, _, components, _ = cv2.connectedComponentsWithStats(yellow)
    if any(w >= width * .10 and h >= height * .09 and area >= .72 * w * h for _, _, w, h, area in components[1:]):
        return _carousel_text(frame)
    return entries


def _scheduled_modes(entries, height):
    modes = set()
    for item in entries:
        y = item["box"]["center"][1] / height
        if item["confidence"] < .25 or not any(top <= y <= bottom for top, bottom in _CAROUSEL_TIMERS):
            continue
        token = _text(item["text"])
        if timer := re.search(r"(?:EM|CM|IN|EN)[0-9ILO]{1,3}[HM]", token):
            label = token[:timer.start()]
            modes.update(mode for mode in _LABELS if _is_mode(label, mode))
    return modes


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

    def select_any(self, modes, current=None, *, ranked=False):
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
        search = modes[:modes.index(fallback)] if ranked and fallback else tuple(mode for mode in modes if mode != fallback)
        frame = self.controller.screenshot()
        if self.interrupted() or frame is None or not is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            return None
        height, width = frame.shape[:2]
        self.controller.click(width * 0.64, height * 0.90)
        if not self._transition(frame, 0.58):
            return None
        menu = self.controller.screenshot()
        active_tab = _active_trophy_tab(menu) if ranked else None
        tab = active_tab or _trophy_tab(menu)
        if tab is not None and active_tab is None and not self.interrupted():
            self.controller.click(*tab)
            if not self._transition(menu, 0.58):
                return None
        grouped = False
        pages = 8
        previous_page = None
        same_page = 0
        verified_menu = False
        last_clicked = None
        available = set()
        scheduled = set()

        def already_clicked(label):
            return (last_clicked is not None and last_clicked[0] == label
                    and cv2.absdiff(last_clicked[1], self.known_menu).mean() <= 3)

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
            entries = _ranked_carousel_text(frame) if ranked and not grouped else _carousel_text(frame)
            labels = [item for item in entries if item["confidence"] >= 0.37]
            if ranked and not grouped:
                offered = {mode: _event_card(entries, (mode,), compact=tab is not None, grouped=False) for mode in search}
                available.update(mode for mode, (card, _) in offered.items() if card is not None)
                scheduled.update(_scheduled_modes(entries, height))
                self.unavailable.update((scheduled - available).intersection(search))
                self.unavailable.difference_update(available)
                preferred = next((mode for mode in search if mode in available or mode not in scheduled), None)
                if preferred is None or preferred in available and offered[preferred][0] is None:
                    verified_menu = True
                    break
                exact, grouped = offered[preferred]
            else:
                exact, grouped = _event_card(entries, search, compact=tab is not None, grouped=grouped)
            if exact is not None:
                x, y = exact["box"]["center"]
                if 0.08 * height <= y <= 0.94 * height:
                    self.known_menu = cv2.resize(frame, (32, 18))
                    label = _text(exact["text"])
                    if already_clicked(label):
                        self._wait(.18)
                        continue
                    last_clicked = (label, self.known_menu)
                    self.controller.click(x, y)
                    if self._transition(frame, 0.64):
                        previous_page = None
                        continue
                    return None
            if not grouped and (unopened := _new_trophy_card(frame, tab, entries)) is not None:
                self.known_menu = cv2.resize(frame, (32, 18))
                if already_clicked("NOVO"):
                    self._wait(.18)
                    continue
                last_clicked = ("NOVO", self.known_menu)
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
        if ranked and verified_menu:
            self.unavailable.update(mode for mode in search if mode not in available)
            if chosen := next((mode for mode in search if mode in available), None):
                selected = self._return_to_ranked_offer(chosen, compact=tab is not None, pages=page + 1)
                if selected is not None or self.interrupted():
                    return selected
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
        if verified_menu and not ranked:
            self.unavailable.update(search)
        return final if final and final.mode == fallback else None

    def _return_to_ranked_offer(self, mode, *, compact, pages):
        """Revisit the best visible alternative in the same open carousel."""
        group = False
        for _ in range(pages + 2):
            if self.interrupted():
                return None
            frame = self.controller.screenshot()
            if is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                event = lobby_event(frame)
                if event is None and self._wait(.22):
                    event = self._visible_event()
                if event and event.mode == mode:
                    self.known_menu = None
                    return event
                return None
            height, width = frame.shape[:2]
            entries = _carousel_text(frame) if group else _ranked_carousel_text(frame)
            card, grouped = _event_card(entries, (mode,), compact=compact, grouped=group)
            if card is not None:
                if self.controller.click(*card["box"]["center"]) is False or not self._transition(frame, .64):
                    return None
                if group and grouped:
                    event = self._visible_event()
                    if event is None and self._wait(.22):
                        event = self._visible_event()
                    if event and event.mode == mode:
                        self.known_menu = None
                        return event
                    return None
                group = grouped
            elif group:
                if not self._wait(.18):
                    return None
            else:
                self.controller.swipe(width * .38, height * .50, width * .72, height * .50, duration=.32)
                if not self._transition(frame, .5):
                    return None
        return None
