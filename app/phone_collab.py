"""Visual evidence for the Android team lobby and its dialogs."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from phone_trophies import _recognize_mask, _result_card_layout, outlined_glyphs
from state_finder import (crop_scaled_region, find_game_result, get_phone_team_decline_button, is_lobby_hud_visible,
                          is_lobby_play_button_visible, mask_ratio)
from utils import extract_all_text_boxes, get_ocr_reader, normalize_brawler_name, resolve_brawler_name_alias


HOST_NAME = "BOT 1"
TAG = re.compile(r"(?<![A-Z0-9])#[A-Z0-9]{3,15}(?![A-Z0-9])")
HOST = re.compile(r"b[o0]t\s*[1il!|]")
PARTIAL_HOST = re.compile(r"b[o0]t")
GREEN = (42, 130, 115), (88, 255, 255)
YELLOW = (14, 125, 136), (44, 255, 255)
WHITE = (0, 0, 166), (179, 124, 255)
LEADER = re.compile(r"\b(?:lider|anfitriao|capitao|leader|host|captain)\b")
READY = re.compile(r"\b(?:pronto|ready)\b")
NOT_READY = re.compile(r"\b(?:nao\s+(?:esta\s+)?pronto|not\s+ready|unready)\b")
READY_LABELS = {"pronto", "estou pronto", "tudo pronto", "ready", "i'm ready", "i’m ready"}
UNREADY_LABELS = {"cancelar", "nao estou pronto", "cancel", "not ready"}
SUGGESTION = re.compile(r"\b(?:sugestao de brawler|sugeriu|sugere|brawler suggestion|suggests|suggested)\b")
SUGGESTED_BY = re.compile(r"\b(?:sugeriu|sugere|suggests|suggested)\b")
SUGGESTION_TITLE_AREA = (755, 261, 514, 92)
SUGGESTION_QUESTION_AREA = (645, 466, 732, 108)
SUGGESTION_ACCEPT_AREA = (1034, 652, 293, 103)
SUGGESTION_DECLINE_AREA = (693, 651, 301, 107)
SUGGESTION_CLOSE_AREA = (1354, 276, 76, 66)
SUGGESTION_TITLES = {"sugestao de brawler", "brawler suggestion", "suggested brawler"}
TEAM_CODE = re.compile(r"\bx[a-z0-9]{4,11}\b")
LEAVE = {"sair da equipe", "leave team"}
SEATS = {"left": (543, 202, 143, 58), "right": (1295, 202, 173, 70)}
RESULT_PORTRAITS = (657, 701, 746)
CHAT_BUTTON_AREA = (1186, 630, 132, 111)
CHAT_CLOSE_AREA = (724, 49, 71, 84)
CHAT_HISTORY_AREA = (160, 140, 630, 786)
CHAT_SUGGESTION_LABELS = {
    "vejasoestebrawler", "vejaestebrawler", "olhaessebrawler", "checkoutthisbrawler", "trythisbrawler",
}


@lru_cache(maxsize=1)
def _chat_icon_templates():
    folder = Path(__file__).resolve().parent / "borabrawl_web/static/game-icons"
    try:
        catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
        sheet = cv2.imread(str(folder / catalog["sheet"]), cv2.IMREAD_COLOR)
        if sheet is None:
            return {}
        icons = {}
        for name, (column, row) in catalog["brawlers"].items():
            icon = sheet[row * 48:(row + 1) * 48, column * 48:(column + 1) * 48]
            if icon.shape[:2] == (48, 48):
                icons[name] = tuple(cv2.copyMakeBorder(cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA),
                                                       5, 5, 8, 5, cv2.BORDER_REFLECT)
                                    for size in (42, 46, 49, 52, 56))
        return icons
    except (OSError, ValueError, KeyError, TypeError, cv2.error):
        return {}


def player_tag(value):
    if not isinstance(value, str):
        raise ValueError("Informe o Player Tag do BOT 1, no formato #TAG.")
    tag = "#" + value.strip().upper().removeprefix("#")
    if tag == "#TAG" or not TAG.fullmatch(tag):
        raise ValueError("Informe o Player Tag do BOT 1, no formato #TAG.")
    return tag


def team_code(value):
    if isinstance(value, str) and TEAM_CODE.fullmatch(code := value.strip().lower()):
        return code
    raise ValueError("Informe o código de equipe que aparece no lobby do BOT 1.")


def _text(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    return " ".join("".join(char for char in value if not unicodedata.combining(char)).split())


def _tag(texts):
    tags = set(TAG.findall(" ".join(texts).upper()))
    return next(iter(tags)) if len(tags) == 1 else None


def _sender(value):
    return _text(TAG.sub("", value.upper())).strip(" :!?–-")


@dataclass(frozen=True)
class TeamRequest:
    kind: str
    sender: str
    tag: str | None = None
    brawler: str | None = None
    button: tuple[int, int] | None = None
    decline: tuple[int, int] | None = None
    appearance: int = 0
    room_code: str | None = None

    @property
    def key(self):
        return self.kind, self.sender, self.tag, self.brawler, self.appearance, self.room_code

    def identity(self, allowed_tag):
        if self.tag is not None:
            return "verified" if self.tag == allowed_tag else "other"
        sender = _sender(self.sender)
        if sender and not (HOST.fullmatch(sender) or PARTIAL_HOST.fullmatch(sender)):
            return "other"
        return "unverified"


@dataclass(frozen=True)
class TeamLobby:
    party: bool
    host: bool = False
    host_ready: bool = False
    ready_button: tuple[int, int] | None = None
    unready_button: tuple[int, int] | None = None
    leave_button: tuple[int, int] | None = None
    code: str | None = None
    team_menu: tuple[int, int] | None = None
    host_tag: str | None = None
    host_side: str | None = None
    host_has_crown: bool = False


@dataclass(frozen=True)
class TeamJoinView:
    stage: str
    point: tuple[int, int] | None
    evidence: tuple[tuple[int, int, int, int], ...]
    close: tuple[int, int] | None = None


@dataclass(frozen=True)
class TeamResult:
    page: str
    proceed: tuple[int, int]
    replay: tuple[int, int] | None = None
    host_vote: str | None = None


@dataclass(frozen=True)
class ChatSuggestion:
    point: tuple[int, int]
    portrait: np.ndarray
    brawler: str | None = None


class TeamVision:
    def __init__(self, brawlers):
        self.brawlers = frozenset(brawlers)
        self._reads = {}
        self._invite_sample = None
        self._invite_appearance = 0

    def _read(self, image, key, region, *, contrast=False, scale=None, minimum=None, min_luma=None, cache_delta=2.4):
        crop = crop_scaled_region(image, region)
        if not crop.size:
            return ()
        if min_luma is not None:
            _, gray = cv2.threshold(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), min_luma, 255, cv2.THRESH_BINARY)
        else:
            gray = (cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), *WHITE) if contrast
                    else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        signature = cv2.resize(gray, (64, 18), interpolation=cv2.INTER_AREA)
        previous = self._reads.get(key)
        if previous is not None and cv2.absdiff(signature, previous[0]).mean() <= cache_delta:
            return previous[1]
        height, width = image.shape[:2]
        x, y = int(region[0] * width / 1920), int(region[1] * height / 1080)
        scale = scale or (1.5 if contrast else 2)
        floor = (.47 if contrast else .52) if minimum is None else minimum
        sample = cv2.bitwise_not(gray) if contrast else crop
        sample = cv2.resize(sample, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pad = 13 if min_luma is not None else 10
        sample = cv2.copyMakeBorder(sample, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                    value=255 if contrast else (23, 23, 23))
        result = tuple(
            (entry["text"].strip(), (round(x + (entry["box"]["center"][0] - pad) / scale),
                                     round(y + (entry["box"]["center"][1] - pad) / scale)))
            for entry in extract_all_text_boxes(sample)
            if entry["confidence"] >= floor and entry["text"].strip()
        )
        self._reads[key] = signature, result
        return result

    @staticmethod
    def _named_button(entries, labels, *, wrapped=False):
        def compact(text):
            return re.sub(r"[^a-z0-9]", "", _text(text))

        rows = [(compact(label), point) for label, point in entries]
        labels = {compact(label) for label in labels}
        for label, point in rows:
            if label in labels:
                return point
        if wrapped and len(rows) > 1 and "".join(label for label, _ in rows) in labels:
            points = [point for _, point in rows]
            return tuple(round(sum(axis) / len(points)) for axis in zip(*points))
        return None

    def invite(self, image):
        decline = get_phone_team_decline_button(image)
        if decline is None:
            self._invite_sample = None
            return None
        card = crop_scaled_region(image, (730, 430, 560, 160))
        signature = cv2.resize(card, (56, 16), interpolation=cv2.INTER_AREA)
        if self._invite_sample is None or cv2.absdiff(signature, self._invite_sample).mean() > 5:
            self._invite_sample = signature
            self._invite_appearance += 1
        labels = self._read(image, "invite-sender", (700, 391, 607, 213))
        texts = [label for label, _ in labels]
        # An explicit sender tag wins over a display name, even if the name matches.
        names = [_sender(label) for label in texts]
        names = [name for name in names if (any(char.isalpha() for char in name) or len(name) == 1)
                 and not re.search(r"\b(?:convidou|convida|convite|invites?|invited|invitation)\b", name)]
        sender = HOST_NAME if any(HOST.fullmatch(name) for name in names) else " ".join(names)
        height, width = image.shape[:2]
        # The known invitation has red Decline at the left and green Accept at the right.
        return TeamRequest("invite", sender, _tag(texts), button=(round(width * .60), round(height * .627)),
                           decline=decline, appearance=self._invite_appearance)

    @staticmethod
    def team_menu_entry(image):
        height, width = image.shape[:2]
        for area in ((556, 516, 106, 100), (1328, 518, 104, 99)):
            if mask_ratio(crop_scaled_region(image, area), *WHITE) > .29:
                x, y, w, h = area
                point = round((x + w / 2) * width / 1920), round((y + h / 2) * height / 1080)
                return TeamJoinView("open", point, (area, (1490, 935, 380, 120)))
        return None

    def team_join(self, image, expected):
        height, width = image.shape[:2]
        blue = (92, 106, 116), (127, 255, 255)
        field = (682, 344, 654, 81)
        dismiss = crop_scaled_region(image, (1370, 99, 110, 69))
        if (mask_ratio(crop_scaled_region(image, field), *WHITE) > .73
                and mask_ratio(crop_scaled_region(image, (555, 208, 850, 93)), *blue) > .86
                and (mask_ratio(dismiss, (0, 140, 123), (14, 255, 255))
                     + mask_ratio(dismiss, (166, 140, 123), (179, 255, 255))) > .32):
            title = (695, 99, 642, 89)
            close = round(width * .744), round(height * .123)
            keyboard = (211, 506, 1511, 536)
            if mask_ratio(crop_scaled_region(image, keyboard), (0, 0, 0), (179, 65, 98)) > .64:
                return TeamJoinView("type", None, (title, (705, 585, 490, 178)))
            field_text = self._read(image, "join-value", field, scale=1.6, minimum=.42)
            value = "".join(label for label, _ in field_text).replace(" ", "").lower()
            if expected and value == expected:
                submit = (850, 530, 294, 114)
                button = self._named_button(self._read(image, "join-submit", submit), {"entrar", "join"})
                if button is not None:
                    return TeamJoinView("submit", button, (title, field, submit), close)
            return TeamJoinView("edit", (round(width * .527), round(height * .357)), (title, field), close)

        option = (1188, 777, 365, 96)
        option_header = (1208, 607, 332, 75)
        drawer_title = (1180, 4, 370, 84)
        drawer_button = (1300, 969, 153, 75)
        if mask_ratio(crop_scaled_region(image, drawer_button), *blue) < .46:
            return None
        title = self._read(image, "join-drawer", drawer_title)
        if self._named_button(title, {"criar equipe", "team up", "formar equipe"}) is None:
            return None
        close = round(width * .964), round(height * .047)
        qr = (1188, 681, 365, 95)
        if (mask_ratio(crop_scaled_region(image, option_header), *WHITE) > .64
                and mask_ratio(crop_scaled_region(image, qr), *blue) > .42
                and mask_ratio(crop_scaled_region(image, option), *blue) > .40):
            point = round(width * .716), round(height * .765)
            return TeamJoinView("code", point, (option_header, qr, option), close)
        point = self._named_button(self._read(image, "join-drawer-button", drawer_button), {"entrar", "join"})
        return TeamJoinView("drawer", point, (drawer_title, drawer_button), close) if point is not None else None

    def suggestion(self, image):
        native = self.suggestion_dialog(image)
        if native is not None:
            return native
        rows = self._read(image, "suggestion", (360, 152, 1210, 701))
        texts = [label for label, _ in rows]
        combined = _text(" ".join(texts))
        if not SUGGESTION.search(combined):
            return None
        names = set()
        for label in texts:
            label = SUGGESTION.split(_text(label), maxsplit=1)[-1]
            label = re.sub(r"^\W*(?:(?:que voce use|you use|jogar com|play as|use|o|a)\b\W*)?", "", label)
            match = resolve_brawler_name_alias(normalize_brawler_name(label))
            if match in self.brawlers:
                names.add(match)
        if len(names) != 1:
            return None
        sender_label = next((label for label in texts if SUGGESTED_BY.search(_text(label))), "")
        actor = SUGGESTED_BY.split(_text(sender_label), maxsplit=1)[0]
        sender = _sender(actor)
        # Read the tag only from the author line. A lobby code or another seat
        # visible behind the suggestion is not the author of the suggestion.
        tag = _tag([actor])
        button = self._named_button(rows, {"aceitar", "trocar", "usar", "accept", "switch", "use"})
        decline = self._named_button(rows, {"fechar", "agora nao", "ignorar", "close", "not now", "ignore"})
        return TeamRequest("suggestion", sender, tag, next(iter(names)), button, decline)

    @staticmethod
    def suggestion_dialog_visible(image):
        body = crop_scaled_region(image, (632, 377, 754, 228))
        if mask_ratio(body, (90, 130, 115), (130, 255, 255)) < .68:
            return False
        refuse = crop_scaled_region(image, SUGGESTION_DECLINE_AREA)
        return (mask_ratio(refuse, (0, 132, 120), (13, 255, 255))
                + mask_ratio(refuse, (169, 132, 120), (179, 255, 255))) >= .38

    @staticmethod
    def suggestion_close(image):
        close = crop_scaled_region(image, SUGGESTION_CLOSE_AREA)
        red = (mask_ratio(close, (0, 132, 120), (14, 255, 255))
               + mask_ratio(close, (169, 132, 120), (179, 255, 255)))
        if red < .5 or mask_ratio(close, *WHITE) < .12:
            return None
        height, width = image.shape[:2]
        x, y, w, h = SUGGESTION_CLOSE_AREA
        return round((x + w / 2) * width / 1920), round((y + h / 2) * height / 1080)

    def suggestion_controls(self, image):
        """Find Use and No on the native dialog without reading the brawler's name."""
        if not self.suggestion_dialog_visible(image) or self.suggestion_close(image) is None:
            return None
        accept = crop_scaled_region(image, SUGGESTION_ACCEPT_AREA)
        if (mask_ratio(accept, (90, 130, 110), (130, 255, 255)) < .62
                or mask_ratio(accept, *WHITE) < .025):
            return None
        title = self._read(image, "suggestion-title", SUGGESTION_TITLE_AREA, scale=1.5)
        if self._named_button(title, SUGGESTION_TITLES) is None:
            title = self._read(image, "suggestion-title-contrast", SUGGESTION_TITLE_AREA,
                               contrast=True, scale=2, minimum=.42, cache_delta=.25)
            if self._named_button(title, SUGGESTION_TITLES) is None:
                return None
        height, width = image.shape[:2]
        return tuple((round((x + w / 2) * width / 1920), round((y + h / 2) * height / 1080))
                     for x, y, w, h in (SUGGESTION_ACCEPT_AREA, SUGGESTION_DECLINE_AREA))

    def _highlighted_suggestion_name(self, image):
        question = crop_scaled_region(image, SUGGESTION_QUESTION_AREA)
        green = cv2.inRange(cv2.cvtColor(question, cv2.COLOR_BGR2HSV), *GREEN)
        x, y, width, height = cv2.boundingRect(green)
        if width < 8 or height < 7:
            return None
        name = question[max(0, y - 2):y + height + 2, max(0, x - 1):x + width + 1]
        # Locate the name by color, then keep the letter shading for OCR.
        # A binary mask can close the holes in the 8 on compressed USB video.
        letters = cv2.cvtColor(name, cv2.COLOR_BGR2GRAY)
        signature = cv2.resize(letters, (96, 22), interpolation=cv2.INTER_AREA)
        previous = self._reads.get("suggestion-highlight")
        if previous is not None and cv2.absdiff(signature, previous[0]).mean() <= .65:
            return previous[1]
        sample = cv2.resize(letters, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        sample = cv2.copyMakeBorder(sample, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=20)
        text = " ".join(entry["text"] for entry in extract_all_text_boxes(sample) if entry["confidence"] >= .55)
        brawler = resolve_brawler_name_alias(text)
        if brawler not in self.brawlers:
            contrast = cv2.subtract(name[:, :, 1], 75)
            contrast = cv2.resize(contrast, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            contrast = cv2.copyMakeBorder(contrast, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=20)
            rows = get_ocr_reader().recognize(contrast, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-&'")
            brawler = resolve_brawler_name_alias(" ".join(text for _, text, confidence in rows if confidence >= .60))
        self._reads["suggestion-highlight"] = signature, brawler
        return brawler

    def suggestion_brawler(self, image):
        # A one-letter change can be the only difference between two requests.
        question = self._read(image, "suggestion-question", SUGGESTION_QUESTION_AREA, scale=1.65, cache_delta=0)
        text = _text(" ".join(label for label, _ in question))
        target = re.search(r"(?:gostaria de usar|like to use)\s+(.+?)\s+(?:como seu brawler|as your brawler)", text)
        brawler = resolve_brawler_name_alias(target[1]) if target else None
        if brawler not in self.brawlers:
            brawler = self._highlighted_suggestion_name(image)
        return brawler if brawler in self.brawlers else None

    def suggestion_dialog(self, image):
        if not self.suggestion_dialog_visible(image):
            return None
        title = self._read(image, "suggestion-title", SUGGESTION_TITLE_AREA, scale=1.5)
        if self._named_button(title, SUGGESTION_TITLES) is None:
            return None
        brawler = self.suggestion_brawler(image)
        if brawler is None:
            return None
        use = self._read(image, "suggestion-use", SUGGESTION_ACCEPT_AREA, scale=1.5)
        no = self._read(image, "suggestion-no", SUGGESTION_DECLINE_AREA, scale=2.5, minimum=.31)
        button = self._named_button(use, {"usar", "use"})
        decline = self._named_button(no, {"nao", "nio", "no"})
        return TeamRequest("suggestion", "", brawler=brawler, button=button, decline=decline) if button else None

    def suggestion_bubble(self, image, side):
        if side not in SEATS:
            return None
        height, width = image.shape[:2]
        x0 = round(width * (.15 if side == "left" else .63))
        x1 = round(width * (.38 if side == "left" else .89))
        y0, y1 = round(height * .28), round(height * .49)
        area = image[y0:y1, x0:x1]
        hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 208), (179, 82, 255))
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            dx, dy, w, h = cv2.boundingRect(contour)
            if (not .092 <= w / width <= .15 or not .102 <= h / height <= .195
                    or cv2.contourArea(contour) < w * h * .60):
                continue
            x, y = x0 + dx, y0 + dy
            badge = image[y + round(.21 * h):y + round(.73 * h), x + round(.20 * w):x + round(.49 * w)]
            if mask_ratio(badge, (90, 103, 102), (127, 255, 255)) < .17:
                continue
            # The modal verifies that the suggestion targets the local player.
            return round(x + w * .62), round(y + h * .42)
        return None

    @staticmethod
    def chat_button(image, *, unread=True):
        button = crop_scaled_region(image, CHAT_BUTTON_AREA)
        if (mask_ratio(button, *WHITE) < .16 or mask_ratio(button, (0, 0, 0), (179, 255, 99)) < .22):
            return None
        badge = crop_scaled_region(image, (1259, 627, 55, 67))
        if unread and mask_ratio(badge, (40, 130, 155), (89, 255, 255)) < .12:
            return None
        height, width = image.shape[:2]
        return round(width * .647), round(height * .637)

    @staticmethod
    def chat_close(image):
        close = crop_scaled_region(image, CHAT_CLOSE_AREA)
        red = mask_ratio(close, (0, 105, 125), (15, 255, 255)) + mask_ratio(close, (165, 105, 125), (179, 255, 255))
        if red < .29 or mask_ratio(close, *WHITE) < .055:
            return None
        field = crop_scaled_region(image, (266, 944, 486, 77))
        quick = crop_scaled_region(image, (1400, 118, 470, 236))
        if mask_ratio(field, *WHITE) < .56 or mask_ratio(quick, (95, 105, 130), (126, 255, 255)) < .54:
            return None
        height, width = image.shape[:2]
        return round(width * .396), round(height * .085)

    @staticmethod
    def empty_teammate_seat(image, host_side):
        x = 1391 if host_side == "left" else 600
        plus = crop_scaled_region(image, (x - 16, 552, 32, 39))
        square = crop_scaled_region(image, (x - 42, 535, 84, 91))
        return (mask_ratio(plus, (0, 0, 198), (179, 84, 255)) >= .27
                and mask_ratio(square, (78, 62, 132), (106, 255, 255)) >= .18)

    @staticmethod
    def _chat_cards(view):
        feed = view[58:394, 110:278]
        white = cv2.inRange(cv2.cvtColor(feed, cv2.COLOR_BGR2HSV), (0, 0, 201), (179, 66, 255))
        mask = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cards = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if not (8 <= x <= 18 and 122 <= width <= 149 and 66 <= height <= 115):
                continue
            x, y = x + 110, y + 58
            blue = view[y + height - 63:y + height - 12, x + 11:x + 59]
            if mask_ratio(blue, (93, 119, 110), (128, 255, 255)) >= .21:
                cards.append((y, 123, height))
        return sorted(cards)

    @staticmethod
    def _chat_host_badge(view, top):
        # The player's white name covers both the dark history and the pale card.
        # Use the interiors bounded by the dark outlines to recover its four glyphs.
        gray = cv2.cvtColor(view[max(59, top - 7):top + 16, 124:164], cv2.COLOR_BGR2GRAY)
        def name_from(mask):
            x, y, w, h = cv2.boundingRect(mask)
            return _recognize_mask(mask[y:y + h, x:x + w], "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                                   dark_text=True, horizontal_scale=4)

        for threshold in (145, 155, 136):
            mask, glyphs = outlined_glyphs(gray, threshold, min_area=4, min_height=3)
            if len(glyphs) != 4 or glyphs[-1][2] > 4:
                continue
            reading = name_from(mask)
            if reading == "BOT1":
                return True
            if reading == "DOT1":
                prefix, _ = outlined_glyphs(gray, 100, min_area=4, min_height=3)
                if name_from(prefix) == "BO":
                    return True
        return False

    def chat_suggestion(self, image, *, host_tag, two_players, require_recent=True):
        if self.chat_close(image) is None:
            return None
        height, width = image.shape[:2]
        view = cv2.resize(image, (960, 456), interpolation=cv2.INTER_AREA)
        cards = self._chat_cards(view)
        if not cards:
            return None
        last_host_row = None
        previous = None
        suggestion = None
        scale_y = 1080 / 456
        for index, (y, x, h) in enumerate(cards):
            author_area = (240, round(max(59, y - 6) * scale_y), 311, round(20 * scale_y))
            authors = self._read(view, f"chat-author-{index}", author_area, scale=2, minimum=.24, cache_delta=.5)
            names = [label for label, (_, cy) in authors if cy <= y + 12]
            sender = _text(" ".join(names))
            if previous is None or y - previous > 13 or names:
                sender_tag = _tag(names)
                system = re.search(r"\b(?:entrou|saiu|joined|left)\b", sender)
                authorized = not system and (sender_tag == host_tag if sender_tag else two_players and
                                             re.match(r"^b[o0]t\s*[1il!|](?=\s|$)", sender))
                age = re.search(r"\b(\d+)\s*[- ]?\s*(?:minut|min\b)", sender)
                recent = bool(re.search(r"\b(?:agora|now)\b", sender) or age and int(age[1]) <= 1
                              or re.search(r"\b\d+\s*(?:second|segund)", sender))
                if not authorized and not system and not sender_tag and two_players and (recent or not require_recent):
                    authorized = self._chat_host_badge(view, y)
                last_host_row = authorized and (recent or not require_recent)
            previous = y + h
            if not last_host_row:
                continue
            title_area = (253, round((y + 10) * scale_y), 266, round(24 * scale_y))
            titles = self._read(view, f"chat-title-{index}", title_area, scale=2, minimum=.35, cache_delta=.45)
            title = " ".join(label for label, _ in titles)
            compact = re.sub(r"[^a-z]", "", _text(title).replace("0", "o"))
            portrait = view[y + h - 66:y + h - 17, x + 53:x + 99].copy()
            recognized_label = compact in CHAT_SUGGESTION_LABELS
            event_label = re.search(r"\b(?:evento|event|mapa|map|modo|mode)\b", _text(title))
            brawler = self.chat_portrait_brawler(portrait) if not recognized_label and not event_label else None
            if recognized_label or brawler is not None:
                point = round((x + 37) * width / 960), round((y + h - 36) * height / 456)
                suggestion = ChatSuggestion(point, portrait, brawler)
        return suggestion

    def chat_portrait_brawler(self, portrait):
        if portrait.shape[:2] != (49, 46):
            return None
        # The blue swap button covers the left of the portrait. Compare two overlapping
        # patches on the visible side, and reject skins that lack a clear catalogue match.
        matches = []
        for y, x, bottom, right, threshold in ((8, 10, 43, 38, .69), (12, 12, 42, 38, .72)):
            sample = portrait[y:bottom, x:right]
            scores = []
            for name, variants in _chat_icon_templates().items():
                best = 0.
                for icon in variants:
                    values = cv2.matchTemplate(icon, sample, cv2.TM_CCOEFF_NORMED)
                    search = values[y - 4:y + 10, x + 2:x + 17]
                    if search.size:
                        best = max(best, float(search.max()))
                scores.append((best, name))
            scores.sort(reverse=True)
            if len(scores) < 2 or scores[0][0] < threshold or scores[0][0] - scores[1][0] < .11:
                return None
            matches.append(scores[0][1])
        return matches[0] if matches[0] == matches[1] and matches[0] in self.brawlers else None

    @staticmethod
    def has_crown(image, side):
        crown = crop_scaled_region(image, (581 if side == "left" else 1345, 166, 60, 50))
        hsv = cv2.cvtColor(crown, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 110, 145), (39, 255, 255))
        contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = crown.shape[:2]
        return any(.29 <= cw / w <= .65 and .18 <= ch / h <= .54 and 1 <= cw / ch <= 2.3
                   for _, _, cw, ch in map(cv2.boundingRect, contours))

    @staticmethod
    def room_signature(image):
        text = crop_scaled_region(image, (1070, 50, 195, 42))
        white = cv2.inRange(cv2.cvtColor(text, cv2.COLOR_BGR2HSV), (0, 0, 175), (179, 85, 255))
        return cv2.resize(white, (64, 16), interpolation=cv2.INTER_AREA)

    @staticmethod
    def same_room(previous, current):
        difference = cv2.absdiff(previous, current)
        # Reject a single different glyph as well as a completely different code.
        return difference.mean() <= 13 and all(group.mean() <= 26 for group in np.array_split(difference, 8, axis=1))

    @staticmethod
    def host_signature(image, side):
        badge = crop_scaled_region(image, SEATS[side])
        white = cv2.inRange(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV), (0, 0, 128), (179, 100, 255))
        signature = cv2.resize(white, (36, 12), interpolation=cv2.INTER_AREA)
        return signature if signature.mean() >= 6 else None

    def crowned_neighbor(self, image):
        sides = [side for side in SEATS if self.has_crown(image, side)]
        return sides[0] if len(sides) == 1 else None

    def invited_team_side(self, image):
        leave = crop_scaled_region(image, (1625, 3, 151, 92))
        red = (mask_ratio(leave, (0, 105, 110), (14, 255, 255))
               + mask_ratio(leave, (165, 108, 110), (179, 255, 255)))
        code = crop_scaled_region(image, (1064, 45, 228, 52))
        if red >= .28 and mask_ratio(code, *WHITE) >= .16 and is_lobby_hud_visible(image, required_anchors=2):
            return self.crowned_neighbor(image)
        return None

    def ready_seat(self, image, side, *, precise=False):
        precise_x = 520 if side == "left" else 1300
        wider_x = 338 if side == "left" else 1140
        area = precise_x, 630, 175, 69
        if precise and mask_ratio(crop_scaled_region(image, area), (0, 0, 177), (179, 87, 255)) < .032:
            return False
        badge = self._read(image, f"team-{side}-ready-inner", area, scale=2, contrast=precise, minimum=.38)
        if not badge and not precise:
            badge = self._read(image, f"team-{side}-ready", (wider_x, 472, 422, 327), contrast=True)
        words = _text(" ".join(label for label, _ in badge))
        return bool(READY.search(words) and not NOT_READY.search(words))

    def confirmed_lobby(self, image, side, code, signature):
        if (not self.same_room(signature, self.room_signature(image))
                or self.invited_team_side(image) != side):
            return None
        controls = self._read(image, "confirmed-ready", (1560, 922, 310, 110), contrast=True, minimum=.43)
        ready = self._named_button(controls, READY_LABELS)
        unready = self._named_button(controls, UNREADY_LABELS)
        if ready is not None:
            button = crop_scaled_region(image, (1532, 914, 345, 121))
            if max(mask_ratio(button, *YELLOW), mask_ratio(button, *GREEN)) < .40:
                return None
        if ready is None and unready is None:
            return None
        height, width = image.shape[:2]
        leave = round(width * .887), round(height * .05)
        return TeamLobby(True, host=True, host_ready=bool(ready and self.ready_seat(image, side, precise=True)),
                         ready_button=ready, unready_button=unready, leave_button=leave, code=code,
                         host_side=side, host_has_crown=True)

    def room_code(self, image):
        area = (1064, 45, 228, 52)
        rows = self._read(image, "team-code", area, contrast=True, scale=4, minimum=.39, min_luma=170)
        match = TEAM_CODE.search(_text(" ".join(label for label, _ in rows)))
        if match is None:
            rows = self._read(image, "team-code-color", area, scale=3.3, minimum=.36)
            match = TEAM_CODE.search(_text(" ".join(label for label, _ in rows)))
        return match.group() if match else None

    @staticmethod
    def result_host_slot(frame, *, trio=False):
        view = cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA)
        layout = sorted(_result_card_layout(view))
        if not layout and trio:
            # In this Trio variant the cards sit lower, below the same Report button.
            report = view[10:38, 694:782]
            if ((report.max(axis=2) <= 99).mean() >= .48 and (report.min(axis=2) >= 175).mean() >= .06):
                layout = [(337, 304), (453, 286), (580, 272)]
        if len(layout) != len(RESULT_PORTRAITS):
            return None
        names = [cv2.copyMakeBorder(view[top:top + 26, left + 4:left + 130], 4, 4, 0, 0,
                                    cv2.BORDER_CONSTANT, value=(16, 16, 16)) for left, top in layout]
        sample = cv2.resize(np.vstack(names), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        entries = extract_all_text_boxes(sample)
        rows = {entry["box"]["center"][1] // 68 for entry in entries
                if entry["confidence"] >= .42 and HOST.fullmatch(_sender(entry["text"]))}
        return int(next(iter(rows))) if len(rows) == 1 else None

    @staticmethod
    def same_result_cards(earlier, result):
        previous, current = (cv2.resize(frame, (960, 456), interpolation=cv2.INTER_AREA) for frame in (earlier, result))
        layout = _result_card_layout(current)
        if not layout or _result_card_layout(previous) != layout:
            return False
        for x, y in layout:
            a = previous[y + 4:y + 75, x + 5:x + 124]
            b = current[y + 4:y + 75, x + 5:x + 124]
            if cv2.absdiff(a, b).mean() > 3:
                return False
        return True

    @staticmethod
    def _result_vote(view, seat):
        if seat is None:
            return None
        x = RESULT_PORTRAITS[seat]
        clock = view[436:450, 681:714]
        glove = view[378:393, x - 23:x - 9].max(axis=2)
        if (mask_ratio(clock, (0, 0, 190), (179, 83, 255)) >= .047
                and np.count_nonzero(glove >= 100) >= 50
                and np.count_nonzero(glove[4:] >= 100) >= 17):
            # The game animates a colored gesture beside the voting portrait.
            # The adjacent dark space stays empty for a teammate who has not voted.
            return "replay"
        decline = view[378:393, x - 11:x + 11]
        red = cv2.inRange(decline, (0, 0, 154), (89, 83, 255))
        _, y, width, height = cv2.boundingRect(red)
        if cv2.countNonZero(red) >= 55 and y >= 2 and 8 <= width <= 14 and 7 <= height <= 13:
            return "leave"
        return None

    def result_controls(self, image, seat=None):
        height, width = image.shape[:2]
        view = cv2.resize(image, (960, 456), interpolation=cv2.INTER_AREA)
        button = view[406:435, 806:927]
        if mask_ratio(button, (94, 105, 130), (127, 255, 255)) < .58:
            return None
        replay_pad = view[391:398, 624:773]
        replay_button = view[405:436, 627:765]
        has_replay = (mask_ratio(replay_pad, (0, 0, 0), (179, 255, 64)) >= .50
                      and mask_ratio(replay_button, *WHITE) >= .055)
        replay = ((round(width * .723), round(height * .923))
                  if has_replay and mask_ratio(replay_button, *YELLOW) >= .50 else None)
        vote = self._result_vote(view, seat) if has_replay else None
        if _result_card_layout(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)):
            return TeamResult("summary", (round(width * .9), round(height * .923)), replay, vote)
        if not has_replay and not find_game_result(image):
            return None
        words = self._read(image, "collab-result-next", (1640, 965, 204, 73), scale=2, minimum=.39, cache_delta=1.2)
        labels = {"avancar", "continuar", "proceed", "continue", "next", "sair", "exit", "leave"}
        proceed = self._named_button(words, labels)
        if proceed is None:
            return None
        leave = self._named_button(words, {"sair", "exit", "leave"})
        return TeamResult("receipt" if leave else "summary", proceed, replay, vote)

    def lobby(self, image, allowed_tag=None, *, read_seats=True):
        if not is_lobby_hud_visible(image, required_anchors=1):
            return None
        control_region = (1390, 870, 530, 205)
        controls = self._read(image, "controls", control_region, contrast=True)
        play_labels = {"jogar", "play"}
        ready = self._named_button(controls, READY_LABELS)
        unready = self._named_button(controls, UNREADY_LABELS)
        play = self._named_button(controls, play_labels)
        if not (ready or unready or play):
            # The neighboring blue Suggest Event button can obscure the reading.
            controls = self._read(image, "controls-inner", (1540, 914, 350, 141), scale=2, minimum=.40)
            ready = self._named_button(controls, READY_LABELS)
            unready = self._named_button(controls, UNREADY_LABELS)
            play = self._named_button(controls, play_labels)
        header = self._read(image, "team-header", (826, 0, 444, 114), contrast=True)
        menu = self._named_button(header, {"codigo da equipe", "codigo de equipe", "team code"})
        leave_area = (1625, 3, 151, 92)
        leave_area_image = crop_scaled_region(image, leave_area)
        red = (mask_ratio(leave_area_image, (0, 105, 110), (14, 255, 255))
               + mask_ratio(leave_area_image, (165, 108, 110), (179, 255, 255)))
        leave = None
        if red >= .21:
            leave = self._named_button(self._read(image, "team-leave-button", leave_area, scale=2.5), LEAVE, wrapped=True)
        header_text = _text(" ".join(label for label, _ in header))
        code = None
        if menu or leave or (ready or unready or play) and red >= .21:
            code = self.room_code(image)
            if code is None and menu and (match := TEAM_CODE.search(header_text)):
                code = match.group()
        if leave is None and code is not None and red >= .27:
            height, width = image.shape[:2]
            leave = round(width * .887), round(height * .05)
        if not is_lobby_hud_visible(image, required_anchors=2) and not ((menu or code) and (ready or unready or leave)):
            return None
        if not (menu or leave or ready or unready or code):
            return TeamLobby(False) if play is not None and is_lobby_play_button_visible(image) else None
        button = crop_scaled_region(image, control_region)
        if ready is not None and max(mask_ratio(button, *GREEN), mask_ratio(button, *YELLOW)) < .20:
            ready = None
        if not read_seats:
            return TeamLobby(True, ready_button=ready, unready_button=unready, leave_button=leave, code=code,
                             team_menu=menu)
        # Seat labels are read separately so another member's Ready state is not
        # attributed to BOT 1. The lower-right local Ready button is outside both.
        seats = []
        for side, x in (("left", 237), ("right", 1170)):
            inner = self._read(image, f"team-{side}-name-inner", SEATS[side], scale=2.5, minimum=.09)
            if not any(HOST.fullmatch(_sender(label)) or PARTIAL_HOST.fullmatch(_sender(label)) for label, _ in inner):
                inner += self._read(image, f"team-{side}-name", (x, 122, 490, 240))
            seats.append(inner)
        seat_text = [[label for label, _ in rows] for rows in seats]
        tags = [_tag(labels) for labels in seat_text]
        matches = [i for i, labels in enumerate(seat_text)
                   if (allowed_tag and tags[i] == allowed_tag) or any(HOST.fullmatch(_sender(label)) for label in labels)]
        if not matches:
            matches = [i for i, (side, labels) in enumerate(zip(SEATS, seat_text))
                       if self.has_crown(image, side) and any(PARTIAL_HOST.fullmatch(_sender(label)) for label in labels)]
        host_index = matches[0] if len(matches) == 1 else None
        host_tag = tags[host_index] if host_index is not None else None
        host = host_index is not None and (host_tag is None or host_tag == allowed_tag)
        host_ready = crown = False
        side = None
        if host:
            names = _text(" ".join(seat_text[host_index]))
            other = _text(" ".join(seat_text[1 - host_index]))
            host = not (LEADER.search(other) and not LEADER.search(names))
            side = tuple(SEATS)[host_index]
            crown = self.has_crown(image, side)
            host_ready = host and self.ready_seat(image, side)
        return TeamLobby(True, host, host_ready, ready, unready, leave, code, menu, host_tag, side, crown)

    def leave_prompt(self, image):
        rows = self._read(image, "team-leave", (540, 306, 850, 458))
        if not any(_text(label).strip("!?") in LEAVE
                   for label, _ in rows):
            return None
        return self._named_button(rows, {"sair", "leave", "confirmar", "confirm"})
