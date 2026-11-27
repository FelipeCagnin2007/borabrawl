"""Read and spend equipped active powers from the Samsung battle HUD."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from brawl_ball_combat import _danger, _effective_hp


_ASSETS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gadget-icons")
_GADGET_CENTER = (749, 400)
_HYPERCHARGE_CENTER = (597, 399)
_Y, _X = np.ogrid[-20:21, -21:22]
_GLYPH = _X ** 2 + _Y ** 2 <= 17 ** 2
_HYPER_Y, _HYPER_X = np.ogrid[-28:29, -28:29]
_HYPER_RADIUS = _HYPER_X ** 2 + _HYPER_Y ** 2
_HYPER_RING = (22 ** 2 <= _HYPER_RADIUS) & (_HYPER_RADIUS <= 28 ** 2)


@dataclass(frozen=True)
class Power:
    key: str
    point: tuple[int, int]
    name: str = ""


def _signature(hsv, area=None, *, minimum=154):
    mask = cv2.inRange(hsv, (31, 130, minimum), (87, 255, 255))
    if area is not None:
        mask[~area] = 0
    x, y, width, height = cv2.boundingRect(mask)
    if min(width, height) < 7:
        return None
    return cv2.resize(mask[y:y + height, x:x + width], (40, 40), interpolation=cv2.INTER_AREA) > 110


@lru_cache(maxsize=256)
def _gadget_reference(identifier):
    request = Request(f"https://cdn.brawlify.com/gadgets/borderless/{identifier}.png",
                      headers={"User-Agent": "Borabrawl"})
    with urlopen(request, timeout=4) as response:
        content = response.read(512_000)
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else _signature(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))


def preload_powers(profile):
    return {name: _ASSETS.submit(_gadget_reference, identifier) for identifier, name in profile.gadgets} if profile else {}


def _gadget(view, references):
    x, y = _GADGET_CENTER
    area = cv2.cvtColor(view[y - 20:y + 21, x - 21:x + 22], cv2.COLOR_RGB2HSV)
    dark_green = cv2.inRange(area, (37, 100, 24), (82, 255, 186))
    if dark_green[_GLYPH].mean() < 62:
        return None
    signature = _signature(area, _GLYPH, minimum=187)
    if signature is None or not references or any(not future.done() for future in references.values()):
        return None
    scores = []
    for name, future in references.items():
        try:
            reference = future.result()
        except (OSError, ValueError, URLError, cv2.error):
            return None
        if reference is None:
            return None
        scores.append(((signature & reference).sum() / (signature | reference).sum(), name))
    scores.sort(reverse=True)
    value, name = scores[0]
    if value >= 0.52 and (len(scores) == 1 or value >= scores[1][0] + 0.09):
        return Power("gadget", _GADGET_CENTER, name)
    return None


def _hypercharge(view):
    x_button, y_button = _HYPERCHARGE_CENTER
    left, top = x_button - 40, y_button - 40
    roi = cv2.cvtColor(view[top:y_button + 41, left:x_button + 41], cv2.COLOR_RGB2HSV)
    purple = cv2.inRange(roi, (132, 110, 149), (172, 255, 255))
    count, _, components, _ = cv2.connectedComponentsWithStats(purple)
    for x, y, width, height, area in components[1:count]:
        if not (34 <= width <= 66 and 33 <= height <= 68 and 0.81 <= width / height <= 1.16):
            continue
        if not 0.25 <= area / (width * height) <= 0.79:
            continue
        cx, cy = x + width // 2, y + height // 2
        point = left + cx, top + cy
        if math.dist(point, _HYPERCHARGE_CENTER) > 6:
            continue
        # A charging button already has a white glyph and a thin purple edge.
        # Only the ready button lights the wide inner ring all the way around.
        ring = roi[cy - 28:cy + 29, cx - 28:cx + 29]
        lit = cv2.inRange(ring, (132, 175, 158), (172, 255, 255))
        if (lit[_HYPER_RING] != 0).mean() < 0.75:
            continue
        glyph = roi[cy - 9:cy + 10, cx - 9:cx + 10]
        white = cv2.inRange(glyph, (0, 0, 183), (179, 103, 255))
        if 0.14 <= cv2.countNonZero(white) / white.size <= 0.62:
            return Power("hypercharge", point)
    return None


class PhonePowers:
    def __init__(self, references=None):
        self.references = references or {}
        self.visible = {}
        self.last = {}
        self.streaks = Counter()
        self.attempted = {}
        self.tries = Counter()
        self.counts = Counter()
        self.equipped_gadget = None
        self.hyper_since = None
        self.frame_seen = None

    def observe(self, frame, level):
        if type(level) is not int or level < 7:
            return ()
        if frame.number == self.frame_seen:
            return ()
        self.frame_seen = frame.number
        view = cv2.resize(frame.raw, (960, 456), interpolation=cv2.INTER_AREA)
        observed = {"gadget": _gadget(view, self.references),
                    "hypercharge": _hypercharge(view) if level >= 11 else None}
        consumed = []
        for key, reading in observed.items():
            previous = self.last.get(key)
            same = ((reading is None and previous is None) or (reading and previous and reading.name == previous.name
                    and math.dist(reading.point, previous.point) <= 4))
            self.streaks[key] = self.streaks[key] + 1 if same else 1
            self.last[key] = reading
            if self.streaks[key] < 2:
                continue
            was_ready = self.visible.get(key) is not None
            self.visible[key] = reading
            if reading:
                if not was_ready:
                    self.counts[f"{key}_ready"] += 1
                if key == "gadget":
                    self.equipped_gadget = reading.name
                if key in self.attempted and frame.timestamp - self.attempted[key][0] > 1.25:
                    self.counts[f"{key}_unconfirmed"] += 1
                    del self.attempted[key]
            else:
                self.tries[key] = 0
            if reading is None and key in self.attempted:
                attempted_at, accepted = self.attempted[key]
                elapsed = frame.timestamp - attempted_at
                if elapsed < 0:
                    continue
                if accepted and elapsed <= 1.1:
                    self.counts[f"{key}_consumed"] += 1
                    consumed.append(key)
                    if key == "hypercharge":
                        self.hyper_since = frame.timestamp
                del self.attempted[key]
        return tuple(consumed)

    def ready(self, key):
        if key not in self.attempted and self.streaks[key] >= 2 and self.tries[key] < 2:
            return self.visible.get(key)
        return None

    def cast(self, controller, power):
        x, y = power.point
        sent = controller.click(x * controller.width / 960, y * controller.height / 456, delay=0.025)
        self.tries[power.key] += 1
        self.attempted[power.key] = time.time(), sent
        self.counts[f"{power.key}_gestures" if sent else f"{power.key}_errors"] += 1
        return sent

    def waiting_for_hypercharge(self, now):
        sent = self.attempted.get("hypercharge")
        return bool(sent and sent[1] and now - sent[0] < 0.42)


def gadget_use(name, view, action, tile, clear, path_clear):
    own, enemies = view.own, view.enemies
    health = own.fraction or 0
    nearest = min(enemies, key=lambda rival: math.dist(own.position, rival.position), default=None)
    if nearest is None or nearest.shield or not health:
        return False
    distance = math.dist(own.position, nearest.position) / tile
    line = clear(own.position, nearest.position)
    fires = action.action in {"attack", "charge", "stream"}
    threat = line and distance <= 4 and nearest.ammo != (0, 0)
    if name == "Asteroid Belt":
        return threat and bool(nearest.profiles) and (action.retreat or health < 0.76) and all(
            profile.attack.reach > 3.0 for profile in nearest.profiles
        )
    if name in {"Suplex Supplement", "Fast Forward", "Flying Hook"}:
        if (name == "Suplex Supplement" and fires and action.target is not None and own.ammo and own.ammo[0] >= 1
                and math.dist(action.target, nearest.position) <= tile * 1.45
                and (action.reason.startswith("Finalizando")
                     or nearest.fraction is not None and nearest.fraction <= 0.25)):
            # Preserve a direct hit on a wounded target instead of moving it behind El Primo.
            return False
        return (not action.retreat and 0.64 <= health and 1.1 <= distance <= 3.35 and line
                and not own.ammo == (0, 0) and nearest.super not in {"ready", "aiming"}
                and len(enemies) == 1 and path_clear(own.position, nearest.position))
    if name == "Hardcore":
        if not threat:
            return False
        if health <= 0.60:
            return True
        if action.retreat and own.ammo == (0, 0):
            pressure, charged = _danger(own.position, own, enemies, tile, clear)
            return charged or pressure >= _effective_hp(own) * 0.50
        return False
    if name in {"Tuning Fork", "Herbal Tonic", "Chill Pill", "T-Bone Missile"}:
        return (health <= 0.60 and threat) or (name in {"Tuning Fork", "Herbal Tonic"} and threat and any(
            ally.fraction is not None and ally.fraction < 0.50 and math.dist(own.position, ally.position) <= tile * 2.6
            for ally in view.allies))
    if name == "Speedloader":
        return threat and own.ammo is not None and own.ammo[1] <= 1 and not action.retreat
    if name in {"Tar Barrel", "Recoiling Rotator", "Sticky Syrup Mixer", "Fidget Spinner", "Heat Ejector"}:
        return distance <= 2.65 and line and (fires or action.retreat)
    if name == "Lets Fly":
        return health >= 0.65 and not action.retreat and not fires and 3 <= distance <= 6 and own.super == "unready"
    if name in {"Extra Credits", "Clay Pigeons", "Silver Bullet", "Satchel Charge", "Poison Puddles", "Najia Jar"}:
        return fires and (line or name in {"Satchel Charge", "Poison Puddles"}) and (not action.retreat or threat)
    if name == "Rotten Banana":
        return health >= 0.86 and fires and distance <= 2.7 and not action.retreat
    return False
