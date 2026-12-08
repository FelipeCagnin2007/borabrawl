"""Read combat cues from distinct USB frames and associate them with visible players."""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from pathlib import Path
import re

import cv2
import numpy as np

from brawl_ball import HEIGHT, WIDTH, has_brawl_ball_scoreboard
from brawl_ball_catalog import POWER_LEVELS, at_power, brawler_key


_CUBE_HEALTH = 400
_CAMERA_SHAPE = (240, 114)
_CAMERA_MASK = np.zeros((_CAMERA_SHAPE[1], _CAMERA_SHAPE[0]), np.uint8)
_CAMERA_MASK[18:95, 39:202] = 255
_CAMERA_MASK[72:95, 145:202] = 0
_CAMERA_MASK[51:78, 179:202] = 0


@dataclass(frozen=True)
class Hud:
    health: float
    digits: np.ndarray = field(repr=False, compare=False)
    ammo: tuple[float, float] | None = None


@dataclass(frozen=True)
class Fighter:
    position: tuple[float, float]
    profiles: tuple = ()
    levels: tuple = POWER_LEVELS
    health: tuple[float, float] | None = None
    fraction: float | None = None
    ammo: tuple[float, float] | None = None
    super: str = "unknown"
    velocity: tuple[float, float] = (0, 0)
    shield: bool = False
    cubes: int = 0
    last_attack_age: float | None = None
    taking_damage: bool = False
    track_id: int | None = None
    turn_age: float | None = None

    def maximum_health(self, profile, level):
        return at_power(profile.health, level) + _CUBE_HEALTH * self.cubes

    @property
    def damage_multiplier(self):
        return 1 + 0.10 * self.cubes


@dataclass(frozen=True)
class CombatFrame:
    own: Fighter
    enemies: tuple[Fighter, ...]
    allies: tuple[Fighter, ...]
    score: tuple[int, int] | None
    seconds: int | None


def _ammo_under_bar(view, x, y, width, capacity, stream, *, rage_meter=False):
    if not 0 < capacity <= 100:
        return None
    if capacity == 1 and not stream:
        # The single slot occupies the center of the health bar.
        cell_width = min(width, 16)
        x += (width - cell_width) // 2
        width = cell_width
    strip = view[y + 3:y + 14, x:x + width]
    if not strip.size:
        return None
    hsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
    h, s, v = np.moveaxis(hsv, 2, 0)
    orange = (h >= 2) & (h <= 32) & (s > 80) & (v >= 130)
    if rage_meter:
        orange &= (h < 21) | (strip[..., 1] < 177)
    dark = (v < 140) & ((s < 145) | (h >= 86))
    black = v < 85
    red = ((h < 2) | (h >= 153)) & (s >= 105) & (v >= 155)
    best = None
    empty_bar = False
    for top in range(len(h) - 2):
        colored = orange[top:top + 3].sum(axis=0) >= 2
        backing = dark[top:top + 3].sum(axis=0) >= 2
        if (colored | backing).mean() < 0.70 or red[top:top + 3].mean() > 0.23:
            continue
        above, below = max(0, top - 1), min(top + 3, len(h) - 1)
        fill_ratio = colored.mean()
        if fill_ratio < 0.10:
            # Dark grass and sprites under the HUD are not a reading of zero ammo.
            # An empty bar still needs a visible horizontal boundary.
            empty_bar |= (black[top:top + 3].mean() >= 0.84
                          and (max(v[above].mean(), v[below].mean()) - v[top:top + 3].mean()) >= 22)
            continue
        border = dark[above].mean() + dark[below].mean()
        score = (colored | backing).mean() + fill_ratio * 1.15 + 0.28 * border
        if best is None or score > best[0]:
            best = score, colored
    if best is None:
        return (0.0, 0.0) if empty_bar else None
    fill = best[1]
    if stream or capacity > 6:
        fraction = float(fill.mean())
        return float(max(0, math.floor((fraction - 0.045) * capacity))), float(min(capacity, math.ceil((fraction + 0.045) * capacity)))
    cells = np.array_split(fill, capacity)
    coverage = [cell[1:-1].mean() if len(cell) > 2 else cell.mean() for cell in cells]
    return float(sum(percent >= 0.77 for percent in coverage)), float(sum(percent >= 0.58 for percent in coverage))


def read_fighter_hud(view, position, team, *, capacity=0, stream=False, rage_meter=False):
    """Find the filled and empty portions of the bar under white HP digits."""
    x, y = map(round, position)
    if not 35 <= x < WIDTH - 35 or not 77 <= y < HEIGHT - 3:
        return None
    own = team == "own"
    left = x - 32
    top = max(0, y - (92 if own else 76))
    crop = view[top:y - 20, left:x + 33]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h, s, v = np.moveaxis(hsv, 2, 0)
    red = (h <= 13) | (h >= 164)
    green = (h >= 40) & (h <= 91)
    blue = (h >= 79) & (h <= 115)
    colors = {"own": green | red | ((h >= 15) & (h <= 39)), "enemy": red, "ally": blue}
    color = colors[team] & (s >= 88) & (v >= 145)
    white = (s < 78) & (v >= 173)
    dark = v < 123
    best = None
    rows = range(max(18, y - top - 70), y - top - 26) if own else range(23, 47)
    expected_row = y - top - 48 if own else 37
    green_bar = green & (s >= 88) & (v >= 145) if own else None
    for row in rows:
        digits = white[row - 12:row - 2, 15:50]
        if np.count_nonzero(digits) < 17:
            continue
        # Require the bright local nameplate above the digits. Tinted field pixels
        # can otherwise make a red or orange ammo row look like a full health bar.
        if own and green_bar[row - 18:row - 9, 10:55].sum() < 18:
            continue
        body = color[row - 1:row + 2].sum(axis=0) >= 2
        green_fill = green_bar[row - 1:row + 2].sum(axis=0) >= 2 if own else None
        # Effects can shorten the detected body box. Nearer rows need clear green fill to exclude ammo.
        if own and row >= y - top - 35 and green_fill.sum() < 15:
            continue
        backing = dark[row - 1:row + 2].sum(axis=0) >= 2
        border = dark[row + 2:row + 5].any(axis=0)
        for start in (6, 8, 10, 12, 14):
            end = start + 45
            fill, empty = body[start:end], backing[start:end]
            if fill[:9].sum() < 2 or (fill | empty).sum() < 33:
                continue
            first = int(fill.argmax())
            holes = np.flatnonzero(~fill[first:-2] & ~fill[first + 1:-1] & ~fill[first + 2:])
            stop = first + int(holes[0]) if holes.size else len(fill)
            if stop - first < 3 or fill[stop:].sum() > 7 or empty[stop:].sum() < (45 - stop) * 0.55:
                continue
            outline = int(border[start:end].sum())
            if outline < 27:
                continue
            score = (fill | empty).sum() + 0.28 * outline - 0.65 * abs(row - expected_row) - 0.55 * abs(start - 10)
            if green_fill is not None:
                score += 0.30 * green_fill[start:end].sum()
            if best is None or score > best[0]:
                best = score, row, start, min(1.0, (stop - first) / 41)
    if best is None:
        return None
    _, row, start, hp = best
    digits = crop[row - 12:row - 2, 13:52].copy()
    ammo_row = min(top + row, y - 46) if rage_meter else top + row
    ammo = (_ammo_under_bar(view, left + start, ammo_row, 45, capacity, stream, rage_meter=rage_meter)
            if team == "own" else None)
    return Hud(hp, digits, ammo)


def _cube_badge_digits(view, position):
    x, y = map(round, position)
    if not 36 <= x < WIDTH - 36 or not 106 <= y < HEIGHT:
        return None
    crop = cv2.cvtColor(view[y - 105:y - 34, x - 35:x + 35], cv2.COLOR_RGB2HSV)
    icon = cv2.inRange(crop, (18, 65, 134), (50, 255, 255))
    _, _, components, _ = cv2.connectedComponentsWithStats(icon)
    for left, top, width, height, area in components[1:]:
        if not (8 <= left <= 28 and 8 <= width <= 17 and 8 <= height <= 17
                and 0.49 <= area / (width * height) <= 0.87):
            continue
        digits = crop[max(0, top - 1):top + height + 2, left + width + 3:left + width + 25]
        if not digits.size:
            continue
        green = cv2.inRange(digits, (39, 120, 150), (83, 255, 255))
        digit_x, digit_y, digit_width, digit_height = cv2.boundingRect(green)
        if 3 <= digit_width <= 18 and 7 <= digit_height <= 14 and cv2.countNonZero(green) >= 19:
            return green[digit_y:digit_y + digit_height, digit_x:digit_x + digit_width]
    return None


def _single_cube_digit(mask):
    return mask is not None and mask.shape[1] < mask.shape[0] and mask.shape[1] <= 9


def _cube_loadout(profiles, levels, full_health, known_count):
    candidates = []
    for profile in profiles:
        for level in levels:
            extra = full_health - at_power(profile.health, level)
            count = round(extra / _CUBE_HEALTH)
            if count >= 0 and (not known_count or count == known_count) and abs(extra - count * _CUBE_HEALTH) <= 5:
                candidates.append((count, profile, level))
    if not candidates:
        return None
    cubes = min(count for count, _, _ in candidates)
    if cubes == 0:
        return None
    forms = tuple(profile for profile in profiles if any(count == cubes and form == profile for count, form, _ in candidates))
    levels = tuple(sorted({level for count, _, level in candidates if count == cubes}))
    return cubes, forms, levels


_ANGLES = np.linspace(0, 2 * np.pi, 40, endpoint=False)
_RING_RADII = np.array((17, 19, 21, 23, 25, 31, 33, 35, 37, 39, 41, 43))[:, None]
_OFFSETS = np.array([(dx, dy) for dx in (-3, 0, 3) for dy in (0, 4, 8, 12)])
_RING_X = np.rint(_RING_RADII * np.cos(_ANGLES)).astype(int) + _OFFSETS[:, 0, None, None] + 47
_RING_Y = np.rint(0.77 * _RING_RADII * np.sin(_ANGLES)).astype(int) + _OFFSETS[:, 1, None, None] + 36


def has_respawn_countdown(view):
    """Confirm the centered countdown digit below the two-line respawn banner."""
    title = cv2.inRange(view[153:183, 414:589], (197, 197, 197), (255, 255, 255))
    if (np.count_nonzero(title, axis=0) >= 3).sum() < 56:
        return False
    digit = cv2.inRange(view[182:205, 489:521], (197, 197, 197), (255, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(digit, connectivity=8)
    return any(9 <= x <= 15 and 2 <= y <= 7 and 6 <= width <= 13 and 13 <= height <= 18 and area >= 42
               for x, y, width, height, area in stats[1:])


def read_enemy_super(view, position):
    x, y = map(round, position)
    if not 47 <= x < WIDTH - 47 or not 37 <= y < HEIGHT - 47:
        return "unknown"
    crop = view[y - 36:y + 48, x - 47:x + 48]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h, s, v = np.moveaxis(hsv[_RING_Y, _RING_X], -1, 0)
    red = ((h <= 13) | (h >= 154)) & (s >= 105) & (v >= 128)
    yellow = (h >= 18) & (h <= 39) & (s >= 120) & (v >= 192)

    def wrapped(mask, minimum):
        quadrants = np.roll(mask, 5, axis=-1).reshape(*mask.shape[:2], 4, 10).sum(axis=-1)
        # The sprite often covers the top. The sides and front must still form an arc.
        return (quadrants[..., :3].min(axis=-1) >= 3) & (quadrants.sum(axis=-1) >= minimum)

    ground = wrapped(red[:, :5], 18).any(axis=-1)
    if (ground & wrapped(yellow[:, 5:], 23).any(axis=-1)).any():
        return "aiming"
    if (ground & wrapped(red[:, 5:], 22).any(axis=-1)).any():
        return "ready"
    if ground.any():
        return "unready"
    return "unknown"


def _shield_visible(view, position):
    x, y = map(round, position)
    if not 27 <= x < WIDTH - 27 or not 44 <= y < HEIGHT - 10:
        return False
    crop = cv2.cvtColor(view[y - 44:y + 11, x - 27:x + 28], cv2.COLOR_RGB2HSV)
    bright = cv2.inRange(crop, (17, 75, 222), (39, 245, 255))
    return bool(bright[10:42, :10].mean() > 47 and bright[10:42, -10:].mean() > 47
                and (bright[:8, :].mean() > 35 or bright[-8:, :].mean() > 35))


def _hostile_muzzle(view, position):
    x, y = map(round, position)
    if not 28 <= x < WIDTH - 28 or not 34 <= y < HEIGHT - 10:
        return None
    strip = cv2.cvtColor(view[y - 34:y - 5, x - 28:x + 29], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(strip, (157, 150, 236), (179, 255, 255))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    hits = [tuple(centers[i] + (x - 28, y - 34)) for i in range(1, count)
            if 11 <= stats[i, 4] <= 44 and 2 <= stats[i, 2] <= 10 and 2 <= stats[i, 3] <= 10]
    return hits[0] if len(hits) == 1 else None


@lru_cache(maxsize=1)
def _auxiliary_detector():
    from detect import Detect

    detector = Detect("models/brawlersInGame.onnx", model_tag="brawl_ball_identity", preferred_device="cpu")
    names = ast.literal_eval(detector.model.get_modelmeta().custom_metadata_map["names"])
    detector.classes = [names[i] for i in range(len(names))]
    return detector


def _identities(view, candidates):
    detections = _auxiliary_detector().detect_objects(view, conf_tresh=0.65)
    aliases = {"primo": "elprimo", "cordelious": "cordelius"}
    identities = {}
    for name, boxes in detections.items():
        key = brawler_key(name)
        key = aliases.get(key, key)
        if key in candidates:
            identities.setdefault(key, []).extend(boxes)
    return identities


@lru_cache(maxsize=1)
def _icon_descriptors():
    icons = Path(__file__).resolve().parent / "api" / "assets" / "brawler_icons"
    orb = cv2.ORB_create(nfeatures=140, edgeThreshold=9, fastThreshold=9)
    matches = {}
    for path in icons.glob("*.png"):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            _, descriptor = orb.detectAndCompute(cv2.resize(gray, (132, 132)), None)
            if descriptor is not None:
                matches[path.stem] = descriptor
    return matches


def _intro_roster(view):
    orb = cv2.ORB_create(nfeatures=200, edgeThreshold=9, fastThreshold=9)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = set()
    for left, top, right, bottom in ((278, 27, 471, 174), (477, 20, 685, 169), (691, 14, 871, 158)):
        gray = cv2.cvtColor(view[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
        _, card = orb.detectAndCompute(gray, None)
        if card is None or len(card) < 12:
            continue
        scores = []
        for name, icon in _icon_descriptors().items():
            pairs = matcher.knnMatch(icon, card, k=2)
            scores.append((sum(len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance for pair in pairs), name))
        scores.sort(reverse=True)
        if len(scores) >= 2 and scores[0][0] >= 9 and scores[0][0] >= scores[1][0] + 4:
            matches.add(scores[0][1])
    return matches


def _number_mask(pixels):
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 0, 156), (179, 87, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    valid = (stats[:, cv2.CC_STAT_AREA] >= 4) & (stats[:, cv2.CC_STAT_HEIGHT] >= 3)
    valid[0] = False
    return (valid[labels] * 255).astype(np.uint8)


def _score_digit(pixels):
    mask = _number_mask(pixels)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    options = [i for i in range(1, count) if 3 <= stats[i, 2] <= 15 and 10 <= stats[i, 3] <= 23
               and 6 <= centers[i, 1] <= pixels.shape[0] - 5]
    if not options:
        return None
    best = max(options, key=lambda i: stats[i, 4])
    x, y, width, height, _ = stats[best]
    character = (labels[y:y + height, x:x + width] == best).astype(np.uint8)
    _, hierarchy = cv2.findContours(character, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and (hierarchy[0, :, 3] >= 0).any():
        return 0
    # The first goal briefly enlarges the 1. Its right-aligned stem still
    # reaches the bottom, unlike the wide foot of the 2.
    foot = character[height * 3 // 4:-1].sum(axis=1)
    if np.median(foot) <= width * 0.73:
        stem = character[height // 3:-1]
        leading_edges = stem.argmax(axis=1)
        if width / height <= 0.65 and np.ptp(leading_edges) <= 1:
            return 1
        return None
    return 2


def _read_hud_numbers(view, patches, cube_patches=()):
    from utils import get_ocr_reader

    if not patches and not cube_patches and view is None:
        return {}, None, None
    reader = get_ocr_reader()

    def read(pixels, alphabet, *, invert=False):
        bright = np.flatnonzero((pixels >= 165).any(axis=0))
        if not len(bright):
            return "", 0.0
        fitted = pixels[:, max(0, bright[0] - 1):bright[-1] + 2]
        fitted = cv2.copyMakeBorder(fitted, 1, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        if invert:
            fitted = cv2.bitwise_not(fitted)
        found = reader.recognize(cv2.resize(fitted, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                                 allowlist=alphabet)
        return (found[0][1], found[0][2]) if found else ("", 0.0)

    result = {}
    for track, pixels in patches:
        mask = cv2.inRange(pixels, (155, 155, 155), (255, 255, 255))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] <= 2:
                mask[labels == component] = 0
        _, _, width, height = cv2.boundingRect(mask)
        if not 9 <= width <= 34 or height < 5:
            continue
        digits, confidence = read(mask, "0123456789")
        if confidence < 0.62:
            digits, confidence = read(mask, "0123456789", invert=True)
        if (confidence >= 0.62 and re.fullmatch(r"\d{2,5}", digits)
                and 4 * len(digits) - 1 <= width <= 7.6 * len(digits) + 1):
            if 25 <= int(digits) <= 30000:
                result[track] = int(digits)
    for track, mask in cube_patches:
        if not _single_cube_digit(mask):
            continue  # joined two-digit counts are resolved from maximum health
        source = cv2.copyMakeBorder(mask, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
        source = cv2.resize(source, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        readings = reader.recognize(source, allowlist="123456789")
        if readings and readings[0][2] >= 0.79 and re.fullmatch(r"[1-9]", readings[0][1]):
            result[track, "cubes"] = int(readings[0][1])
    if view is None:
        return result, None, None
    left = _score_digit(view[9:35, 65:105])
    right = _score_digit(view[7:38, 847:899])
    score = (left, right) if left is not None and right is not None else None
    gray = cv2.cvtColor(view[15:31, 482:525], cv2.COLOR_RGB2GRAY)
    clock, confidence = read(gray, "0123456789:")
    match = re.fullmatch(r"([012]):?([0-5][0-9])", clock) if confidence >= 0.68 else None
    return result, score, (60 * int(match[1]) + int(match[2]) if match else None)


_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brawl-ball-hud")


def _camera_translation(before, after):
    """Measure scrolling from corners across the arena, outside the controls."""
    points = cv2.goodFeaturesToTrack(before, maxCorners=48, qualityLevel=0.055, minDistance=6,
                                     mask=_CAMERA_MASK, blockSize=5)
    if points is None or len(points) < 8:
        return None
    tracked, valid, errors = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(17, 17), maxLevel=2)
    good = (valid[:, 0] != 0) & (errors[:, 0] < 20)
    starts = points[good, 0]
    shifts = tracked[good, 0] - starts
    if len(shifts) < 8:
        return None
    typical = np.median(shifts, axis=0)
    agreeing = np.linalg.norm(shifts - typical, axis=1) <= 1.20
    if np.count_nonzero(agreeing) < 8 or agreeing.mean() < 0.68:
        return None
    anchors = starts[agreeing]
    if np.ptp(anchors[:, 0]) < 60 or np.ptp(anchors[:, 1]) < 25:
        return None
    dx, dy = np.median(shifts[agreeing], axis=0)
    return float(dx * WIDTH / _CAMERA_SHAPE[0]), float(dy * HEIGHT / _CAMERA_SHAPE[1])


@dataclass
class Track:
    id: int
    position: tuple[float, float]
    seen: float
    velocity: tuple[float, float] = (0, 0)
    profile: object = None
    fraction: float | None = None
    number: tuple[int, float, float] | None = None
    full_hp: int | None = None
    full_candidate: int | None = None
    cube_candidate: tuple[int, float] | None = None
    cubes: tuple[int, float] | None = None
    super: str = "unknown"
    pending_super: str = "unknown"
    muzzle: tuple[float, float] | None = None
    shots: list = field(default_factory=list)
    field_offset: tuple[float, float] = (0, 0)
    number_requested_at: float = float("-inf")
    last_turn: float | None = None


class CombatVision:
    def __init__(self, catalog):
        self.catalog = catalog
        self.pending = None
        self.generation = 0
        self.last_id = 0
        self.reset()

    def reset(self, *, keep_roster=False):
        self.generation += 1
        self.tracks = {}
        self.next_track = 1
        self.own = Track(0, (0, 0), 0)
        self.roster = self.roster if keep_roster else set()
        self.last_numbers = self.last_identity = 0
        self.score, self.seconds, self.clock_at = None, None, 0
        self.ammo = None
        self.ammo_seen = 0
        self.own_health_seen = float("-inf")
        self.own_damage_seen = float("-inf")
        self.field_frame = None
        self.field_offset = (0, 0)
        self.prepared_field = None
        self.field_epoch = 0

    def observe_intro(self, raw, now):
        if self.pending is not None:
            self.collect(now)
        if self.pending is not None or self.roster or now - self.last_identity < 2:
            return
        view = cv2.resize(raw, (WIDTH, HEIGHT))
        header = cv2.cvtColor(view[41:134, 310:847], cv2.COLOR_RGB2HSV)
        red = ((header[..., 0] < 12) | (header[..., 0] > 165)) & (header[..., 1] > 130)
        if red.mean() > 0.35 and not has_brawl_ball_scoreboard(view):
            self.last_identity = now
            self.pending = (self.generation, "intro", now, (), _WORKER.submit(_intro_roster, view))

    def collect(self, now):
        if self.pending is None or not self.pending[-1].done():
            return
        generation, job, stamp, positions, future = self.pending
        self.pending = None
        if generation != self.generation or now - stamp > 2:
            return
        try:
            result = future.result()
        except (OSError, ValueError, RuntimeError, cv2.error):
            return
        if job == "intro":
            self.roster = {profile.id for name in result if (profile := self.catalog.get(name))}
        elif job == "identity":
            maximum_motion = min(170, max(68, (now - stamp) * 145 + 20))
            for track_id, position, camera in positions:
                track = self.tracks.get(track_id)
                if track is None:
                    continue
                synchronized = tuple(value + current - previous
                                     for value, current, previous in zip(position, track.field_offset, camera))
                if math.dist(track.position, synchronized) > maximum_motion:
                    continue
                profiles = {self.catalog.get(name) for name, boxes in result.items() for x1, y1, x2, y2 in boxes
                            if x1 - 13 <= position[0] <= x2 + 13 and y1 <= position[1] <= y2 + 18}
                profiles.discard(None)
                if len(profiles) > 1 and self.roster:
                    profiles = {profile for profile in profiles if profile.id in self.roster}
                if len(profiles) == 1:
                    track.profile = profiles.pop()
        else:
            numbers, score, seconds = result
            for key, fraction in positions:
                track = self.own if key == 0 else self.tracks.get(key)
                if track is None:
                    continue
                if key in numbers:
                    track.number = (numbers[key], fraction, stamp)
                    if fraction >= 0.96:
                        if track.full_candidate == numbers[key]:
                            track.full_hp = numbers[key]
                        track.full_candidate = numbers[key]
                if count := numbers.get((key, "cubes")):
                    previous = track.cube_candidate
                    if track.cubes and track.cubes[0] != count:
                        track.cubes = None
                    if previous and previous[0] == count and 0 < stamp - previous[1] <= 2.5:
                        track.cubes = count, stamp
                    track.cube_candidate = count, stamp
            if score is not None and (self.score is None or all(a >= b for a, b in zip(score, self.score))):
                self.score = score
            if seconds is not None:
                self.seconds, self.clock_at = seconds, stamp

    def _observe_camera(self, view, scale, now):
        gray = cv2.cvtColor(cv2.resize(view, _CAMERA_SHAPE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        previous, self.field_frame = self.field_frame, (gray, now)
        if previous is None or not self.tracks or not 0.035 <= now - previous[1] <= 0.46:
            return
        motion = _camera_translation(previous[0], gray)
        if motion and 0.8 <= math.hypot(*motion) <= 260 * (now - previous[1]) + 4:
            self.field_offset = tuple(old + shift / factor for old, shift, factor in zip(self.field_offset, motion, scale))

    def _screen_position(self, track):
        return tuple(point + current - old
                     for point, current, old in zip(track.position, self.field_offset, track.field_offset))

    def prepare_field(self, frame):
        """Align the wall scan and combat tracks before either consumes this frame."""
        view = cv2.resize(frame.raw, (WIDTH, HEIGHT))
        scale = WIDTH / frame.game.shape[1], HEIGHT / frame.game.shape[0]
        gray = cv2.cvtColor(cv2.resize(view, _CAMERA_SHAPE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        previous = self.field_frame
        if previous is None:
            self.field_frame = gray, frame.timestamp
        elif frame.timestamp - previous[1] >= .022:
            self.field_frame = gray, frame.timestamp
            elapsed = frame.timestamp - previous[1]
            motion = _camera_translation(previous[0], gray) if elapsed <= .46 else None
            if motion is not None and math.hypot(*motion) <= (260 * elapsed + 4):
                if math.hypot(*motion) >= .8:
                    self.field_offset = tuple(old + delta / factor for old, delta, factor in zip(self.field_offset, motion, scale))
            elif elapsed > .46 or cv2.absdiff(previous[0], gray).mean() > 3.0:
                self.field_epoch += 1
                self.field_offset = (0, 0)
                self.tracks.clear()
        self.prepared_field = frame.number, view
        return self.field_offset, (frame.geometry, self.generation, self.field_epoch)

    def recent_enemy_motion(self, now):
        return tuple((self._screen_position(track), track.velocity) for track in self.tracks.values()
                     if 0 < now - track.seen <= 0.34)

    def _associate(self, positions, now):
        self.tracks = {key: track for key, track in self.tracks.items() if now - track.seen <= 0.65}
        available = dict(self.tracks)
        previous_positions = {key: self._screen_position(track) for key, track in available.items()}
        tracks = []
        for position in positions:
            ranking = sorted((math.dist(previous_positions[key], position), key) for key in available)
            if ranking and ranking[0][0] <= 68 and (len(ranking) == 1 or ranking[1][0] - ranking[0][0] > 13):
                track_id = ranking[0][1]
                track = available.pop(track_id)
                delta = max(0.045, now - track.seen)
                if delta > 0.42:
                    track.velocity = (0, 0)
                    track.shots.clear()
                    track.last_turn = None
                else:
                    measured = tuple((new - prev) / delta for new, prev in zip(position, previous_positions[track_id]))
                    turning = (math.hypot(*measured) >= 36 and math.hypot(*track.velocity) >= 30
                               and sum(old * new for old, new in zip(track.velocity, measured)) < 0)
                    weight = 0.74 if turning else 0.45
                    if turning:
                        track.last_turn = now
                    track.velocity = tuple((1 - weight) * old + weight * new for old, new in zip(track.velocity, measured))
            else:
                track = Track(self.next_track, position, now)
                self.tracks[self.next_track] = track
                self.next_track += 1
            track.position, track.seen, track.field_offset = position, now, self.field_offset
            tracks.append(track)
        return tracks

    def _fighter(self, track, now, own_level=None, *, shield=False, cube_badge=None,
                 use_observed_maximum=False):
        profiles = self.catalog.forms(track.profile)
        legal_levels = (own_level,) if own_level in POWER_LEVELS else POWER_LEVELS
        cubes = track.cubes[0] if _single_cube_digit(cube_badge) and track.cubes and now - track.cubes[1] <= 2.4 else 0
        cube_loadout = (_cube_loadout(profiles, legal_levels, track.full_hp, cubes)
                        if cube_badge is not None and track.full_hp else None)
        if cube_loadout:
            cubes, profiles, levels = cube_loadout
        else:
            base_health = track.full_hp if cube_badge is None else None
            if len(profiles) > 1 and base_health:
                matches = tuple(profile for profile in profiles if any(
                    abs(at_power(profile.health, level) - base_health) <= 5 for level in legal_levels
                ))
                profiles = matches or profiles
            levels = (own_level,) if own_level in POWER_LEVELS else tuple(sorted({
                level for profile in profiles for level in profile.possible_levels(base_health)
            })) or POWER_LEVELS
        maximums = tuple(at_power(profile.health, level) + _CUBE_HEALTH * cubes for profile in profiles for level in levels)
        if not maximums and use_observed_maximum and track.full_hp:
            maximums = (track.full_hp,)
        fraction = track.fraction
        health = None
        if track.number is not None and fraction is not None:
            value, prior, stamp = track.number
            if now - stamp <= 1.05 and abs(fraction - prior) <= 0.07:
                if ((cube_badge is not None and not cubes) or not maximums
                        or any(abs(value - fraction * maximum) <= maximum * 0.14 for maximum in maximums)):
                    uncertainty = 0.12 if profiles else 0.23
                    health = (value * (1 - uncertainty), value * (1 + uncertainty))
        if health is None and fraction is not None and maximums:
            margin = 0.07 if profiles else 0.12
            health = (max(0, fraction - margin) * min(maximums), min(1, fraction + margin) * max(maximums))
        ammo = None
        last_attack_age = None
        if profiles:
            ceiling = max(p.ammo for p in profiles)
            reload = min((p.reload for p in profiles if p.reload), default=None)
            if reload and len(track.shots) >= 2:
                recent = [stamp for stamp in track.shots if now - stamp < reload]
                ammo = (0, max(1, ceiling - max(0, len(recent) - 1)))
                elapsed = now - track.shots[-1]
                if 0 <= elapsed <= 0.9:
                    last_attack_age = elapsed
        return Fighter(track.position, profiles, levels, health, fraction, ammo, track.super, track.velocity,
                       shield, cubes, last_attack_age, track_id=track.id,
                       turn_age=now - track.last_turn if track.last_turn is not None else None)

    def observe(self, phone_frame, own, enemies, allies, profile, power, own_super, *, trio=False):
        now = phone_frame.timestamp
        if phone_frame.number == self.last_id:
            return None
        self.last_id = phone_frame.number
        self.collect(now)
        prepared = self.prepared_field is not None and self.prepared_field[0] == phone_frame.number
        view = self.prepared_field[1] if prepared else cv2.resize(phone_frame.raw, (WIDTH, HEIGHT))
        scale = (WIDTH / phone_frame.game.shape[1], HEIGHT / phone_frame.game.shape[0])
        def to_view(point):
            return point[0] * scale[0], point[1] * scale[1]

        self.own.position, self.own.seen, self.own.profile = own, now, profile
        self.own.super = own_super if isinstance(own_super, str) else "ready" if own_super else "unready"
        own_position = to_view(own)
        own_hud = read_fighter_hud(
            view, own_position, "own", capacity=profile.ammo if profile else 0,
            stream=bool(profile and profile.attack.stream), rage_meter=bool(profile and profile.id == 16000051),
        )
        own_badge = _cube_badge_digits(view, own_position) if trio and own_hud is not None else None
        if own_hud:
            previous_health = self.own.fraction
            if (previous_health is not None and now - self.own_health_seen <= 0.55
                    and previous_health - own_hud.health >= 0.12):
                self.own_damage_seen = now
            self.own.fraction, self.own_health_seen = own_hud.health, now
            if own_hud.ammo is not None:
                self.ammo, self.ammo_seen = own_hud.ammo, now
        elif now - self.own_health_seen > 0.42 or (self.own.fraction or 0) > 0.73:
            # A short hit effect can cover a wounded brawler's bar.
            self.own.fraction = None
        if not prepared:
            self._observe_camera(view, scale, now)
        tracks = self._associate(enemies, now)
        readings = [(0, own_hud)] if own_hud else []
        badges = {0: own_badge} if own_badge is not None else {}
        fighters = []
        for track in tracks:
            position = to_view(track.position)
            unoccluded = all(math.dist(track.position, other.position) >= 34 for other in tracks if other is not track)
            hud = read_fighter_hud(view, position, "enemy") if unoccluded else None
            track.fraction = hud.health if hud else None
            marker = read_enemy_super(view, position) if unoccluded else "unknown"
            track.super = marker if marker == track.pending_super or marker == "aiming" else "unknown"
            track.pending_super = marker
            muzzle = _hostile_muzzle(view, position) if unoccluded and hud else None
            if muzzle and track.muzzle and 8 <= math.dist(muzzle, track.muzzle) <= 37:
                if math.dist(muzzle, position) > math.dist(track.muzzle, position) + 5 and (not track.shots or now - track.shots[-1] >= 0.32):
                    track.shots = [stamp for stamp in track.shots[-10:] if now - stamp <= 5] + [now]
            track.muzzle = muzzle
            if hud:
                readings.append((track.id, hud))
            badge = _cube_badge_digits(view, position) if trio and hud is not None else None
            if badge is not None:
                badges[track.id] = badge
            fighters.append(self._fighter(track, now, shield=_shield_visible(view, position), cube_badge=badge,
                                          use_observed_maximum=not trio))
        teammates = tuple(Fighter(position, fraction=hud.health if (hud := read_fighter_hud(view, to_view(position), "ally")) else None)
                          for position in allies)
        if self.pending is None and now - self.last_identity >= 2.75 and any(not track.profile for track in tracks):
            self.last_identity = now
            candidates = {name for name, member in self.catalog.names.items() if len(self.roster) != 3 or member.id in self.roster}
            positions = tuple((track.id, track.position, track.field_offset) for track in tracks if not track.profile)
            # Compare detections in raw visual coordinates, preserving the game coordinate for movement.
            self.pending = (self.generation, "identity", now, positions, _WORKER.submit(_identities_for_tracks, view, candidates, scale))
        elif self.pending is None and now - self.last_numbers >= 0.95:
            self.last_numbers = now

            def number_read_order(reading):
                key, _ = reading
                return key != 0, self.tracks[key].number_requested_at if key else self.own.number_requested_at

            selected = sorted(readings, key=number_read_order)[:2]
            for key, _ in selected:
                track = self.tracks[key] if key else self.own
                track.number_requested_at = now
            scoreboard = view[:39].copy() if has_brawl_ball_scoreboard(view) else None
            positions = tuple((key, item.health) for key, item in selected)
            patches = tuple((key, item.digits) for key, item in selected)
            counts = tuple((key, badges[key]) for key, _ in selected if key in badges)
            self.pending = (self.generation, "numbers", now, positions,
                            _WORKER.submit(_read_hud_numbers, scoreboard, patches, counts))
        own_reading = self._fighter(self.own, now, power, shield=_shield_visible(view, own_position),
                                    cube_badge=own_badge)
        own_reading = replace(own_reading, ammo=self.ammo if now - self.ammo_seen <= 0.50 else None,
                              taking_damage=now - self.own_damage_seen <= 0.43)
        clock = max(0, self.seconds - int(now - self.clock_at)) if self.seconds is not None and now - self.clock_at < 8 else None
        return CombatFrame(own_reading, tuple(fighters), teammates, self.score, clock)


def _identities_for_tracks(view, names, scale):
    # Return boxes in the same coordinates as the main detector.
    found = _identities(view, names)
    return {name: [[x1 / scale[0], y1 / scale[1], x2 / scale[0], y2 / scale[1]] for x1, y1, x2, y2 in boxes]
            for name, boxes in found.items()}
