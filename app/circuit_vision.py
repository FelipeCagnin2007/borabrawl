"""Conservative objective hints from the current USB frame."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
import re

import cv2

from circuit_objectives import Objective
from circuit_rules import BOUNTY, GEMS, HEIST, ZONE
from phone_trophies import _read_number, _recognize_mask


_OCR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="circuit-hud")
_BOUNTY_FILTER = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _objects(mask, bounds):
    x0, y0, x1, y1 = bounds
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask[y0:y1, x0:x1], connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        cx, cy = centers[index]
        yield (x0 + cx, y0 + cy), (x0 + x, y0 + y, width, height, area)


def _ground_gems(hsv, bounds, occupied):
    purple = cv2.inRange(hsv, (134, 130, 159), (167, 255, 255))
    for point, (x, y, w, h, area) in _objects(purple, bounds):
        if not (7 <= w <= 27 and 8 <= h <= 31 and h >= w * .74 and .43 <= area / (w * h) <= .90):
            continue
        if any(math.dist(point, other) <= 21 or
               (abs(point[0] - other[0]) <= 23 and 45 <= other[1] - point[1] <= 120) for other in occupied):
            continue
        # Red attack effects and the mine's wide purple face can resemble gem sprites.
        facet = cv2.inRange(hsv[y:y + h, x:x + w], (134, 130, 210), (155, 255, 255))
        if cv2.countNonZero(facet) >= area * .14:
            yield point


def _percent(crop, maximum):
    value = _read_number(crop, "0123456789%")
    if re.fullmatch(r"\d{1,3}%?", value):
        number = int(value.rstrip("%"))
        if number <= maximum:
            return number
    return None


def _visible_heist_hud(hsv):
    """Find the two safe bars and clock while percentage OCR is pending."""
    height, width = hsv.shape[:2]
    top, bottom = round(height * .045), round(height * .072)
    left = hsv[top:bottom, round(width * .020):round(width * .125)]
    right = hsv[top:bottom, round(width * .87):round(width * .965)]
    clock = hsv[round(height * .017):round(height * .061), round(width * .458):round(width * .542)]
    blue = cv2.inRange(left, (86, 75, 128), (132, 255, 255))
    red = cv2.bitwise_or(cv2.inRange(right, (0, 80, 115), (15, 255, 255)),
                        cv2.inRange(right, (154, 80, 115), (179, 255, 255)))
    white = cv2.inRange(clock, (0, 0, 165), (179, 86, 255))
    return (cv2.countNonZero(blue) >= blue.size * .32 and cv2.countNonZero(red) >= red.size * .24
            and cv2.countNonZero(white) >= white.size * .023)


def _bounty_hud_pixels(frame):
    top = frame[:round(frame.shape[0] * .10)]
    return cv2.cvtColor(cv2.resize(top, (960, 46), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)


def _bounty_anchors(hsv):
    for left, right in ((8, 52), (908, 950)):
        star = cv2.inRange(hsv[3:39, left:right], (14, 100, 131), (45, 255, 255))
        if star.mean() < .13 * 255:
            return False
    blue = cv2.inRange(hsv[9:41, 49:121], (85, 94, 16), (135, 255, 185))
    red_plate = hsv[7:37, 838:910]
    red = cv2.bitwise_or(cv2.inRange(red_plate, (0, 110, 18), (16, 255, 200)),
                        cv2.inRange(red_plate, (161, 110, 18), (179, 255, 200)))
    clock = cv2.inRange(hsv[16:32, 487:523], (0, 0, 166), (179, 90, 255))
    return blue.mean() >= .32 * 255 and red.mean() >= .40 * 255 and .08 * 255 <= clock.mean() <= .54 * 255


def has_bounty_hud(frame):
    return _bounty_anchors(_bounty_hud_pixels(frame))


def _bounty_value(mask, *, clock=False):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        _, y, width, height, area = stats[i]
        plausible = (2 <= width <= 14 and 2 <= height <= 13 and y + height >= 9 if clock
                     else 3 <= width <= 25 and 9 <= height <= 22 and 8 <= centers[i, 1] <= 17)
        if not plausible or area < 4:
            mask[labels == i] = 0
    alphabet = "0123456789" + (":" if clock else "/")
    pattern = r"([0-2]):?([0-5][0-9])" if clock else r"(\d{1,2})/20"
    variants = ((mask, 2), (mask, 3))
    if not clock:
        variants += ((cv2.erode(mask, _BOUNTY_FILTER), 3),)
    for variant, scale in variants:
        x, y, width, height = cv2.boundingRect(variant)
        if not width or not height:
            continue
        text = _recognize_mask(variant[y:y + height, x:x + width], alphabet, dark_text=True, horizontal_scale=scale)
        found = re.fullmatch(pattern, text)
        if found:
            value = int(found[1]) * 60 + int(found[2]) if clock else int(found[1])
            if value <= (120 if clock else 20):
                return value
    return None


def _read_bounty_hud(frame):
    hsv = _bounty_hud_pixels(frame)
    if not _bounty_anchors(hsv):
        return None, None, None
    left, right, clock = (_bounty_value(cv2.inRange(hsv[y0:y1, x0:x1], (0, 0, 172), (179, 83, 255)), clock=timer)
                          for x0, y0, x1, y1, timer in ((48, 10, 126, 33, False), (837, 8, 910, 32, False),
                                                       (487, 16, 523, 32, True)))
    score = (left, right) if left is not None and right is not None else None
    return score, clock, None


def _read_hud(frame, mode, position):
    if mode == BOUNTY:
        return _read_bounty_hud(frame)
    height, width = frame.shape[:2]
    y = round(height * .10)
    x = width // 2
    maximum = 100 if mode in {ZONE, HEIST} else 30
    if mode == HEIST:
        top, bottom = round(height * .028), round(height * .0685)
        left = _percent(frame[top:bottom, round(width * .055):round(width * .0875)], maximum)
        right = _percent(frame[top:bottom, round(width * .9125):round(width * .947)], maximum)
        if left is None:
            left = _percent(frame[round(height * .026):round(height * .078), round(width * .051):round(width * .092)], maximum)
        if right is None:
            right = _percent(frame[round(height * .026):round(height * .078), round(width * .908):round(width * .948)], maximum)
    elif mode == GEMS:
        left = _percent(frame[round(height * .026):round(height * .089), round(width * .018):round(width * .050)], maximum)
        right = _percent(frame[round(height * .022):round(height * .093), round(width * .948):round(width * .979)], maximum)
    else:
        left = _percent(frame[5:y, x - 164:x - 50], maximum)
        right = _percent(frame[5:y, x + 50:x + 164], maximum)
    value = _read_number(frame[5:y, x - 43:x + 43], "0123456789:")
    clock = re.fullmatch(r"([0-4]):([0-5][0-9])", value)
    score = (left, right) if left is not None and right is not None else None
    seconds = int(clock[1]) * 60 + int(clock[2]) if clock else None
    gems = None
    if mode == GEMS:
        px, py = map(round, position)
        crop = frame[max(0, py - 120):max(0, py - 60), max(0, px - 23):px + 23]
        if crop.size:
            purple = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV), (134, 120, 137), (165, 255, 255))
            for _, (bx, by, bw, bh, area) in _objects(purple, (0, 0, crop.shape[1], crop.shape[0])):
                if 8 <= bw <= 24 and 10 <= bh <= 27 and 45 <= area <= 375:
                    badge = crop[by:by + bh, bx:bx + bw]
                    gray = cv2.cvtColor(badge, cv2.COLOR_RGB2GRAY)
                    digits = _recognize_mask(cv2.inRange(gray, 190, 255), "0123456789", horizontal_scale=4)
                    if digits.isdecimal() and 1 <= int(digits) <= 29:
                        gems = int(digits)
                        break
    return score, seconds, gems


def _find_blue_safe_by_lock(hsv, bounds):
    body = cv2.inRange(hsv, (88, 95, 128), (130, 255, 255))
    lock = cv2.inRange(hsv, (13, 120, 135), (42, 255, 255))
    candidates = []
    for point, (x, y, width, height, area) in _objects(body, bounds):
        if not (31 <= width <= 70 and 24 <= height <= 72 and area >= width * height * .60):
            continue
        health = body[max(0, y - 30):y - 3, max(0, x - 7):x + width + 7]
        badge = lock[y + round(.62 * height):y + height, x + round(.25 * width):x + round(.75 * width)]
        if (health.size and badge.size and .07 <= health.mean() / 255 <= .30
                and health.max(axis=0).mean() / 255 >= .40 and badge.mean() / 255 >= .18):
            candidates.append((area, point))
    return max(candidates)[1] if candidates else None


class CircuitVision:
    def __init__(self):
        self.frame = Objective()
        self._pending = None
        self._sampled_at = float("-inf")
        self._ocr_at = float("-inf")
        self._previous = None
        self._gems = 0
        self._gem_seen = float("-inf")
        self.gem_readings = 0
        self.gem_carrier_deaths = 0
        self.held_gem_ms = 0
        self.zone_ms = self.contested_zone_ms = self.zone_readings = 0
        self._score_candidate = self.first_score = self.last_score = None
        self._clock_candidate = None
        self._bounty_read_at = float("-inf")
        self.score_readings = 0
        self.collected = 0
        self.support = False
        self.evidence_frame = None

    def gem_carrier_respawned(self):
        # Discard in-flight OCR from before death; the match's collected total survives.
        if self._pending is not None:
            self._pending[1].cancel()
            self._pending = None
        self.gem_carrier_deaths += self._gems > 0 and self._sampled_at - self._gem_seen <= 2
        self._previous = None
        self._gems = 0
        self._gem_seen = float("-inf")
        self._sampled_at = self._ocr_at = float("-inf")
        self.frame = replace(self.frame, gems=None, pickups=())

    def metrics(self, mode):
        if mode == GEMS:
            held = self._gems if self._sampled_at - self._gem_seen <= 2 else None
            return {"gem_readings": self.gem_readings, "gem_carrier_deaths": self.gem_carrier_deaths,
                    "gems_held_at_end": held, "held_gem_ms": self.held_gem_ms} if self.gem_readings else {}
        if mode == ZONE:
            return {"zone_readings": self.zone_readings, "zone_ms": self.zone_ms,
                    "contested_zone_ms": self.contested_zone_ms} if self.zone_readings else {}
        if mode in {HEIST, BOUNTY} and self.last_score is not None:
            return {"score_readings": self.score_readings, "first_score": self.first_score, "last_score": self.last_score}
        return {}

    def _confirm_bounty_numbers(self, score, seconds, timestamp):
        if score is not None and self.last_score is not None and any(
                value < previous for value, previous in zip(score, self.last_score)):
            score = None
        confirmed_score = score if score == self._score_candidate else None
        self._score_candidate = score
        previous = self._clock_candidate
        self._clock_candidate = (seconds, timestamp) if seconds is not None else None
        confirmed_clock = None
        if previous and seconds is not None and 0 <= previous[0] - seconds <= math.ceil(timestamp - previous[1]) + 1:
            confirmed_clock = seconds
        return confirmed_score, confirmed_clock

    def observe(self, mode, phone_frame, position, allies, enemies):
        if mode not in {GEMS, ZONE, HEIST, BOUNTY}:
            return self.frame
        now = phone_frame.timestamp
        pixels = phone_frame.game
        if self._pending and self._pending[1].done():
            pending, job, source_frame = self._pending
            self._pending = None
            if now - pending < (1.8 if mode == HEIST else 1.0):
                try:
                    score, seconds, gems = job.result()
                except (cv2.error, OSError, RuntimeError, ValueError):
                    score, seconds, gems = None, None, None
                if mode == BOUNTY:
                    score, seconds = self._confirm_bounty_numbers(score, seconds, pending)
                    stable = score is not None
                    self._bounty_read_at = pending
                else:
                    stable = score is not None and score == self._score_candidate
                    self._score_candidate = score
                self.frame = replace(self.frame, score=score, seconds=seconds)
                if stable:
                    if self.first_score is None:
                        self.first_score = score
                    self.last_score = score
                    self.score_readings += 1
                if gems is not None and self._previous == gems:
                    self.gem_readings += 1
                    self._gem_seen = now
                if gems is not None and self._previous == gems and self._gems != gems:
                    if gems > self._gems:
                        self.collected += gems - self._gems
                        self.evidence_frame = source_frame
                    self._gems = gems
                    self.frame = replace(self.frame, gems=gems)
                self._previous = gems
        if now - self._ocr_at >= 0.65 and self._pending is None:
            self._pending = (now, _OCR.submit(_read_hud, pixels, mode, position), phone_frame.raw)
            self._ocr_at = now
        if mode == BOUNTY:
            if now - self._bounty_read_at >= 2 and (self.frame.score is not None or self.frame.seconds is not None):
                self.frame = replace(self.frame, score=None, seconds=None)
            return self.frame
        if now - self._sampled_at < 0.18:
            return self.frame
        elapsed = now - self._sampled_at
        tick_ms = round(elapsed * 1000) if elapsed <= .50 else 0
        self._sampled_at = now
        hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
        height, width = hsv.shape[:2]
        bounds = (round(width * .18), round(height * .12), round(width * .82), round(height * .90))
        if mode == GEMS:
            if self._gems and now - self._gem_seen <= 2:
                self.held_gem_ms += tick_ms
            pickups = tuple(_ground_gems(hsv, bounds, (position, *allies, *enemies)))
            if allies and ((self._gems > 0 and any(math.dist(position, ally) < 138 for ally in allies))
                           or any(math.dist(position, item) < 52 and
                                  any(math.dist(position, ally) < 145 for ally in allies) for item in pickups)):
                self.support = True
            self.frame = replace(self.frame, pickups=pickups)
        elif mode == ZONE:
            light = cv2.inRange(hsv, (0, 0, 208), (179, 66, 255))
            zones = []
            for point, (_, _, w, h, area) in _objects(light, bounds):
                if 65 <= w <= 185 and 33 <= h <= w and 0.03 * w * h <= area <= 0.30 * w * h:
                    zones.append(point)
            if zones:
                self.zone_readings += 1
                occupied = [zone for zone in zones if math.dist(position, zone) <= width * .041]
                if occupied:
                    self.zone_ms += tick_ms
                    if any(math.dist(enemy, zone) <= width * .041 for zone in occupied for enemy in enemies):
                        self.contested_zone_ms += tick_ms
            self.frame = replace(self.frame, zones=tuple(zones))
        elif mode == HEIST:
            safes = []
            for lower, upper in (((93, 122, 100), (130, 255, 255)), ((0, 138, 140), (14, 255, 255))):
                mask = cv2.inRange(hsv, lower, upper)
                candidates = []
                for point, (x, y, w, h, area) in _objects(mask, bounds):
                    if not (31 <= w <= 70 and 24 <= h <= 72 and area > w * h * .60):
                        continue
                    bar = (max(0, x - 16), max(0, y - 31), min(width, x + w + 16), y - 4)
                    if any(bw >= 25 and bh <= 10 and fill >= bw * bh * .60
                           for _, (_, _, bw, bh, fill) in _objects(mask, bar)):
                        candidates.append((point, area))
                choice = max(candidates, key=lambda item: item[1], default=(None, 0))[0]
                safes.append(choice)
            own_safe = safes[0] if safes[0] is not None else _find_blue_safe_by_lock(hsv, bounds)
            self.frame = replace(self.frame, own_safe=own_safe, enemy_safe=safes[1], hud_visible=_visible_heist_hud(hsv))
        return self.frame
