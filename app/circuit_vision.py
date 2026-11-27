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


def _read_hud(frame, mode, position):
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
        self.collected = 0
        self.support = False
        self.evidence_frame = None

    def observe(self, mode, phone_frame, position, allies, enemies):
        if mode not in {GEMS, ZONE, HEIST, BOUNTY}:
            return self.frame
        now = phone_frame.timestamp
        pixels = phone_frame.game
        if self._pending and self._pending[1].done():
            pending, job, source_frame = self._pending
            self._pending = None
            if now - pending < 1.0:
                try:
                    score, seconds, gems = job.result()
                except (cv2.error, OSError, RuntimeError, ValueError):
                    score, seconds, gems = None, None, None
                self.frame = replace(self.frame, score=score, seconds=seconds)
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
        if now - self._sampled_at < 0.18:
            return self.frame
        self._sampled_at = now
        hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
        height, width = hsv.shape[:2]
        bounds = (round(width * .18), round(height * .12), round(width * .82), round(height * .90))
        if mode == GEMS:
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
            self.frame = replace(self.frame, own_safe=own_safe, enemy_safe=safes[1])
        return self.frame
