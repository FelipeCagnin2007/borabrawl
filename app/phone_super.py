"""Recognize and track the Super button on distinct landscape USB frames."""

from collections import Counter

import cv2
import numpy as np


READY, CHARGING, UNKNOWN = "ready", "charging", "unknown"
_Y, _X = np.ogrid[-42:43, -35:36]
_RADIUS = (_X / 33) ** 2 + (_Y / 39) ** 2
_CORE = _RADIUS <= 0.47
_RIM = (_RADIUS >= 0.68) & (_RADIUS <= 0.98)
_ICON = (_X ** 2 + (_Y / 1.18) ** 2) <= 11 ** 2


def read_super_button(frame):
    """Read the filled center, distinguishing the yellow charging arc from the button."""
    if frame is None or frame.shape[1] <= frame.shape[0]:
        return UNKNOWN
    height, width = frame.shape[:2]
    crop = frame[round(347 * height / 540):round(432 * height / 540),
                 round(631 * width / 960):round(702 * width / 960)]
    if not crop.size:
        return UNKNOWN
    hsv = cv2.cvtColor(cv2.resize(crop, (71, 85)), cv2.COLOR_RGB2HSV)
    hue, sat, value = hsv.transpose(2, 0, 1)
    dark = value <= 91
    warm = (hue >= 8) & (hue <= 42) & (sat >= 112) & (value >= 170)
    red = ((hue <= 11) | (hue >= 165)) & (sat >= 106) & (value < 195)
    white = (sat < 105) & (value > 180)
    if (warm[_CORE].mean() >= 0.42 and red[_RIM].mean() >= 0.27
            and (red | dark)[_ICON].mean() >= 0.11 and white[_ICON].mean() >= 0.30):
        return READY
    blue = (hue >= 87) & (hue <= 128) & (sat >= 68) & (value >= 79)
    pale = (hue >= 82) & (hue <= 123) & (value >= 145)
    if dark[_RIM].mean() >= 0.24 and blue[_CORE].mean() >= 0.43 and pale[_ICON].mean() >= 0.16:
        return CHARGING
    return UNKNOWN


def read_super_charges(frame, capacity):
    """Read the numeric badge under a ready two-charge Super button."""
    if capacity != 2:
        return None
    from brawl_ball_vision import _score_digit

    height, width = frame.shape[:2]
    crop = frame[round(340 * height / 456):round(372 * height / 456),
                 round(652 * width / 960):round(682 * width / 960)]
    if not crop.size:
        return None
    badge = cv2.resize(crop, (30, 32), interpolation=cv2.INTER_AREA)
    count = _score_digit(badge)
    return count if count in (1, 2) else None


class SuperCharge:
    """One gesture and one retry per visible charge, with HUD confirmation."""

    def __init__(self):
        self.state = UNKNOWN
        self.counts = Counter()
        self.last_observed = float("-inf")
        self.last_attempt = float("-inf")
        self.empty_frames = 0
        self.attempts = 0
        self.pending = None
        self.charged = False
        self.held = None
        self.stocks = self.stock_sample = self.pending_stocks = None

    def observe(self, state, timestamp, *, stocks=None):
        if timestamp <= self.last_observed:
            return None
        self.last_observed, self.state = timestamp, state
        self.empty_frames = self.empty_frames + 1 if state == CHARGING and timestamp > self.last_attempt else 0
        sample = stocks if state == READY else None
        if sample is not None and sample == self.stock_sample:
            self.counts["charges"] += max(0, sample - (self.stocks or 1))
            self.stocks = sample
        self.stock_sample = sample
        if state == READY and not self.charged:
            self.charged = True
            self.counts["charges"] += 1
        empty = self.empty_frames >= 2
        spent_stock = (self.pending_stocks is not None and sample is not None and self.stocks == sample
                       and sample < self.pending_stocks and timestamp > self.last_attempt)
        if empty or spent_stock:
            confirmed = self.pending
            if confirmed is not None:
                self.counts["consumed"] += 1
            self.pending = self.held = None
            self.pending_stocks = None
            self.charged = not empty
            if empty:
                self.stocks = None
            self.attempts = 0
            return confirmed
        if self.pending is not None and timestamp - self.last_attempt >= 2.5:
            self.interrupt()
        return None

    def may_cast(self, timestamp, cooldown):
        wait = max(1.0, cooldown) if self.attempts else cooldown
        return (self.state == READY and self.attempts < 2 and timestamp - self.last_attempt >= wait)

    def sent(self, timestamp, action, accepted):
        self.last_attempt = timestamp
        self.attempts += 1
        self.counts["opportunities" if self.attempts == 1 else "retries"] += 1
        self.held = None
        if accepted:
            self.pending = action
            self.pending_stocks = self.stocks
            self.counts["gestures"] += 1
        else:
            self.counts["gesture_errors"] += 1

    def hold(self, reason):
        if self.state == READY and self.attempts == 0 and self.held is None:
            self.held = reason
            self.counts["held_charges"] += 1

    def interrupt(self):
        if self.pending is not None:
            self.counts["unconfirmed"] += 1
        self.pending = None
        self.pending_stocks = None
