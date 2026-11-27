"""Attribute Fute-Brawl goals to the account using the in-game goal banner."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import re
import unicodedata

import cv2
import numpy as np

from brawl_ball_vision import _score_digit


_OCR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brawl-ball-goals")
_GOAL = re.compile(r"\b(?:marcou\s*(?:u?m\s*)?(?:g[o0]l+)?|marcow\s*u?m\s*g[o0]l+|fez\s*(?:um\s*)?g[o0]l+|"
                   r"scored(?:\s*a\s*goal)?|marco(?:\s*un\s*gol)?|anoto(?:\s*un\s*gol)?)\b")
_FULL_GOAL = re.compile(r"\b(?:marcou\s*(?:u?m\s*)?g[o0]l+|marcow\s*u?m\s*g[o0]l+|fez\s*(?:um\s*)?g[o0]l+|"
                        r"scored\s*a\s*goal|(?:marco|anoto)\s*un\s*g[o0]l+)\b")
_BANNER_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 !áàâãéêíóôõúç"


def _normalize(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def goal_actor(text):
    text = _normalize(text)
    match = _GOAL.search(text)
    return text[:match.start()].replace(" ", "") if match else ""


def _banner_ink(view):
    hsv = cv2.cvtColor(view, cv2.COLOR_RGB2HSV)
    bright = cv2.inRange(hsv, (0, 0, 147), (179, 100, 255))
    _, labels, components, _ = cv2.connectedComponentsWithStats(bright)
    keep = np.zeros(len(components), dtype=np.uint8)
    boxes = []
    for index, (x, y, width, height, area) in enumerate(components[1:], 1):
        if 4 <= width <= 65 and 12 <= height <= 47 and area >= 36 and 3 <= y and y + height < len(view):
            keep[index] = 255
            boxes.append((x, y, x + width, y + height))
    if len(boxes) < 7:
        return None
    left, top, right, bottom = (min(box[0] for box in boxes), min(box[1] for box in boxes),
                                max(box[2] for box in boxes), max(box[3] for box in boxes))
    if right - left < 160:
        return None
    visible = keep[labels[max(0, top - 3):bottom + 3, max(0, left - 4):right + 4]]
    return cv2.copyMakeBorder(visible, 4, 4, 5, 5, cv2.BORDER_CONSTANT, value=0)


def _read_banner(crop, player=""):
    from utils import extract_all_text_boxes, get_ocr_reader

    if (ink := _banner_ink(crop[:54])) is not None:
        reader = get_ocr_reader()
        for view in (ink, cv2.bitwise_not(ink)):
            for _, banner, confidence in reader.recognize(view, allowlist=_BANNER_CHARACTERS):
                if confidence < 0.70 or not _FULL_GOAL.search(_normalize(banner)):
                    continue
                actor = goal_actor(banner)
                if actor and (not player or actor == player or SequenceMatcher(None, player, actor).ratio() < 0.66):
                    return actor, banner
    alternative = "", ""
    # The shorter view keeps the goal name apart from the celebration and end-of-match text.
    for view in (crop[:54], crop):
        lines = [box["text"] for box in extract_all_text_boxes(view) if box["confidence"] >= 0.50]
        if 1 < len(lines) <= 4:
            lines.append(" ".join(lines))
        distinct_scorer = None
        for banner in lines:
            if actor := goal_actor(banner):
                if not player or actor == player:
                    return actor, banner
                if not alternative[0]:
                    alternative = actor, banner
                if abs(len(actor) - len(player)) >= 3 and _FULL_GOAL.search(_normalize(banner)):
                    distinct_scorer = actor, banner
        if distinct_scorer is not None:
            # A long, complete banner can be rechecked on the next frame sooner.
            return distinct_scorer
    return alternative


class GoalObserver:
    def __init__(self, player=""):
        self.player = _normalize(player).replace(" ", "")
        self.score = self.candidate = None
        self.incidents = {}
        self.actor_samples = {}
        self.evidence = {}
        self.banners = {}
        self.recent_frames = deque(maxlen=12)
        self.before_goal = {}
        self.pending = None
        self.sampled_at = float("-inf")
        self.goal_at = float("-inf")
        self.goal_score = None

    def _collect(self):
        if self.pending is None or not self.pending[0].done():
            return
        future, score, frame = self.pending
        self.pending = None
        try:
            actor, banner = future.result()
        except (RuntimeError, ValueError, cv2.error):
            return
        if not actor or score in self.evidence:
            return
        if actor == self.player:
            self.incidents[score] = actor
            self.evidence[score] = (frame.raw, {"banner": banner, "score": score, "frame": frame.number})
        else:
            previous = self.actor_samples.get(score)
            self.actor_samples[score] = actor
            self.banners[score] = (frame.raw, {"banner": banner, "score": score, "frame": frame.number})
            if previous == actor:
                self.incidents[score] = actor

    def observe(self, frame, view, has_scoreboard):
        self._collect()
        now = frame.timestamp
        if not self.player or now - self.sampled_at < 0.23:
            return
        self.sampled_at = now
        if has_scoreboard:
            self.recent_frames.append((now, frame.number, frame.raw))
            score = (_score_digit(view[9:35, 65:105]), _score_digit(view[7:38, 847:899]))
            if None not in score:
                same_reading = score == self.candidate
                self.candidate = score
                if same_reading and self.score is None:
                    self.score = score
                elif same_reading and (
                    score == (self.score[0] + 1, self.score[1])
                    or score == (self.score[0], self.score[1] + 1)
                ):
                    if score[0] > self.score[0]:
                        self.goal_at, self.goal_score = now, score
                        lead_in = []
                        for gap in (1.45, 0.70):
                            previous = next((sample for sample in reversed(self.recent_frames)
                                             if gap <= now - sample[0] <= gap + 0.55), None)
                            if previous is not None:
                                stamp, number, raw = previous
                                lead_in.append((raw, {"frame": number, "score": self.score,
                                                      "seconds_before_score": round(now - stamp, 2)}))
                        self.before_goal[score] = lead_in
                    else:
                        self.goal_score = None
                    self.score = score
        if (self.goal_score is None or self.goal_score in self.evidence or self.pending or now - self.goal_at > 2.0):
            return
        banner = view[84:174, 75:892].copy()
        self.banners.setdefault(self.goal_score, (frame.raw, {"score": self.goal_score, "frame": frame.number}))
        self.pending = (_OCR.submit(_read_banner, banner, self.player), self.goal_score, frame)

    def count(self):
        self._collect()
        if not self.player or self.score is None:
            return None
        if self.evidence:
            return len(self.evidence)
        return 0 if len(self.incidents) >= self.score[0] else None
