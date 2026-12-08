"""Small evidence feed. Menu classifications and combat evidence come from the Samsung."""

import threading
from uuid import uuid4

from circuit_rules import BALL, BOUNTY, GEMS, HEIST, ZONE


class ShortsMatch:
    def __init__(self):
        self._lock = threading.Lock()
        self._match = None
        self._result = None
        self._clear()

    def _clear(self):
        self._seen = 0.0
        self._approved = 0.0
        self._score = self._score_candidate = None
        self._score_since = 0.0
        self._events = {}

    def start(self, mode, brawler, map_name):
        with self._lock:
            self._clear()
            self._match = {"id": uuid4().hex, "mode": mode, "brawler": brawler, "map": map_name}

    def gate(self, state, timestamp):
        if state != "match":
            with self._lock:
                if timestamp >= self._seen:
                    self._seen = timestamp
                    self._approved = 0.0

    def observe(self, adaptive, timestamp):
        view = adaptive.latest
        if not adaptive.in_match or view is None or view.own.fraction is None:
            return
        with self._lock:
            if not self._match or timestamp <= self._seen:
                return
            self._seen = self._approved = timestamp
            mode = self._match["mode"]
            if mode == BALL:
                goal = adaptive.goals
                if goal.goal_score is not None and 0 <= timestamp - goal.goal_at <= 2.1:
                    own = goal.goal_score in goal.evidence
                    self._note("goal", goal.goal_at, "Gol do brawler" if own else "Gol da equipe", 100 if own else 90)
                if goal.score is not None and max(goal.score) >= 2:
                    self._approved = 0.0
            objective = getattr(getattr(adaptive, "circuit_vision", None), "frame", None)
            if objective:
                self._objective(mode, objective, timestamp)

    def _note(self, kind, timestamp, label, weight):
        event = {"kind": kind, "at": timestamp, "label": label, "weight": weight}
        self._events[(kind, round(timestamp, 1))] = event
        while len(self._events) > 14:
            del self._events[next(iter(self._events))]

    def _objective(self, mode, objective, timestamp):
        score = objective.score
        if score is None:
            self._score_candidate = None
            return
        if score != self._score_candidate:
            self._score_candidate, self._score_since = score, timestamp
            return
        if timestamp - self._score_since < .75 or self._score == score:
            return
        previous, self._score = self._score, score
        if previous is None:
            return
        own, other = score
        if mode == BOUNTY and 0 < own - previous[0] <= 7 and other == previous[1]:
            self._note("elimination", self._score_since, "Eliminação da equipe", 83)
        if ((mode == GEMS and previous[0] < 10 <= own and own > other)
                or (mode == ZONE and previous[0] < 90 <= own)
                or (mode == HEIST and previous[1] > 20 >= other)):
            self._note("decisive", self._score_since, "Disputa pelo objetivo", 70)

    def finish(self, row, victory):
        with self._lock:
            if self._match:
                stats = row.get("statistics") or {}
                eliminations = stats.get("eliminations") if row.get("statistics_confirmed") is True else None
                self._result = {"match": self._match["id"], "at": row["completed_at"], "victory": victory,
                                "eliminations": eliminations if type(eliminations) is int and eliminations >= 0 else None}
            self._approved = 0.0

    def snapshot(self):
        with self._lock:
            return {"match": self._match, "approved": self._approved,
                    "events": list(self._events.values()), "result": self._result}
