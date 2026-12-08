"""Bounded timing calibration based on confirmed phone transitions."""

from collections import defaultdict
import logging
import math
from statistics import median
import time

from circuit_policy import read_json, save_json

LOG = logging.getLogger(__name__)
REWARDS = {"reward_unlock", "phone_skin_reward", "phone_reward_confirm", "resource_reward", "prestige_reward", "trophy_reward",
           "trophy_milestone", "claw_reward"}


def reward_screen(state):
    return bool(state and (state in REWARDS or "star_drop" in state))


class LobbyLearning:
    def __init__(self, state):
        self.path = state / "lobby_timings.json"
        self.samples = defaultdict(list, read_json(self.path, {}))
        self.previous = None
        self.context = ""
        self.last_confirmed = None

    def bind(self, build, width, height):
        self.context = f"{build}:{width}x{height}"

    def record(self, action, started, confirmed, *, route=None, outcome=None):
        samples = self.samples[action]
        row = {"seconds": round(max(0, time.monotonic() - started), 3), "confirmed": bool(confirmed)}
        if self.context:
            row["context"] = self.context
        if route:
            row["route"] = route
        if outcome:
            row["outcome"] = outcome
        if confirmed:
            self.last_confirmed = {"action": action, "seconds": row["seconds"]}
        samples.append(row)
        del samples[:-120]
        try:
            save_json(self.path, dict(self.samples))
        except OSError:
            LOG.warning("Não foi possível guardar a duração da ação no lobby.")

    def observe(self, state):
        previous = self.previous
        if previous and previous[0] == state:
            return
        now = time.monotonic()
        self.previous = (state, now)
        if not previous or not previous[0] or not state:
            return
        source, started = previous
        if reward_screen(source):
            self.record(source, started, state == "lobby" or state == "phone_dialog" or reward_screen(state))
        elif source == "phone_dialog":
            self.record(source, started, state == "lobby" or reward_screen(state) or state == "brawler_selection")
        if state == "lobby" and source.startswith("end_"):
            self.record("result_to_lobby", started, True)

    def _samples(self, action):
        return [row for row in self.samples[action] if row.get("context", "") == self.context]

    def wait(self, action, fallback, *, minimum):
        samples = self._samples(action)
        confirmed = sorted(row["seconds"] for row in samples if row["confirmed"])
        if len(confirmed) < 20 or len(confirmed) / len(samples) < .85:
            return fallback
        p90 = confirmed[math.ceil(len(confirmed) * .9) - 1]
        return min(fallback, max(minimum, p90 + .06))

    def event_wait(self, fallback):
        return self.wait("event_transition", fallback, minimum=.21)

    def prefer_grid(self):
        scores = {}
        rows = self._samples("brawler_route")
        for route in ("search", "grid"):
            samples = [row for row in rows if row.get("route") == route]
            successes = [row["seconds"] for row in samples if row["confirmed"]]
            if len(successes) >= 20 and len(successes) / len(samples) >= .9:
                scores[route] = median(successes)
        return len(scores) == 2 and scores["grid"] < .85 * scores["search"]
