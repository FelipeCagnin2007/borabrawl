"""Bounded timing calibration based on confirmed phone transitions."""

from collections import defaultdict
import logging
import math
import time

from circuit_policy import read_json, save_json

LOG = logging.getLogger(__name__)
REWARDS = {"reward_unlock", "resource_reward", "prestige_reward", "trophy_reward", "trophy_milestone"}


class LobbyLearning:
    def __init__(self, state):
        self.path = state / "lobby_timings.json"
        self.samples = defaultdict(list, read_json(self.path, {}))
        self.previous = None

    def record(self, action, started, confirmed):
        samples = self.samples[action]
        samples.append({"seconds": round(max(0, time.monotonic() - started), 3), "confirmed": bool(confirmed)})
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
        if source in REWARDS or "star_drop" in source or source == "phone_dialog":
            self.record(source, started, state not in {"match", "shop", "phone_login_error"})
        if state == "lobby" and source.startswith("end_"):
            self.record("result_to_lobby", started, True)

    def event_wait(self, fallback):
        samples = self.samples["event_transition"]
        confirmed = sorted(row["seconds"] for row in samples if row["confirmed"])
        if len(confirmed) < 8 or len(confirmed) / len(samples) < .85:
            return fallback
        p90 = confirmed[math.ceil(len(confirmed) * .9) - 1]
        return min(fallback, max(.26, p90 + .06))
