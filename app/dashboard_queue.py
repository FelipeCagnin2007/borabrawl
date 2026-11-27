"""Saved goals and scheduling for the phone dashboard."""

from collections import Counter
from uuid import uuid4

from circuit_rules import EVENTS
from gameplay_review import MatchSlot, queue_progress, result_matches
from utils import normalize_brawler_name


GOAL_KINDS = {
    "trophies-earned": "Saldo de troféus",
    "win-streak": "Vitórias consecutivas",
    "wins": "Vitórias acumuladas (legado)",
    "trophies-total": "Troféus totais (legado)",
}
BLOCK_LENGTH = 2


def legacy_plan(mode, rows):
    queue = []
    for row in rows:
        kind = row.get("goal_kind") or ("wins" if row.get("type") == "wins" else "trophies-total")
        prior = 0
        if not row.get("goal_id"):
            prior = row.get("wins", 0) if kind == "wins" else row.get("trophies", 0) if kind == "trophies-total" else 0
        queue.append({"brawler": normalize_brawler_name(row["brawler"]), "mode": mode,
                      "goal_kind": kind, "push_until": row["push_until"], "legacy_progress": prior,
                      "goal_id": row.get("goal_id") or f"legacy-{mode}-{normalize_brawler_name(row['brawler'])}"})
    return {"strategy": "single", "mode": mode, "queue": queue}


def validate_plan(payload, previous, brawlers):
    strategy, mode, queue = (payload.get(key) for key in ("strategy", "mode", "queue"))
    if (not isinstance(strategy, str) or strategy not in {"single", "rotation"}
            or not isinstance(mode, str) or mode not in EVENTS):
        raise ValueError("Escolha um modo ou rodízio.")
    if not isinstance(queue, list) or len(queue) > 200:
        raise ValueError("A fila de brawlers é inválida.")
    existing = {(row["brawler"], row["mode"]): row for row in previous["queue"]}
    prepared = {}
    for row in queue:
        if not isinstance(row, dict) or not isinstance(row.get("brawler"), str):
            raise ValueError("A fila de brawlers é inválida.")
        name = normalize_brawler_name(row["brawler"])
        event = row.get("mode", mode)
        kind, target = row.get("goal_kind"), row.get("push_until")
        if (name not in brawlers or not isinstance(event, str) or event not in EVENTS
                or not isinstance(kind, str) or kind not in GOAL_KINDS
                or type(target) is not int or not 1 <= target <= 100_000):
            raise ValueError("Escolha um brawler, um modo e uma meta positiva para cada item.")
        key = name, event
        if key in prepared:
            raise ValueError("Use uma meta por combinação de brawler e modo.")
        old = existing.get(key, {})
        if kind in {"wins", "trophies-total"} and old.get("goal_kind") != kind:
            raise ValueError("Escolha saldo de troféus ou uma sequência de vitórias.")
        unchanged = kind == old.get("goal_kind")
        prepared[key] = {"brawler": name, "mode": event, "goal_kind": kind, "push_until": target,
                         "goal_id": old["goal_id"] if unchanged else uuid4().hex,
                         "legacy_progress": old.get("legacy_progress", 0) if unchanged else 0}
    return {"strategy": strategy, "mode": mode, "queue": list(prepared.values())}


def active_plan(plan):
    queue = plan["queue"]
    if plan["strategy"] == "single":
        queue = [row for row in queue if row["mode"] == plan["mode"]]
    return {**plan, "queue": queue}


def with_progress(plan, records):
    queue = []
    for row in plan["queue"]:
        progress, unchecked = queue_progress(row, records, row["mode"])
        queue.append({**row, "progress": progress, "unchecked": unchecked})
    return {**plan, "queue": queue}


class GameplaySchedule:
    def __init__(self, plan, history):
        self.rows = {MatchSlot(row["brawler"], row["mode"]): row for row in plan["queue"]}
        self.slots = tuple(self.rows)
        self.order = tuple(dict.fromkeys(slot.brawler for slot in self.slots))
        self.modes = tuple(dict.fromkeys(slot.mode for slot in self.slots))
        self.rotation = plan["strategy"] == "rotation"
        self.cursor = self.spent = 0
        self.completed = Counter()
        self.in_flight = None
        if self.rotation:
            by_goal = {row["goal_id"]: slot for slot, row in self.rows.items()}
            for record in history:
                if record.get("started") is True and (slot := by_goal.get(record.get("goal_id"))) is not None:
                    self._advance(slot)

    def available(self, records):
        slots = self.slots[self.cursor:] + self.slots[:self.cursor] if self.rotation else self.slots
        for slot in slots:
            row = self.rows[slot]
            value, unchecked = queue_progress(row, records, slot.mode)
            if value < row["push_until"] or unchecked:
                yield slot

    def launch(self, slot):
        self.in_flight = slot

    def _advance(self, slot):
        if not self.rotation:
            return
        index = self.slots.index(slot)
        self.spent = self.spent + 1 if self.cursor == index else 1
        self.cursor = index
        if self.spent == BLOCK_LENGTH:
            self.cursor = (index + 1) % len(self.slots)
            self.spent = 0

    def missed(self, *, started):
        if started and self.in_flight is not None:
            self._advance(self.in_flight)
        self.in_flight = None

    def accept(self, record):
        slot = self.in_flight
        if slot is None or record["brawler"] != slot.brawler or not result_matches(slot.mode, record["result"]):
            return None
        self.in_flight = None
        self._advance(slot)
        self.completed[slot] += 1
        return slot
