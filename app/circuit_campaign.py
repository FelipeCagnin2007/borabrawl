"""Durable, event-first certification for the fixed top-three roster."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import time
from uuid import uuid4

from brawl_ball_catalog import load_catalog
from circuit_field import active_policy, candidate_policy, read_trial
from circuit_policy import Tuning, effective, read_json, revision, save_json, validate_overrides
from circuit_rules import CIRCUIT, EVENTS, SERIES_LENGTH, qualifying_failure, series_complete
from gameplay_review import MatchSlot, read_records, won


SLOTS = tuple(MatchSlot(name, mode) for mode, spec in EVENTS.items() for name in spec.brawlers)


@lru_cache(maxsize=1)
def engine_revision():
    root = Path(__file__).parent
    files = ("circuit_rules.py", "circuit_objectives.py", "brawl_ball_control.py", "brawl_ball.py",
             "brawl_ball_combat.py", "showdown_trio.py", "brawler_tactics.py", "phone_goals.py",
             "stage_manager.py", "play.py", "circuit_vision.py", "phone_powers.py")
    from hashlib import sha256

    digest = sha256()
    for name in files:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()[:20]


def reports(rows, *, game=None, venue=None, engine=None):
    results = {slot: {"current": 0, "best": 0, "matches": 0, "wins": 0, "losses": 0, "unknown": 0,
                      "qualifying": 0, "trophy_delta": 0, "trophy_readings": 0, "proof": [],
                      "failure": "", "streak": []} for slot in SLOTS}
    corrected = {row["reconciles_attempt"]: row for row in rows
                 if row.get("circuit") == CIRCUIT and row.get("reconciles_attempt")}
    processed = set()
    for row in rows:
        if (row.get("circuit") != CIRCUIT or row.get("source") != "device"
                or venue is not None and row.get("venue") != venue
                or game is not None and row.get("game_build") != game
                or engine is not None and row.get("engine") != engine
                or row.get("reconciles_attempt") or row.get("trial") or row.get("started") is False):
            continue
        slot = MatchSlot(row.get("brawler"), row.get("mode"))
        key = row.get("attempt_id")
        if slot not in results or not key or key in processed:
            continue
        processed.add(key)
        if key in corrected:
            row = {**corrected[key], **{k: row[k] for k in ("circuit", "mode", "brawler", "attempt_id", "source",
                                                           "engine", "game_build", "venue", "strategy", "loadout")
                                       if k in row}}
        result = results[slot]
        streak = result["streak"]
        if row.get("boundary"):
            streak.clear()
            continue
        result["matches"] += 1
        if row.get("confirmed") is True:
            result["wins" if won(slot.mode, row.get("result")) else "losses"] += 1
        else:
            result["unknown"] += 1
        if row.get("trophies_observed") and type(row.get("trophy_delta")) is int:
            result["trophy_delta"] += row["trophy_delta"]
            result["trophy_readings"] += 1
        failure = qualifying_failure(slot.mode, row)
        result["failure"] = failure
        if failure:
            streak.clear()
            continue
        result["qualifying"] += 1
        compatibility = (row.get("strategy"), row.get("loadout"), row.get("game_build"), row.get("venue"))
        if streak and streak[-1]["compatibility"] != compatibility:
            streak.clear()
        streak.append({"compatibility": compatibility, "row": row})
        pair = [entry["row"] for entry in streak[-SERIES_LENGTH:]]
        if series_complete(slot.mode, pair):
            result["best"] = SERIES_LENGTH
            result["proof"] = [_proof(item) for item in pair]
        elif len(pair) == SERIES_LENGTH:
            result["failure"] = "A dupla de vitórias ainda não tem abate próprio"
            streak[:] = streak[-1:]
        result["best"] = max(result["best"], min(1, len(streak)))
        if len(streak) > SERIES_LENGTH:
            del streak[:-SERIES_LENGTH]
    for result in results.values():
        result["current"] = result["best"] if result["best"] == SERIES_LENGTH else len(result["streak"])
    return results


def _proof(row):
    fields = ("attempt_id", "completed_at", "map", "mode", "brawler", "strategy", "result", "own_goals",
              "own_gems_collected", "gem_support", "statistics", "respawns_seen", "evidence", "loadout")
    return {key: row[key] for key in fields if key in row}


def progress_payload(results, active=None, unavailable=()):
    catalog = load_catalog()
    return {"criteria": CIRCUIT, "goal": SERIES_LENGTH, "total": len(SLOTS),
            "done": sum(report["best"] == SERIES_LENGTH for report in results.values()),
            "active": asdict(active) if active else None,
            "pairs": [{"brawler": slot.brawler, "name": catalog.get(slot.brawler).name, "mode": slot.mode,
                       "event": EVENTS[slot.mode].title,
                       "unavailable": slot.mode in unavailable,
                       **{key: value for key, value in results[slot].items() if key != "streak"}}
                      for slot in SLOTS]}


def saved_circuit_progress(history, venue=None):
    return progress_payload(reports(read_records(history), venue=venue, engine=engine_revision()))


class CircuitCampaign:
    def __init__(self, review, *, game_build, venue, policy_path):
        self.review, self.game_build, self.venue = review, game_build, venue
        self.policy_path = Path(policy_path)
        self.trial = read_trial(self.policy_path.parent)
        self.trial_policy = None
        if self.trial:
            root = self.policy_path.parent
            trial_candidate = candidate_policy(root, self.trial["candidate"])
            self.trial_policy = trial_candidate if self.trial["group"] == "candidate" else active_policy(root)
        self.path = review.path.with_name("circuit_attempt.json")
        self.engine = engine_revision()
        self.active = None
        self.pending = read_json(self.path)
        self.review_due = None
        self.unavailable = set()
        self._refresh()
        if self.pending:
            if not isinstance(self.pending, dict) or not self.pending.get("attempt_id"):
                raise ValueError("A reserva do circuito está ilegível.")
            self.unknown("Serviço reiniciado com uma partida pendente.",
                         no_match=self.pending.get("launch") == "reserved")
        if self.active is None:
            for row in reversed(review.rows):
                if (row.get("circuit") == CIRCUIT and row.get("source") == "device" and row.get("venue") == venue
                        and not row.get("trial") and row.get("started") is not False):
                    self.active = MatchSlot(row.get("brawler"), row.get("mode"))
                    break

    def _refresh(self):
        self.results = reports(self.review.rows, game=self.game_build, venue=self.venue, engine=self.engine)

    def choose(self, available_modes, *, excluded_names=()):
        if self.trial:
            if self.trial_attempts() >= 6:
                return None
            mode, brawler = self.trial["slot"].split("/")
            return MatchSlot(brawler, mode) if mode in available_modes and brawler not in excluded_names else None
        pending = [slot for slot in SLOTS if self.results[slot]["best"] < SERIES_LENGTH]
        for slot in ([self.active] if self.active in pending else []) + pending:
            if slot.mode in available_modes:
                # A shaky lobby read must never skip the next selected brawler in this event.
                if slot.brawler in excluded_names:
                    return None
                return slot
        return None

    def progress(self):
        progress = progress_payload(self.results, self.active, self.unavailable)
        if self.trial:
            progress["controlled_trial"] = {**self.trial, "attempts": self.trial_attempts(), "target": 6}
        return progress

    def trial_attempts(self):
        return len({row["attempt_id"] for row in self.review.rows if row.get("attempt_id") and row.get("trial") == self.trial
                    and row.get("confirmed") is True and row.get("venue") == self.venue
                    and row.get("engine") == self.engine and row.get("game_build") == self.game_build})

    def tuning(self, slot):
        if self.trial_policy is not None:
            return effective(self.trial_policy, slot.mode, slot.brawler)
        streak = self.results[slot]["streak"]
        if streak:
            saved = streak[-1]["row"].get("tuning")
            if saved:
                return Tuning(**validate_overrides(saved))
        return effective(active_policy(self.policy_path.parent), slot.mode, slot.brawler)

    def begin(self, slot, event, skin=None, loadout=None, *, tuning=None):
        if self.pending is not None:
            raise RuntimeError("O circuito tem uma partida sem resultado.")
        tuning = tuning or self.tuning(slot)
        self.pending = {"attempt_id": uuid4().hex, "started_at": time.time(), "circuit": CIRCUIT,
                        "source": "device", "mode": slot.mode, "brawler": slot.brawler, "map": event.map_name,
                        "map_id": event.map_id, "validation": True, "game_build": self.game_build, "venue": self.venue,
                        "engine": self.engine, "strategy": revision([self.engine, asdict(tuning)]),
                        "tuning": asdict(tuning), "loadout": loadout, "skin": skin, "launch": "reserved"}
        if self.trial:
            self.pending["trial"] = self.trial
        save_json(self.path, self.pending)

    def sent(self):
        if self.pending and self.pending["launch"] == "reserved":
            self.pending["launch"] = "sent"
            save_json(self.path, self.pending)

    def started(self):
        if self.pending and self.pending["launch"] != "match":
            self.pending["launch"] = "match"
            save_json(self.path, self.pending)

    def settle(self, result):
        if self.pending is None:
            return None
        entry = {"started": True, **result, **self.pending, "completed_at": time.time()}
        slot = MatchSlot(entry["brawler"], entry["mode"])
        if not any(row.get("attempt_id") == entry["attempt_id"] for row in self.review.rows):
            self.review.append(entry)
        self.path.unlink(missing_ok=True)
        self.pending = None
        self.active = slot
        self._refresh()
        progress = self.results[slot]
        if (entry.get("started") is not False and progress["matches"] % 5 == 0
                and progress["current"] == 0 and progress["best"] < SERIES_LENGTH):
            self.review_due = slot
        return entry

    def unknown(self, reason, *, no_match=False):
        return self.settle({"confirmed": False, "result": None, "reason": reason, "started": not no_match})

    def break_streak(self):
        if self.active in self.results and self.results[self.active]["current"] == 1:
            self.review.append({"attempt_id": uuid4().hex, "circuit": CIRCUIT, "boundary": True, "source": "device",
                                "mode": self.active.mode, "brawler": self.active.brawler, "engine": self.engine,
                                "game_build": self.game_build, "venue": self.venue, "completed_at": time.time()})
            self._refresh()

    def set_roster(self, names):
        self.missing = {slot.brawler for slot in SLOTS} - set(names)

    def save_charge_progress(self):
        # Results and reservations already persist independently of the USB session.
        return None
