"""Durable, event-first certification for the fixed top-three roster."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import time
from uuid import uuid4

from brawl_ball_catalog import load_catalog
from circuit_combat_study import CombatStudy, enabled_features
from circuit_field import TRIAL_SAMPLES, active_policy, automatic_trial, candidate_policy, read_trial
from circuit_policy import Tuning, effective, matches_tuning, read_json, revision, save_json, validate_overrides
from circuit_rules import CIRCUIT, EVENTS, SERIES_LENGTH, qualifying_failure, series_complete
from gameplay_review import MatchSlot, read_records, won


SLOTS = tuple(MatchSlot(name, mode) for mode, spec in EVENTS.items() for name in spec.brawlers)


@lru_cache(maxsize=1)
def engine_revision():
    root = Path(__file__).parent
    files = ("circuit_rules.py", "circuit_objectives.py", "circuit_tactics.py", "circuit_policy.py", "circuit_hazards.py",
             "brawl_ball_control.py", "brawl_ball.py",
             "brawl_ball_combat.py", "showdown_trio.py", "brawler_tactics.py", "phone_goals.py",
             "stage_manager.py", "play.py", "circuit_vision.py", "phone_powers.py", "phone_secondary_attack.py",
             "borabrawl_web/phone.py", "combat_adaptation.py", "combat_survival.py", "combat_trace.py", "brawl_ball_vision.py",
             "combat_geometry.py", "combat_aim.py", "combat_timing.py", "scrcpy/core.py")
    from hashlib import sha256

    digest = sha256()
    for name in files:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()[:20]


def reports(rows, *, game=None, venue=None, engine=None, policy=None):
    results = {slot: {"current": 0, "best": 0, "matches": 0, "wins": 0, "losses": 0, "unknown": 0,
                      "qualifying": 0, "trophy_delta": 0, "trophy_readings": 0, "proof": [],
                      "failure": "", "streak": [], "pending_review": 0} for slot in SLOTS}
    corrected = {row["reconciles_attempt"]: row for row in rows
                 if row.get("circuit") == CIRCUIT and row.get("reconciles_attempt")
                 and row.get("confirmed") is True}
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
        correction = corrected.get(key)
        if (correction and row.get("confirmed") is not True and correction.get("mode") == slot.mode
                and correction.get("brawler") == slot.brawler):
            evidence = list(dict.fromkeys([*(row.get("evidence") or ()), *(correction.get("evidence") or ())]))
            row = {**row, "confirmed": True, "result": correction.get("result"), "evidence": evidence}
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
            result["pending_review"] += 1
        if row.get("trophies_observed") and type(row.get("trophy_delta")) is int:
            result["trophy_delta"] += row["trophy_delta"]
            result["trophy_readings"] += 1
        failure = qualifying_failure(slot.mode, row)
        result["failure"] = failure
        if failure:
            streak.clear()
            continue
        result["qualifying"] += 1
        if policy is not None and not matches_tuning(effective(policy, slot.mode, slot.brawler), row.get("tuning")):
            result["failure"] = "Série de uma calibração anterior"
            streak.clear()
            continue
        compatibility = (row.get("engine"), row.get("strategy"), row.get("loadout"), row.get("game_build"), row.get("venue"))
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
              "own_gems_collected", "gem_support", "statistics", "respawns_seen", "evidence", "loadout",
              "engine", "policy_version", "game_build", "venue")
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


def _round_reports(rows, *, venue, engine, policy, training_round, game=None):
    if training_round:
        rows = [row for row in rows if row.get("training_round") in (None, training_round)]
    active = reports(rows, game=game, venue=venue, engine=engine, policy=policy)
    if not training_round:
        return active
    completed = reports(rows, venue=venue)
    for slot, previous in completed.items():
        if previous["best"] == SERIES_LENGTH and active[slot]["best"] != SERIES_LENGTH:
            active[slot].update(best=SERIES_LENGTH, current=SERIES_LENGTH, streak=[], failure="",
                                proof=previous["proof"], matches=previous["matches"], wins=previous["wins"],
                                qualifying=previous["qualifying"])
    return active


def saved_circuit_progress(history, venue=None, state=None):
    policy = active_policy(Path(state)) if state is not None else None
    round_id = read_json(Path(state) / "round.json", {}).get("id") if state is not None else None
    return progress_payload(_round_reports(read_records(history), venue=venue, engine=engine_revision(),
                                           policy=policy, training_round=round_id))


class CircuitCampaign:
    def __init__(self, review, *, game_build, venue, policy_path, training_round=None):
        self.review, self.game_build, self.venue = review, game_build, venue
        self.session_key = uuid4().hex
        self.policy_path = Path(policy_path)
        self.training_round = training_round
        self.trial = self.trial_policy = None
        self.combat_study = None
        self._set_trial(read_trial(self.policy_path.parent))
        self.path = review.path.with_name("circuit_attempt.json")
        self.deferred_path = self.policy_path.with_name("pair_review_wait.json")
        self.engine = engine_revision()
        self.active = None
        self.pending = read_json(self.path)
        self.review_due = None
        self.missing = set()
        self.deferred = read_json(self.deferred_path, {})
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
        self.results = _round_reports(self.review.rows, game=self.game_build, venue=self.venue, engine=self.engine,
                                      policy=active_policy(self.policy_path.parent), training_round=self.training_round)

    def _set_trial(self, trial):
        self.trial, self.trial_policy = trial, None
        if trial:
            root = self.policy_path.parent
            if trial.get("combat_study"):
                self.trial_policy = self.combat_study.data["policy"]
            else:
                self.trial_policy = candidate_policy(root, trial["candidate"]) if trial["group"] == "candidate" else active_policy(root)

    def refresh_trial(self, available_modes, *, allowed=True):
        self.combat_study = None
        if not allowed:
            self._set_trial(None)
            self._refresh()
            return None
        root = self.policy_path.parent
        manual = read_trial(root)
        if manual:
            self._set_trial(manual)
            return None
        self.combat_study = CombatStudy.load(root, self.review.rows, engine=self.engine, build=self.game_build, venue=self.venue)
        if self.combat_study is not None:
            self._set_trial(None)
            self.combat_study.save_report()
            self.combat_study.activate_passed()
            return None
        context = {"venue": self.venue, "engine": self.engine, "game_build": self.game_build}
        trial, result = automatic_trial(root, self.review.path, self.results, available_modes, context)
        self._set_trial(trial)
        if result and (result["passed"] or result.get("rollback")):
            self._refresh()
        return result

    def choose(self, available_modes, *, excluded_names=(), respect_review=False):
        if self.trial:
            if not self.trial.get("automatic") and self.trial_attempts() >= TRIAL_SAMPLES:
                return None
            mode, brawler = self.trial["slot"].split("/")
            return MatchSlot(brawler, mode) if mode in available_modes and brawler not in excluded_names and brawler not in self.missing else None
        pending = [slot for slot in SLOTS if self.results[slot]["best"] < SERIES_LENGTH and slot.brawler not in self.missing]
        if self.combat_study is not None:
            streak = next((slot for slot in pending if self.results[slot]["current"] == 1
                           and slot.mode in available_modes and slot.brawler not in excluded_names), None)
            if streak is not None:
                return streak
            trial_slot = self.combat_study.slot(slot for slot in SLOTS if slot.mode in available_modes
                                                and slot.brawler not in self.missing and slot.brawler not in excluded_names)
            if trial_slot is not None:
                return trial_slot
            smoke = self.combat_study.smoke_slot(slot for slot in SLOTS if slot.mode in available_modes
                                                and slot.brawler not in self.missing and slot.brawler not in excluded_names)
            if smoke is not None:
                return smoke
        monitored = self._choose_promotion_followup(available_modes, excluded_names, pending)
        if monitored is not None:
            return monitored
        now = time.time()
        active_review = (respect_review and self.active and
                         now < self.deferred.get(f"{self.active.mode}/{self.active.brawler}", 0))
        if active_review:
            pending.sort(key=lambda slot: (slot.mode == self.active.mode, self.results[slot]["matches"]))
        elif self.active in pending:
            pending.remove(self.active)
            pending.insert(0, self.active)
        for slot in pending:
            if slot.mode in available_modes:
                if respect_review and now < self.deferred.get(f"{slot.mode}/{slot.brawler}", 0):
                    continue
                if slot.brawler in excluded_names:
                    continue
                return slot
        return None

    def _choose_promotion_followup(self, available, excluded, pending):
        if any(result["current"] == 1 for result in self.results.values()):
            return None
        root = self.policy_path.parent
        watch = read_json(root / "field_watch.json", {})
        candidates = [item for item in watch.get("checks", ()) if item["paired"] < TRIAL_SAMPLES
                      and item["mode"] in available and item["brawler"] not in excluded
                      and item["brawler"] not in self.missing]
        if not candidates or watch["version"] != revision(active_policy(root)):
            return None
        played = sum(item["played"] for item in watch["checks"])
        official = sum(row.get("source") == "device" and row.get("engine") == self.engine and row.get("confirmed") is True
                       and not row.get("trial") and (row.get("completed_at") or 0) >= watch["promoted_at"]
                       for row in self.review.rows)
        if official < played * 3 and any(slot.mode in available for slot in pending):
            return None
        selected = min(candidates, key=lambda item: item["paired"])
        return MatchSlot(selected["brawler"], selected["mode"])

    def defer_review(self, slot):
        self.deferred[f"{slot.mode}/{slot.brawler}"] = time.time() + 120
        save_json(self.deferred_path, self.deferred)

    def progress(self):
        progress = progress_payload(self.results, self.active, self.unavailable)
        progress["missing_brawlers"] = sorted(self.missing)
        if self.combat_study is not None:
            study = self.combat_study.report()
            progress["combat_study"] = {key: study[key] for key in (
                "id", "covered", "total", "confirmed_matches", "paired", "paired_movement", "done", "passed_events")}
            if study.get("focus"):
                progress["combat_study"].update(focus=study["focus"], passed_slots=study["passed_slots"])
            if study.get("focus") == "control":
                progress["combat_study"].update(pilot_closed=study["pilot_closed"], smoke=study["smoke"],
                                                smoke_total=study["smoke_total"])
        if self.trial and not self.trial.get("combat_study"):
            progress["controlled_trial"] = {**self.trial, "attempts": self.trial_attempts(), "target": TRIAL_SAMPLES}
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

    def prepare_combat_study(self, slot, event, trophies, power):
        if (self.combat_study is not None and self.results[slot]["current"] != 1
                and self.combat_study.slot((slot,)) is not None):
            self._set_trial(self.combat_study.assignment(slot, event, trophies, power))

    def combat_features(self, slot):
        if self.trial and self.trial.get("combat_study"):
            return tuple(self.trial["features"])
        streak = self.results[slot]["streak"]
        if streak:
            return tuple(streak[-1]["row"].get("combat_features", ()))
        return enabled_features(self.policy_path.parent, slot)

    def begin(self, slot, event, skin=None, loadout=None, *, tuning=None, trophies=None):
        if self.pending is not None:
            raise RuntimeError("O circuito tem uma partida sem resultado.")
        tuning = tuning or self.tuning(slot)
        features = self.combat_features(slot)
        strategy = [self.engine, asdict(tuning)]
        if features:
            strategy.append(features)
        self.pending = {"attempt_id": uuid4().hex, "started_at": time.time(), "circuit": CIRCUIT,
                        "source": "device", "mode": slot.mode, "brawler": slot.brawler, "map": event.map_name,
                        "map_id": event.map_id, "map_verified": getattr(event, "map_verified", False),
                        "validation": True, "game_build": self.game_build, "venue": self.venue,
                        "engine": self.engine, "strategy": revision(strategy), "combat_features": features,
                        "tuning": asdict(tuning), "loadout": loadout, "skin": skin, "launch": "reserved",
                        "started_trophies": trophies, "session": self.session_key, "training_round": self.training_round}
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
        if not (entry.get("trial") or {}).get("combat_study"):
            self.active = slot
        self._refresh()
        if self.combat_study is not None and (entry.get("trial") or {}).get("combat_study"):
            root = self.policy_path.parent
            self.combat_study = CombatStudy.load(root, self.review.rows, engine=self.engine, build=self.game_build, venue=self.venue)
            if self.combat_study is not None:
                self.combat_study.save_report()
        progress = self.results[slot]
        if (entry.get("started") is True and not entry.get("trial")
                and progress["best"] < SERIES_LENGTH and progress["current"] == 0):
            from circuit_review import diagnose

            latest = [row for row in self.review.rows if row.get("mode") == slot.mode and row.get("brawler") == slot.brawler
                      and row.get("engine") == self.engine and row.get("venue") == self.venue
                      and row.get("started") is True and not row.get("trial")][-2:]
            failure = diagnose(entry)
            repeated = len(latest) == 2 and failure and all(diagnose(row) == failure for row in latest)
            if progress["matches"] % 5 == 0 or repeated:
                self.review_due = slot
        return entry

    def unknown(self, reason, *, no_match=False):
        return self.settle({"confirmed": False, "result": None, "reason": reason, "started": not no_match})

    def break_streak(self):
        if self.active in self.results and self.results[self.active]["current"] == 1:
            self.review.append({"attempt_id": uuid4().hex, "circuit": CIRCUIT, "boundary": True, "source": "device",
                                "mode": self.active.mode, "brawler": self.active.brawler, "engine": self.engine,
                                "game_build": self.game_build, "venue": self.venue, "completed_at": time.time(),
                                "training_round": self.training_round})
            self._refresh()

    def set_roster(self, names):
        self.missing = {slot.brawler for slot in SLOTS} - set(names)

    def save_charge_progress(self):
        # Results and reservations already persist independently of the USB session.
        return None
