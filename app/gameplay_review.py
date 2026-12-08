"""Persist one observation per accepted match and alternate comparable trials."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import shutil
from statistics import mean

from circuit_rules import CIRCUIT, TEAM_MODES


BALL, TRIO = "brawl-ball", "showdown-trio"
BLOCK_SIZE = 3
CANDIDATE = "objective-combat-3"
BALL_RESULTS = {"victory", "defeat", "draw"}
TRIO_RESULTS = {"1st", "2nd", "3rd", "4th"}
COMPARISON_MINIMUM = 15
VALIDATION_WINS = 3
QUALITY_CAMPAIGN = 2
_REPLAY_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gameplay-replay")
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatchSlot:
    brawler: str
    mode: str


def result_matches(mode, result):
    return (mode in TEAM_MODES and result in BALL_RESULTS) or (mode == TRIO and result in TRIO_RESULTS)


def favorable(mode, result):
    return result == "victory" if mode in TEAM_MODES else result in {"1st", "2nd"}


def won(mode, result):
    return result == ("victory" if mode in TEAM_MODES else "1st")


def trophy_adjustments(records):
    return {row["trophy_adjusts"]: row["trophy_delta"] for row in records
            if row.get("trophy_adjusts") and type(row.get("trophy_delta")) is int}


def observed_trophy_delta(row, adjustments):
    original = row.get("trophy_delta") if row.get("trophies_observed") else None
    return adjustments.get(row.get("attempt_id"), original)


def queue_progress(row, records, mode):
    kind, goal = row.get("goal_kind"), row.get("goal_id")
    if not goal:
        return int(row.get(row.get("type", "trophies"), 0)), 0
    records = [item for item in records if item.get("goal_id") == goal and item["mode"] == mode]
    if kind == "wins":
        return row.get("legacy_progress", 0) + sum(
            bool(item.get("confirmed")) and won(mode, item.get("result")) for item in records), 0
    if kind == "win-streak":
        streak = 0
        for item in records:
            if item.get("trophy_adjusts") or item.get("started") is False:
                continue
            streak = streak + 1 if item.get("confirmed") and won(mode, item.get("result")) else 0
        return streak, 0
    corrections = trophy_adjustments(records)
    balance, unchecked = row.get("legacy_progress", 0), 0
    for item in records:
        if item.get("trophy_adjusts") or item.get("started") is False:
            continue
        if item.get("attempt_id") in corrections:
            balance += corrections[item["attempt_id"]]
        elif item.get("confirmed") and item.get("trophies_observed"):
            balance += item["trophy_delta"]
        else:
            unchecked += 1
    return balance, unchecked


def lost(mode, result):
    return result == "defeat" if mode in TEAM_MODES else result in {"3rd", "4th"}


def quality_failure(row):
    mode, result = row["mode"], row.get("result")
    if not row.get("confirmed") or not result_matches(mode, result):
        return "resultado inconclusivo"
    if row.get("combat_mode") not in {None, "active"}:
        return "estratégia de combate inativa"
    if not won(mode, result):
        return "resultado diferente da meta"
    if mode == BALL:
        goals = row.get("own_goals")
        if type(goals) is not int:
            return "autoria do gol inconclusiva"
        return "" if goals >= 1 else "vitória sem gol do bot"
    stats = row.get("statistics") or {}
    kills, deaths = stats.get("eliminations"), stats.get("deaths")
    if not row.get("statistics_confirmed") or type(kills) is not int or type(deaths) is not int:
        return "abates ou mortes inconclusivos"
    if deaths != 0 or row.get("respawns_seen", 0) > 0:
        return "morte do bot"
    return "" if kills >= 1 else "primeiro lugar sem abate do bot"


class Rotation:
    def __init__(self, order, preferred, *, fixed=False, modes=None):
        self.order = tuple(dict.fromkeys(order))
        self.fixed = fixed or modes is not None
        self.modes = tuple(modes) if modes is not None else (preferred,) if fixed else (
            preferred, TRIO if preferred == BALL else BALL)
        self.slots = tuple(MatchSlot(name, mode) for name in self.order for mode in self.modes)
        self.cursor = 0
        self.completed = Counter()
        self.in_flight = None

    def choose(self, active_names, eligible=None):
        if not set(self.order).intersection(active_names):
            return None
        if self.fixed:
            return next((slot for slot in self.slots if slot.brawler in active_names
                         and (eligible is None or slot in eligible)), None)
        for _ in self.slots:
            slot = self.slots[self.cursor]
            if slot.brawler in active_names and (eligible is None or slot in eligible):
                return slot
            self.cursor = (self.cursor + 1) % len(self.slots)
        return None

    def launch(self, slot):
        self.in_flight = slot

    def accept(self, record):
        slot, self.in_flight = self.in_flight, None
        if slot is None or record["brawler"] != slot.brawler or not result_matches(slot.mode, record["result"]):
            return None
        self.completed[slot] += 1
        if not self.fixed and self.completed[slot] >= BLOCK_SIZE:
            expected = self.slots[self.cursor]
            # An unavailable mode uses the same brawler in the other event for this block.
            step = 1 if slot == expected or self.cursor % 2 else 2
            self.cursor = (self.cursor + step) % len(self.slots)
            self.completed[slot] = 0
        return slot


def read_records(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            rows = []
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and (row.get("mode") in TEAM_MODES or row.get("mode") == TRIO):
                    rows.append(row)
            return rows
    except FileNotFoundError:
        return []


def validation_results(rows, slots=(), revisions=None, *, quality=False):
    reports = defaultdict(lambda: {"matches": 0, "wins": 0, "losses": 0, "unknown": 0, "current": 0,
                                   "best": 0, "placements": Counter(), "trophy_delta": 0,
                                   "trophy_readings": 0, "deaths": 0, "supers_consumed": 0, "proof": [],
                                   "qualifying": 0, "qualification_failures": Counter(),
                                   "confirmed_games": 0, "confirmed_wins": 0})
    for slot in slots:
        reports[slot]
    previous = None
    streak = []
    observed_attempts = set()
    corrections = trophy_adjustments(rows)
    for row in rows:
        if row.get("profile") == "collab" or not row.get("validation") or quality and row.get("criteria") != QUALITY_CAMPAIGN:
            continue
        attempt = row.get("attempt_id")
        if attempt:
            if attempt in observed_attempts:
                continue
            observed_attempts.add(attempt)
        slot = MatchSlot(row["brawler"], row["mode"])
        group = (slot, row.get("validation_session"), row.get("strategy", row.get("revision")), row.get("policy"))
        if previous is not None and previous != group:
            reports[previous[0]]["current"] = 0
            streak = []
        previous = group
        report = reports[slot]
        result = row.get("result")
        confirmed = row.get("confirmed") and result_matches(slot.mode, result)
        victory = won(slot.mode, result)
        if confirmed:
            report["confirmed_games"] += 1
            report["confirmed_wins"] += victory
        version_matches = (row.get("revision") == CANDIDATE if revisions is None
                           else slot in revisions and row.get("strategy") == revisions[slot] and bool(attempt))
        if not version_matches or row.get("policy") != "candidate":
            continue
        report["matches"] += 1
        failure = quality_failure(row) if quality else ""
        if failure:
            report["qualification_failures"][failure] += 1
        if confirmed:
            report["placements"][result] += 1
            if victory:
                report["wins"] += 1
            if victory and not failure:
                report["qualifying"] += 1
                report["current"] += 1
                report["best"] = max(report["best"], report["current"])
                streak.append({"id": attempt, "completed_at": row.get("completed_at"), "result": result,
                               "map": row.get("map"), **({"goals": row.get("own_goals")} if quality and slot.mode == BALL
                                                       else {"statistics": row.get("statistics")} if quality else {})})
                if report["current"] == VALIDATION_WINS and not report["proof"]:
                    report["proof"] = list(streak)
            else:
                report["losses"] += int(not victory and result != "draw")
                report["current"] = 0
                streak = []
        else:
            report["unknown"] += 1
            report["current"] = 0
            streak = []
        delta = observed_trophy_delta(row, corrections)
        if delta is not None:
            report["trophy_delta"] += delta
            report["trophy_readings"] += 1
        report["deaths"] += row.get("statistics", {}).get("deaths", row.get("respawns_seen", 0))
        report["supers_consumed"] += row.get("supers", {}).get("consumed", 0)
    return dict(reports)


def _context(row):
    return (row["brawler"], _map_key(row["map"]), row["power"], row.get("game_build"),
            row["started_trophies"] // 100)


def _map_key(value):
    return "".join(filter(str.isalnum, value.casefold()))


def comparable(rows, mode):
    groups = defaultdict(lambda: {"reference": [], "candidate": []})
    for row in rows:
        if (row.get("profile") != "collab" and row["mode"] == mode and row.get("revision") == CANDIDATE and row.get("map")
                and row.get("power") and row.get("confirmed") and type(row.get("started_trophies")) is int):
            policy = row.get("policy")
            if policy in {"reference", "candidate"}:
                groups[_context(row)][policy].append(row)
    pairs = []
    for group in groups.values():
        pairs.extend(zip(group["reference"], group["candidate"]))
    return pairs


def comparison(rows, mode):
    pairs = comparable(rows, mode)
    result = {"matches_per_policy": len(pairs), "promote": False}
    if not pairs:
        return result
    corrections = trophy_adjustments(rows)

    def summarize(matches):
        deltas = [delta for row in matches if (delta := observed_trophy_delta(row, corrections)) is not None]
        return {
            "outcomes": sum(favorable(mode, row["result"]) for row in matches),
            "trophies": sum(deltas),
            "trophy_readings": len(deltas),
            "useful_actions_per_minute": round(mean(row.get("useful_actions", 0) * 60
                                                     / max(30, row.get("seconds") or 60) for row in matches), 2),
            "deaths": round(mean(row.get("statistics", {}).get("deaths", row.get("respawns_seen", 0))
                                 for row in matches), 2),
        }

    baseline, candidate = (summarize(side) for side in zip(*pairs))
    result.update(reference=baseline, candidate=candidate)
    result["promote"] = (len(pairs) >= COMPARISON_MINIMUM
                         and candidate["outcomes"] > baseline["outcomes"]
                         and candidate["useful_actions_per_minute"] > baseline["useful_actions_per_minute"]
                         and baseline["trophy_readings"] == candidate["trophy_readings"] == len(pairs)
                         and candidate["trophies"] >= baseline["trophies"])
    return result


class MatchReview:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = read_records(path)
        self.replay_write = None

    def rolled_back(self, mode):
        streak = 0
        for row in self.rows:
            if (row["mode"] == mode and row.get("revision") == CANDIDATE and row.get("confirmed")
                    and row.get("policy") == "candidate"):
                streak = streak + 1 if lost(mode, row["result"]) else 0
                if streak >= 2:
                    return True
        return False

    def policy(self, slot, map_name):
        if self.rolled_back(slot.mode):
            return "reference"
        if comparison(self.rows, slot.mode)["promote"]:
            return "candidate"
        rows = [row for row in self.rows if row["mode"] == slot.mode and row["brawler"] == slot.brawler
                and row.get("confirmed") and row.get("revision") == CANDIDATE
                and _map_key(row.get("map", "")) == _map_key(map_name)]
        return "candidate" if len(rows) // BLOCK_SIZE % 2 == 0 else "reference"

    def append(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab+") as stream:
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            if row.get("attempt_id") or row.get("validation"):
                stream.flush()
                os.fsync(stream.fileno())
        self.rows.append(row)
        return self.summary(row["mode"])

    def summary(self, mode):
        return {**comparison(self.rows, mode), "rolled_back": self.rolled_back(mode),
                "revision": CANDIDATE}

    def save_replay(self, row, examples, *, proof_times=()):
        if examples and (row.get("circuit") == CIRCUIT or row.get("criteria") == QUALITY_CAMPAIGN
                         or self.replay_write is None or self.replay_write.done()):
            proof_names = {str(round(completed_at * 1000)) for completed_at in proof_times}
            if row.get("criteria") == QUALITY_CAMPAIGN:
                latest = {}
                latest_qualified = {}
                for item in self.rows:
                    completed = item.get("completed_at")
                    if (item.get("criteria") == QUALITY_CAMPAIGN and item.get("confirmed") and item.get("brawler")
                            and isinstance(completed, (int, float)) and math.isfinite(completed)):
                        key = item["brawler"], item["mode"], won(item["mode"], item.get("result"))
                        latest[key] = completed
                        if not quality_failure(item):
                            latest_qualified[key[:2]] = completed
                proof_names.update(str(round(completed * 1000)) for completed in latest.values())
                proof_names.update(str(round(completed * 1000)) for completed in latest_qualified.values())
            self.replay_write = _REPLAY_WORKER.submit(
                _write_replay, self.path.parent / "gameplay_replays", row, dict(examples), proof_names,
            )


def _write_replay(directory, row, examples, proof_names):
    import cv2

    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        match = directory / str(round(row["completed_at"] * 1000))
        match.mkdir(mode=0o700)
        scenes = {}
        for label, (frame, details) in examples.items():
            proof = label in {"result", "statistics", "trophy-receipt", "gem-pickup"} or label.startswith("goal-") or label.endswith("_consumed")
            pixels = frame if proof else cv2.resize(
                frame, (720, round(720 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA
            )
            if cv2.imwrite(str(match / f"{label}.jpg"), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 92 if proof else 77]):
                scenes[label] = details
        (match / "match.json").write_text(json.dumps({"match": row, "scenes": scenes}, ensure_ascii=False), encoding="utf-8")
        previous = sorted(path for path in directory.iterdir() if path.is_dir() and path.name.isdecimal())
        for old in previous[:-16]:
            if old.name not in proof_names:
                shutil.rmtree(old)
    except (OSError, ValueError, cv2.error) as exc:
        _LOG.warning("Falha ao salvar replay de diagnóstico: %s", exc)
