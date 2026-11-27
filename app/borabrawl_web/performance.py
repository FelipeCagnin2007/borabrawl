"""Aggregate phone results without sending internal replay metadata to the browser."""

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
import math
from pathlib import Path
import re

from circuit_policy import read_json
from circuit_rules import CIRCUIT, qualifying_failure
from gameplay_review import observed_trophy_delta, read_records, trophy_adjustments, won
from utils import resolve_project_path


ARCHIVE_NAME = re.compile(r"circuit-top3-\d{8}T\d{6}Z")
REPLAY_NAME = re.compile(r"\d{10,16}")
SCENE_NAME = re.compile(r"[a-z0-9_-]{1,60}\.jpg")


def archive_roots():
    root = Path(resolve_project_path("logs/gameplay_matches.jsonl")).parent.parent
    archive_dir = root.parent / "archives"
    archives = {path.name: path for path in sorted(archive_dir.glob("circuit-top3-*"), reverse=True)
                if ARCHIVE_NAME.fullmatch(path.name) and path.is_dir() and not path.is_symlink()}
    return {"current": root, **archives}


def replay_scene(round_name, match, scene):
    root = archive_roots().get(round_name)
    if root is None or not REPLAY_NAME.fullmatch(match) or not SCENE_NAME.fullmatch(scene):
        return None
    base = (root / "logs/gameplay_replays").resolve()
    path = (base / match / scene).resolve()
    return path if path.is_relative_to(base) and path.is_file() else None


def _timestamp(day, *, exclusive_end=False):
    if not day:
        return None
    value = date.fromisoformat(day)
    return datetime.combine(value + timedelta(days=exclusive_end), time.min, tzinfo=timezone.utc).timestamp()


def _metric(rows, field):
    return sum(row.get(field, 0) or 0 for row in rows)


def _p95(values):
    values = sorted(value for value in values if isinstance(value, (int, float)) and math.isfinite(value))
    return round(values[math.ceil(.95 * len(values)) - 1], 2) if values else None


def _summary(rows):
    verified = [row for row in rows if row["confirmed"]]
    stats = [row["statistics"] for row in verified if row["statistics"] is not None]
    area = [row["area_hazard"] for row in verified if isinstance(row.get("area_hazard"), dict)]
    streaks = defaultdict(int)
    best = 0
    for row in rows:
        if row["trial"]:
            continue
        key = row["mode"], row["brawler"]
        streaks[key] = streaks[key] + 1 if row["win"] and row["confirmed"] else 0
        best = max(best, streaks[key])
    return {"matches": len(rows), "confirmed": len(verified), "wins": _metric(verified, "win"), "best_streak": best,
            "qualified": _metric(rows, "qualified"), "goals": _metric(verified, "goals"),
            "gems": _metric(verified, "gems"), "kills": _metric(stats, "eliminations"), "deaths": _metric(stats, "deaths"),
            "stat_matches": len(stats), "trophy_delta": _metric(verified, "trophy_delta"),
            "trophy_matches": sum(type(row["trophy_delta"]) is int for row in verified),
            "supers": _metric(verified, "supers"), "gadgets": _metric(verified, "gadgets"),
            "hypercharges": _metric(verified, "hypercharges"),
            "area_samples": len(area), "area_encounters": _metric(area, "encounters"),
            "area_exposure_ms": _metric(area, "exposure_ms"), "area_deaths": _metric(area, "deaths"),
            "area_escape_p95": _p95(ms for item in area for ms in item.get("escape_ms", [])),
            "reaction_ms": _p95(row["reaction_ms"] for row in verified)}


def performance(query):
    roots = archive_roots()
    name = query.get("round", "current")
    if name not in roots:
        raise ValueError("Rodada indisponível.")
    root = roots[name]
    start, end = _timestamp(query.get("from")), _timestamp(query.get("to"), exclusive_end=True)
    if start is not None and end is not None and end <= start:
        raise ValueError("A data final precisa ser posterior à inicial.")
    history = read_records(root / "logs/gameplay_matches.jsonl")
    patches = trophy_adjustments(history)
    reconciled = {row["reconciles_attempt"]: row["result"] for row in history if row.get("reconciles_attempt")
                  and row.get("confirmed") is True}
    axes = {key: set() for key in ("mode", "brawler", "map", "version")}
    groups = defaultdict(list)
    selected = []
    for row in history:
        timestamp = row.get("completed_at")
        if (not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or not row.get("attempt_id")
                or row.get("trophy_adjusts") or row.get("reconciles_attempt") or row.get("boundary")
                or row.get("started") is False):
            continue
        fields = {"mode": row["mode"], "brawler": row.get("brawler", ""), "map": row.get("map") or "",
                  "version": row.get("policy_version") or row.get("strategy") or row.get("revision") or ""}
        for key, value in fields.items():
            if value:
                axes[key].add(value)
        if (any(query.get(key) and query[key] != value for key, value in fields.items())
                or start is not None and timestamp < start or end is not None and timestamp >= end):
            continue
        if row.get("confirmed") is not True and row["attempt_id"] in reconciled:
            row = {**row, "confirmed": True, "result": reconciled[row["attempt_id"]]}
        powers = row.get("powers") or {}
        item = {**fields, "id": row["attempt_id"], "at": timestamp, "result": row.get("result"),
                "confirmed": row.get("confirmed") is True, "trophy_delta": observed_trophy_delta(row, patches),
                "win": won(row["mode"], row.get("result")), "trial": (row.get("trial") or {}).get("group"),
                "qualified": row.get("circuit") == CIRCUIT and not qualifying_failure(row["mode"], row),
                "goals": row.get("own_goals"), "gems": row.get("own_gems_collected"),
                "statistics": row.get("statistics") if row.get("statistics_confirmed") is True else None,
                "area_hazard": row.get("area_hazard"),
                "reaction_ms": (row.get("gesture_ms") or {}).get("p95"),
                "supers": (row.get("supers") or {}).get("consumed", 0), "gadgets": powers.get("gadget_consumed", 0),
                "hypercharges": powers.get("hypercharge_consumed", 0)}
        selected.append(item)
        groups[(fields["mode"], fields["brawler"])].append(item)
    recent = sorted(selected, key=lambda row: row["at"], reverse=True)[:50]
    for item in recent:
        match = str(round(item["at"] * 1000))
        folder = root / "logs/gameplay_replays" / match
        item["scenes"] = [{"label": path.stem, "url": f"/api/replay/{name}/{match}/{path.name}"}
                          for path in sorted(folder.glob("*.jpg")) if SCENE_NAME.fullmatch(path.name)]
    lobby = read_json(root / "data/circuit/lobby_timings.json", {})
    lobby_report = [{"action": key, "samples": len(rows), "confirmed": sum(row["confirmed"] for row in rows),
                     "unavailable": sum(row.get("outcome") == "fora da rotação" for row in rows),
                     "seconds_p95": _p95(row["seconds"] for row in rows if row["confirmed"])}
                    for key, rows in sorted(lobby.items())]
    return {"source": "Samsung", "rounds": list(roots), "round": name, "filters": {key: sorted(values)
            for key, values in axes.items()}, "summary": _summary(selected), "recent": recent, "lobby": lobby_report,
            "pairs": [{"mode": key[0], "brawler": key[1], **_summary(rows)} for key, rows in sorted(groups.items())]}
