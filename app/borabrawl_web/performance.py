"""Aggregate phone results without sending internal replay metadata to the browser."""

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
import math
from pathlib import Path
import re

from circuit_audit import audit_csv, compare_outcomes, history_roots, load_audit, outcome, receipt_metrics
from circuit_policy import read_json
from circuit_rules import CIRCUIT, EVENTS, qualifying_failure
from utils import resolve_project_path


REPLAY_NAME = re.compile(r"\d{10,16}")
SCENE_NAME = re.compile(r"[a-z0-9_-]{1,60}\.jpg")


def archive_roots():
    root = Path(resolve_project_path("logs/gameplay_matches.jsonl")).parent.parent
    return history_roots(root)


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
    objectives = [row["objective"] for row in verified if row.get("objective")]
    zone = [row for row in objectives if "zone_ms" in row]
    placements = [row for row in verified if row["outcome"] == "second"]
    streaks = defaultdict(int)
    best = 0
    for row in rows:
        if row["trial"]:
            continue
        key = row["mode"], row["brawler"]
        streaks[key] = streaks[key] + 1 if row["win"] and row["confirmed"] else 0
        best = max(best, streaks[key])
    return {"matches": len(rows), "confirmed": len(verified), "wins": _metric(verified, "win"), "best_streak": best,
            "losses": sum(row["outcome"] == "loss" for row in verified),
            "second": sum(row["outcome"] == "second" for row in verified),
            "draws": sum(row["outcome"] == "draw" for row in verified),
            "qualified": _metric(rows, "qualified"), "goals": _metric(verified, "goals"),
            "gems": _metric(verified, "gems"), "kills": _metric(stats, "eliminations"), "deaths": _metric(stats, "deaths"),
            "stat_matches": len(stats), **receipt_metrics(verified, delta_key="trophy_delta"),
            "second_trophies": receipt_metrics(placements, delta_key="trophy_delta")["trophy_delta"] if placements else None,
            "zone_ms": _metric(zone, "zone_ms") if zone else None,
            "gem_carrier_deaths": _metric(objectives, "gem_carrier_deaths") if any(
                "gem_carrier_deaths" in item for item in objectives) else None,
            "goal_matches": sum(type(item.get("goals")) is int for item in verified),
            "gem_matches": sum(type(item.get("gems")) is int for item in verified),
            "supers": _metric(verified, "supers"), "gadgets": _metric(verified, "gadgets"),
            "hypercharges": _metric(verified, "hypercharges"),
            "area_samples": len(area), "area_encounters": _metric(area, "encounters"),
            "area_exposure_ms": _metric(area, "exposure_ms"), "area_deaths": _metric(area, "deaths"),
            "area_escape_p95": _p95(ms for item in area for ms in item.get("escape_ms", [])),
            "reaction_ms": _p95(row["reaction_ms"] for row in verified)}


def _selection(query):
    roots = archive_roots()
    name = query.get("round", "current")
    if name != "all" and name not in roots:
        raise ValueError("Rodada indisponível.")
    start, end = _timestamp(query.get("from")), _timestamp(query.get("to"), exclusive_end=True)
    if start is not None and end is not None and end <= start:
        raise ValueError("A data final precisa ser posterior à inicial.")
    axes = {"mode": set(EVENTS), "brawler": set(), "map": set(), "version": set()}
    selected = []
    for row in load_audit(roots["current"], name):
        timestamp = row["completed_at"]
        fields = {"mode": row.get("mode"), "brawler": row["brawler"], "map": row.get("map") or "",
                  "version": row.get("policy_version") or row.get("strategy") or row.get("revision") or ""}
        for key, value in fields.items():
            if value:
                axes[key].add(value)
        if (any(query.get(key) and query[key] != value for key, value in fields.items())
                or start is not None and timestamp < start or end is not None and timestamp >= end):
            continue
        selected.append((row, fields))
    return name, roots, axes, selected


def performance_csv(query):
    return audit_csv(row for row, _ in _selection(query)[-1])


def performance(query):
    name, roots, axes, selected = _selection(query)
    rows = []
    by_pair, by_mode, by_version = defaultdict(list), defaultdict(list), defaultdict(list)
    evidence = defaultdict(list)
    for row, fields in selected:
        powers = row.get("powers") or {}
        result = outcome(row)
        item = {**fields, "id": row.get("attempt_id"), "at": row["completed_at"], "result": row.get("result"),
                "confirmed": row.get("confirmed") is True, "trophy_delta": row.get("observed_delta"),
                "outcome": result, "win": result == "win", "trial": (row.get("trial") or {}).get("group"),
                "qualified": row.get("circuit") == CIRCUIT and not qualifying_failure(row["mode"], row),
                "goals": row.get("own_goals"), "gems": row.get("own_gems_collected"),
                "seconds": row.get("seconds"), "audit_source": row["audit_source"],
                "statistics": row.get("statistics") if row.get("statistics_confirmed") is True else None,
                "objective": row.get("objective_metrics"),
                "area_hazard": row.get("area_hazard"),
                "reaction_ms": (row.get("gesture_ms") or {}).get("p95"),
                "supers": (row.get("supers") or {}).get("consumed", 0), "gadgets": powers.get("gadget_consumed", 0),
                "hypercharges": powers.get("hypercharge_consumed", 0)}
        rows.append(item)
        if mode := fields["mode"]:
            by_pair[(mode, fields["brawler"])].append(item)
            by_mode[mode].append(item)
            evidence[mode].append(row)
            if fields["version"]:
                by_version[(mode, fields["version"])].append(item)
    recent = [item for item in reversed(rows) if item["id"] and item["audit_source"] in roots][:50]
    for item in recent:
        match = str(round(item["at"] * 1000))
        replay_root = item["audit_source"]
        folder = roots[replay_root] / "logs/gameplay_replays" / match
        item["scenes"] = [{"label": path.stem, "url": f"/api/replay/{replay_root}/{match}/{path.name}"}
                          for path in sorted(folder.glob("*.jpg")) if SCENE_NAME.fullmatch(path.name)]
    root = roots["current" if name == "all" else name]
    lobby = read_json(root / "data/circuit/lobby_timings.json", {})
    lobby_report = [{"action": key, "samples": len(rows), "confirmed": sum(row["confirmed"] for row in rows),
                     "unavailable": sum(row.get("outcome") == "fora da rotação" for row in rows),
                     "seconds_p95": _p95(row["seconds"] for row in rows if row["confirmed"])}
                    for key, rows in sorted(lobby.items())]
    return {"source": "Samsung", "rounds": ["all", *roots], "round": name, "filters": {key: sorted(values)
            for key, values in axes.items()}, "summary": _summary(rows), "recent": recent, "lobby": lobby_report,
            "unclassified": sum(item["mode"] is None for item in rows),
            "pairs": [{"mode": mode, "brawler": brawler, **_summary(items)}
                      for (mode, brawler), items in sorted(by_pair.items())],
            "modes": [{"mode": mode, **_summary(by_mode[mode]), "contrast": compare_outcomes(evidence[mode])}
                      for mode in EVENTS if not query.get("mode") or query["mode"] == mode],
            "versions": [{"mode": mode, "version": version, **_summary(items)}
                         for (mode, version), items in sorted(by_version.items())]}
