"""Compare Samsung results with their receipts, context and retained telemetry."""

from bisect import bisect_left, insort
from collections import defaultdict
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
import re

from circuit_policy import revision
from circuit_rules import BALL, EVENTS, GEMS, TRIO, qualifying_failure
from gameplay_review import lost, read_records, result_matches, won
from utils import normalize_brawler_name


ARCHIVE = re.compile(r"circuit-top3-\d{8}T\d{6}Z")
SEED_HISTORY = Path(__file__).with_name("cfg") / "match_history.csv"


def history_roots(current):
    current = Path(current)
    base = current.parent
    roots = {"current": current}
    for name in ("validation", "validation-quality"):
        path = base / name
        if path != current and path.is_dir() and not path.is_symlink():
            roots[name] = path
    roots.update((path.name, path) for path in sorted((base / "archives").glob("circuit-top3-*"), reverse=True)
                 if ARCHIVE.fullmatch(path.name) and path.is_dir() and not path.is_symlink())
    return roots


def match_time(row):
    stamp = row.get("completed_at")
    return stamp if type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0 else None


def reconciled_matches(rows, *, legacy_source=False):
    """Apply delayed evidence once per attempt, without changing the battle log."""
    matches, fixes, receipts = {}, {}, {}
    for row in rows:
        if row.get("source") != "device" and not (legacy_source and row.get("source") is None):
            continue
        if related := row.get("trophy_adjusts"):
            if type(row.get("trophy_delta")) is int:
                receipts[related] = row["trophy_delta"]
            continue
        if related := row.get("reconciles_attempt"):
            if row.get("confirmed") is True and result_matches(row.get("mode"), row.get("result")):
                fixes[related] = row
            continue
        if (row.get("boundary") or row.get("started") is False or match_time(row) is None
                or row.get("mode") not in EVENTS or not row.get("brawler")):
            continue
        key = row.get("attempt_id") or (row["completed_at"], row["mode"], row["brawler"])
        earlier = matches.get(key)
        if earlier is None or earlier.get("confirmed") is not True or row.get("confirmed") is True:
            matches[key] = row

    output = []
    for key, raw in matches.items():
        row = dict(raw)
        if row.get("confirmed") is not True and (fix := fixes.get(key)) and (
                fix.get("mode"), fix.get("brawler")) == (row["mode"], row["brawler"]):
            row.update(confirmed=True, result=fix["result"])
        row["confirmed"] = row.get("confirmed") is True and result_matches(row["mode"], row.get("result"))
        delta = receipts.get(key, row.get("trophy_delta") if row.get("trophies_observed") is True else None)
        row["observed_delta"] = delta if type(delta) is int else None
        output.append(row)
    return sorted(output, key=lambda row: row["completed_at"])


def _legacy_rows(roots, known, seed):
    stamps = defaultdict(list)
    for row in known:
        stamps[normalize_brawler_name(row["brawler"])].append(row["completed_at"])
    for timestamps in stamps.values():
        timestamps.sort()

    def unique(name, stamp):
        values = stamps[name]
        index = bisect_left(values, stamp - 3)
        if index < len(values) and values[index] <= stamp + 3:
            return False
        insort(values, stamp)
        return True

    for name, root in roots.items():
        path = root / "logs/fute_brawl_trials.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or not result_matches(BALL, row.get("result")):
                    continue
                brawler = normalize_brawler_name(row.get("brawler") or "")
                stamp = match_time(row)
                if brawler and stamp and unique(brawler, stamp):
                    delta = row.get("trophy_delta") if row.get("trophies_observed") is True else None
                    yield {**row, "brawler": brawler, "mode": BALL, "confirmed": True, "audit_source": name,
                           "audit_kind": "legacy-trial", "observed_delta": delta if type(delta) is int else None}
    for name, root in roots.items():
        path = root / "cfg/match_history.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                stamp = row.get("date_time") or ""
                brawler = normalize_brawler_name(row.get("brawler_name") or "")
                result = row.get("result")
                if stamp in seed or not brawler or result not in {"victory", "defeat", "draw"}:
                    continue
                try:
                    day = datetime.fromisoformat(stamp)
                    timestamp = (day if day.tzinfo else day.replace(tzinfo=timezone.utc)).timestamp()
                except (ValueError, OverflowError):
                    continue
                if unique(brawler, timestamp):
                    yield {"brawler": brawler, "mode": None, "result": result, "completed_at": timestamp,
                           "confirmed": True, "audit_source": name, "audit_kind": "legacy-csv", "observed_delta": None}


def load_audit(current, selection="all", *, history=None, include_legacy=True):
    roots = history_roots(current)
    if selection != "all" and selection not in roots:
        raise ValueError("Rodada indisponível.")
    selected = roots if selection == "all" else {selection: roots[selection]}
    raw = ({**row, "audit_source": name, "audit_kind": "gameplay"}
           for name, root in reversed(tuple(selected.items()))
           for row in read_records(history if history is not None and name == "current"
                                   else root / "logs/gameplay_matches.jsonl"))
    matches = reconciled_matches(raw, legacy_source=True)
    if selection != "all" or not include_legacy:
        return matches
    with SEED_HISTORY.open(encoding="utf-8", newline="") as stream:
        seed = {row.get("date_time") for row in csv.DictReader(stream)}
    return sorted([*matches, *_legacy_rows({"legacy": Path(current).parent, **selected}, matches, seed)],
                  key=lambda row: row["completed_at"])


def match_context(row, *, field=False):
    """A comparison requires a known map, kit and starting trophy band."""
    trophies = row.get("started_trophies")
    trophy_band = trophies // 100 if type(trophies) is int else None
    if field:
        trophy_band = row.get("combat_trophy_band", trophy_band)
    title = row.get("map")
    map_key = row.get("map_id")
    if not map_key and isinstance(title, str):
        map_key = "".join(letter for letter in title.casefold() if letter.isalnum())
    loadout = row.get("loadout")
    if not loadout and not field and type(row.get("power")) is int and row["power"] > 0:
        loadout = {"power": row["power"]}
    if not (map_key and loadout and row.get("game_build") and type(trophy_band) is int
            and (not field or row.get("venue") and row.get("engine"))):
        return None
    return (row["mode"], row["brawler"], map_key, revision(loadout), trophy_band,
            row.get("game_build"), row.get("venue"), row.get("engine"),
            None if field else (row.get("policy_version") or row.get("strategy") or row.get("policy")))


def outcome(row):
    if not row.get("confirmed"):
        return "unknown"
    mode, value = row.get("mode"), row.get("result")
    if value == "draw":
        return "draw"
    if mode == TRIO and value == "2nd":
        return "second"
    if (won(mode, value) if mode else value == "victory"):
        return "win"
    return "loss" if lost(mode, value) or value == "defeat" else "unknown"


def signals(row):
    """Record the denominator of each indication, including explicit zeroes."""
    combat, stats, supers, area, objective = (row.get(key) or {} for key in (
        "combat", "statistics", "supers", "area_hazard", "objective_metrics"))
    latency = (row.get("gesture_ms") or {}).get("p95")
    died = bool(row.get("respawns_seen"))
    deaths = stats.get("deaths")
    return {
        "morte": True if died else deaths > 0 if type(deaths) is int else None,
        "sem_abate": stats["eliminations"] == 0 if type(stats.get("eliminations")) is int else None,
        "rota_repetida": combat.get("route_changes", 0) >= 3 if combat else None,
        "linha_bloqueada": combat.get("shots_held_for_wall", 0) >= 4 if combat else None,
        "posse_sem_gol": row["own_goals"] == 0 if combat.get("possessions") and type(row.get("own_goals")) is int else None,
        "super_sem_uso": not supers.get("consumed") if supers.get("charges") else None,
        "dano_em_area": bool(area.get("deaths")) or area.get("exposure_ms", 0) >= 750 if area else None,
        "latencia_alta": latency > 300 if type(latency) is int else None,
        "coleta_ausente": row["own_gems_collected"] == 0 if row.get("mode") == GEMS
        and row.get("gems_confirmed") is True and type(row.get("own_gems_collected")) is int else None,
        "morte_com_gemas": objective["gem_carrier_deaths"] > 0
        if type(objective.get("gem_carrier_deaths")) is int else None,
    }


def receipt_metrics(rows, *, delta_key="observed_delta"):
    known = [row for row in rows if type(row.get(delta_key)) is int]
    timed = [row for row in known if type(row.get("seconds")) in (float, int)
             and math.isfinite(row["seconds"]) and row["seconds"] > 0]
    total = sum(row[delta_key] for row in known)
    return {"trophy_matches": len(known), "trophy_delta": total,
            "trophies_per_match": round(total / len(known), 3) if known else None,
            "timed_matches": len(timed),
            "trophies_per_hour": round(3600 * sum(row[delta_key] for row in timed) /
                                      sum(row["seconds"] for row in timed), 3) if timed else None}


def compare_outcomes(rows):
    groups = defaultdict(lambda: {"win": [], "loss": []})
    for row in rows:
        kind = outcome(row)
        if kind in {"win", "loss"} and not row.get("trial") and (key := match_context(row)) is not None:
            groups[key][kind].append(row)
    paired = [group for group in groups.values() if group["win"] and group["loss"]]
    comparison = {}
    gaps = defaultdict(lambda: [0, 0.0])
    for group in paired:
        found = {name: [signals(row) for row in group[name]] for name in ("win", "loss")}
        for name in found["win"][0]:
            wins = [entry[name] for entry in found["win"] if entry[name] is not None]
            losses = [entry[name] for entry in found["loss"] if entry[name] is not None]
            weight = min(len(wins), len(losses))
            if weight:
                gaps[name][0] += weight
                gaps[name][1] += weight * (sum(losses) / len(losses) - sum(wins) / len(wins))
    for kind in ("win", "loss"):
        subset = [row for group in paired for row in group[kind]]
        observed = defaultdict(lambda: {"samples": 0, "count": 0})
        for row in subset:
            for name, value in signals(row).items():
                if value is not None:
                    observed[name]["samples"] += 1
                    observed[name]["count"] += bool(value)
        comparison[kind] = {"matches": len(subset), "signals": dict(observed), **receipt_metrics(subset)}
    return {"cohorts": len(paired), **comparison,
            "gaps": {name: {"weight": size, "loss_minus_win": round(total / size, 4)}
                     for name, (size, total) in gaps.items()}}


def audit_csv(rows):
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(("utc", "origem", "tipo", "modo", "brawler", "mapa", "versao", "resultado", "trofeus_observados",
                     "abates", "mortes", "dano", "gols", "gemas", "supers_consumidos", "gesto_p95_ms", "duracao_s",
                     "gemas_no_fim", "morte_com_gemas", "zona_ms", "zona_contestada_ms", "placar_observado",
                     "sinais_observados"))

    def cell(value):
        return "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value

    for row in rows:
        stats, supers = row.get("statistics") or {}, row.get("supers") or {}
        objective = row.get("objective_metrics") or {}
        values = (datetime.fromtimestamp(row["completed_at"], timezone.utc).isoformat(timespec="seconds"),
                  row.get("audit_source"), row.get("audit_kind"), row.get("mode"), row["brawler"], row.get("map"),
                  row.get("policy_version") or row.get("strategy"), row.get("result") if row.get("confirmed") else "inconclusivo",
                  row.get("observed_delta"), stats.get("eliminations"), stats.get("deaths"), stats.get("damage"),
                  row.get("own_goals"), row.get("own_gems_collected"), supers.get("consumed"),
                  (row.get("gesture_ms") or {}).get("p95"), row.get("seconds"), objective.get("gems_held_at_end"),
                  objective.get("gem_carrier_deaths"), objective.get("zone_ms"), objective.get("contested_zone_ms"),
                  "–".join(map(str, objective["last_score"])) if objective.get("last_score") else None,
                  " | ".join(name for name, found in signals(row).items() if found))
        writer.writerow(tuple(map(cell, values)))
    return out.getvalue()
