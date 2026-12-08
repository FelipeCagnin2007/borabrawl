"""Durable coverage, comparison and promotion for the seven-mode programme."""

from collections import Counter, defaultdict
from hashlib import sha256
import math
from statistics import median
import time

from circuit_policy import read_json, revision, save_json
from circuit_rules import BOUNTY, EVENTS, KNOCKOUT, TRIO, qualifying_failure, series_complete
from gameplay_review import MatchSlot, observed_trophy_delta, trophy_adjustments
from utils import normalize_brawler_name


PORTFOLIO_ARENA = "reactive-portfolio-v2"
MIN_PAIRS = 20
MAX_PAIRS = 40
DEFAULT_SAMPLES = 128
PROBE_EVERY = 7


def directory(state):
    return state / "all-modes"


def start(state):
    folder = directory(state)
    path = folder / "campaign.json"
    value = read_json(path)
    if not value:
        now = time.time()
        value = {"id": revision(["seven-modes-v1", now]), "started_at": now}
        save_json(path, value)
    return value


def campaign(state):
    return read_json(directory(state) / "campaign.json", {}) or {}


def roster(state):
    data = (read_json(state.parent / "validation_roster.json") or
            read_json(directory(state) / "roster.json", {}) or {})
    return tuple(sorted({normalize_brawler_name(name) for name in data.get("brawlers", ())
                         if isinstance(name, str) and normalize_brawler_name(name)}))


def pair_key(mode, brawler):
    return f"{mode}/{brawler}"


def map_key(row):
    named = "".join(ch for ch in (row.get("map") or "").casefold() if ch.isalnum())
    return row.get("map_id") or (named if len(named) >= 6 else None)


def comparable(row):
    total = row.get("verified_start")
    power = row.get("power")
    before = row.get("prestige_trophies_before")
    if type(total) is not int and type(before) is int and row.get("trophies_observed") is True:
        total = row.get("started_trophies") if type(row.get("started_trophies")) is int else before
    identifier = map_key(row)
    if not identifier or not row.get("game_build") or type(total) is not int or type(power) is not int:
        return None
    return row.get("mode"), row.get("brawler"), identifier, row["game_build"], total // 250, power, row.get("equipped_gadget")


def observed(row):
    return (row.get("confirmed") is True and row.get("started") is True and row.get("source") == "device"
            and row.get("trophies_observed") is True and type(row.get("trophy_delta")) is int
            and type(row.get("prestige_cycle_seconds")) in (int, float) and 5 <= row["prestige_cycle_seconds"] <= 600)


def _with_verified_receipts(history):
    adjustments = trophy_adjustments(history)
    for row in history:
        if row.get("attempt_id") in adjustments:
            yield {**row, "trophy_delta": observed_trophy_delta(row, adjustments), "trophies_observed": True}
        else:
            yield row


def best_returns(history, *, now=None):
    now = now if now is not None else time.time()
    grouped = defaultdict(list)
    for row in _with_verified_receipts(history):
        details = row.get("mode_training") or {}
        if (row.get("profile") == "prestige" and observed(row) and row.get("mode") in EVENTS and row.get("brawler")
                and not row.get("trial") and details.get("stage") != "trial"
                and 0 <= now - row["completed_at"] <= 7 * 86400):
            grouped[pair_key(row["mode"], row["brawler"])].append(row)
    def summarize(rows):
        seconds = sum(row["prestige_cycle_seconds"] for row in rows)
        trophies = sum(row["trophy_delta"] for row in rows)
        sessions = {row.get("session") or int(row["completed_at"] // 3600) for row in rows}
        return {"matches": len(rows), "sessions": len(sessions), "trophies": trophies,
                "rate": round(3600 * trophies / seconds, 1), "established": len(rows) >= 12 and len(sessions) >= 2}

    values = {}
    for key, rows in grouped.items():
        # A dashboard aggregate is useful for locating promising pairs. PrestigeRanking
        # still compares current map, gear and trophy band before deciding where to farm.
        rows = rows[-80:]
        by_map = defaultdict(list)
        for row in rows:
            if row.get("map") and (identifier := map_key(row)) is not None:
                by_map[identifier].append(row)
        maps = [{**summarize(samples), "map": samples[-1]["map"]} for samples in by_map.values()]
        maps.sort(key=lambda item: (item["established"], item["rate"], item["matches"]), reverse=True)
        values[key] = {**summarize(rows), "best_map": next((item for item in maps if item["established"]), None)}
    return values


def leaders(returns, owned):
    slots = {pair_key(mode, name) for mode in EVENTS for name in EVENTS[mode].brawlers if name in owned}
    for mode in EVENTS:
        prefix = mode + "/"
        alternatives = [(row["rate"], key) for key, row in returns.items()
                        if key.startswith(prefix) and key.split("/")[1] in owned and row["established"] and row["rate"] > 0]
        slots.update(key for _, key in sorted(alternatives, reverse=True)[:3])
    return frozenset(slots)


def matches_in(history, generation):
    return [row for row in history if row.get("source") == "device" and row.get("started") is True
            and row.get("confirmed") is True and (row.get("mode_training") or {}).get("generation") == generation]


def _metrics(rows, mode):
    stats = [row.get("statistics") or {} for row in rows if row.get("statistics_confirmed") is True
             and all(type((row.get("statistics") or {}).get(field)) is int for field in ("eliminations", "deaths"))]
    p95 = [row["gesture_ms"]["p95"] for row in rows if isinstance((row.get("gesture_ms") or {}).get("p95"), (int, float))]
    points = sum(row["trophy_delta"] for row in rows)
    qualifies = [qualifying_failure(mode, row) == "" for row in rows]
    from circuit_field import _objective_observation

    objective = [_objective_observation(mode, row) for row in rows]
    tracked = [value for value in objective if value is not None]
    key = {"brawl-ball": "own_goals", "gem-grab": "own_gems_collected"}.get(mode)
    metric = sum(tracked) / len(tracked) if tracked else (
        sum((row.get(key) or 0) for row in rows) / len(rows) if key and rows else None)
    return {"matches": len(rows), "wins": sum(row["result"] == ("1st" if mode == TRIO else "victory") for row in rows),
            "kills": sum(item["eliminations"] for item in stats), "deaths": sum(item["deaths"] for item in stats),
            "stats": len(stats), "trophies": points,
            "rate": round(3600 * points / sum(row["prestige_cycle_seconds"] for row in rows), 1) if rows else None,
            "gesture_p95": median(p95) if len(p95) >= math.ceil(len(rows) * .9) and p95 else None,
            "objective": metric, "objectives_observed": len(tracked),
            "series": sum(all(qualifies[index:index + 2]) and series_complete(mode, rows[index:index + 2])
                          for index in range(len(rows) - 1))}


def compare(rows, mode):
    groups = defaultdict(lambda: {"reference": [], "candidate": []})
    for row in rows:
        test = row.get("mode_training") or {}
        arm = test.get("arm")
        if arm in {"reference", "candidate"} and observed(row) and (key := comparable(row)) is not None:
            groups[key][arm].append(row)
    pairs = sorted((pair for arms in groups.values() for pair in zip(arms["reference"], arms["candidate"])),
                   key=lambda pair: max(row["completed_at"] for row in pair))
    left, right = [[pair[index] for pair in pairs] for index in (0, 1)]
    before, after = _metrics(left, mode), _metrics(right, mode)
    size = len(pairs)
    enough = size >= MIN_PAIRS and len(pairs) * 2 >= .9 * len(rows)
    timing = all(item["gesture_p95"] is not None and item["stats"] >= math.ceil(size * .9) for item in (before, after))
    severe = size >= 6 and (after["deaths"] >= before["deaths"] + 4 or
                            after["wins"] + 4 <= before["wins"] or
                            timing and after["gesture_p95"] > 1.25 * before["gesture_p95"])
    result = {"paired": size, "reference": before, "candidate": after, "state": "collecting"}
    if severe:
        return {**result, "state": "rejected"}
    if enough and timing:
        minimum = before["rate"] - .05 * abs(before["rate"])
        improvement = (after["wins"] > before["wins"] or after["series"] > before["series"] or
                       after["kills"] > before["kills"] and mode in {TRIO, BOUNTY, KNOCKOUT} or
                       before["objective"] is not None and after["objective"] is not None and
                       after["objective"] > before["objective"])
        if mode == TRIO:
            improvement = after["wins"] - before["wins"] >= math.ceil(size * .05) and after["kills"] > before["kills"]
        objective_ok = (before["objective"] is None or after["objective"] is None
                        or after["objective"] >= before["objective"])
        if (improvement and objective_ok and after["series"] >= before["series"]
                and after["wins"] >= before["wins"] and after["deaths"] <= before["deaths"]
                and after["gesture_p95"] <= 1.10 * before["gesture_p95"] and after["rate"] >= minimum):
            return {**result, "state": "accepted"}
    if size >= MAX_PAIRS or len(rows) >= MAX_PAIRS * 3:
        result["state"] = "inconclusive"
    return result


def candidate_files(state):
    folder = directory(state) / "candidates"
    candidates = {}
    for path in sorted(folder.glob("*.json")):
        row = read_json(path, {}) or {}
        if row.get("arena") == PORTFOLIO_ARENA and row.get("slot") and row.get("version"):
            candidates[row["slot"]] = row
    return candidates


def champion(state, mode, name, build, event=None, trophies=None, power=None):
    slot = pair_key(mode, name)
    active = read_json(directory(state) / "champions.json", {}) or {}
    candidate = active.get(slot)
    if not candidate or candidate.get("game_build") != build or type(trophies) is not int or type(power) is not int:
        return None
    event_name = "".join(ch for ch in (getattr(event, "map_name", "") or "").casefold() if ch.isalnum())
    map_key = getattr(event, "map_id", None) or event_name or None
    context = [mode, name, map_key, build, trophies // 250, power]
    return candidate if any(key[:6] == context for key in candidate.get("contexts", ())) else None


def _rollup(state, generation, history, owned, candidates):
    all_rows = matches_in(_with_verified_receipts(history), generation)
    coverage = Counter(pair_key(row["mode"], row["brawler"]) for row in all_rows)
    returns = best_returns(history)
    priorities = leaders(returns, owned)
    grouped = defaultdict(list)
    for row in all_rows:
        details = row["mode_training"]
        if details.get("stage") == "trial":
            grouped[(pair_key(row["mode"], row["brawler"]), details.get("version"))].append(row)
    comparisons = {}
    for key, option in candidates.items():
        if key in priorities:
            rows = grouped[key, option["version"]]
            comparisons[key] = compare(rows, key.split("/")[0])
    return all_rows, coverage, returns, priorities, comparisons


def finish_review(state, history, owned):
    plan = campaign(state)
    if not plan:
        return {}
    base = directory(state)
    candidates = candidate_files(state)
    rows, coverage, returns, priorities, comparisons = _rollup(state, plan["id"], history, owned, candidates)
    active = read_json(base / "champions.json", {}) or {}
    original = dict(active)
    decisions_path = base / "field-decisions.json"
    decisions = read_json(decisions_path, {}) or {}
    for key, stats in comparisons.items():
        option = candidates[key]
        version = option["version"]
        if stats["state"] == "accepted" and version not in decisions:
            arm = [row for row in rows if row["mode_training"].get("version") == version
                   and pair_key(row["mode"], row["brawler"]) == key and observed(row) and comparable(row)]
            if arm:
                builds = Counter(row["game_build"] for row in arm)
                build = builds.most_common(1)[0][0]
                counts = Counter(comparable(row) for row in arm if row["mode_training"]["arm"] == "candidate"
                                 and row["game_build"] == build)
                contexts = [list(context) for context, samples in counts.items() if samples >= 3]
                if contexts:
                    active[key] = {**option, "game_build": build, "contexts": contexts,
                                   "previous": {k: v for k, v in active.get(key, {}).items() if k != "previous"} or None,
                                   "activated": time.time(), "comparison": stats}
                    decisions[version] = "accepted"
        elif stats["state"] in {"rejected", "inconclusive"} and version not in decisions:
            decisions[version] = stats["state"]
    for key, current in tuple(active.items()):
        watch = [row for row in rows if row["mode_training"].get("active_version") == current["version"]
                 and row["completed_at"] >= current["activated"] and observed(row)
                 and comparable(row) and list(comparable(row)) in current["contexts"]][:40]
        if len(watch) < 20:
            continue
        benchmark = current["comparison"]["reference"]
        live = _metrics(watch, key.split("/")[0])
        if (live["rate"] < benchmark["rate"] - .15 * abs(benchmark["rate"]) and
                live["wins"] / live["matches"] < benchmark["wins"] / benchmark["matches"] - .10):
            if current["previous"]:
                active[key] = {**current["previous"], "activated": time.time()}
            else:
                del active[key]
            decisions[current["version"]] = "rolled_back"
    if active != original:
        save_json(base / "champions.json", active)
    if decisions != read_json(decisions_path, {}):
        save_json(decisions_path, decisions)
    summary = {"generation": plan["id"], "covered": sum(pair_key(mode, brawler) in coverage
                                                       for mode in EVENTS for brawler in owned),
               "total": len(EVENTS) * len(owned), "returns": returns, "leaders": sorted(priorities),
               "modes": [{"mode": mode, "tested": sum(pair_key(mode, brawler) in coverage for brawler in owned),
                          "verified": sum(key.startswith(mode + "/") and decisions.get(candidates[key]["version"]) == "accepted"
                                          for key in comparisons),
                          "total": len(owned)} for mode in EVENTS], "comparisons": comparisons,
               "champions": {key: item["version"] for key, item in active.items()}}
    save_json(base / "device.json", summary)
    return summary


def next_probe(state, history, owned, modes, current_mode, *, build, farming=True):
    plan = campaign(state)
    if not plan or not owned or not modes:
        return None
    candidates = candidate_files(state)
    rows, coverage, returns, priorities, comparisons = _rollup(state, plan["id"], history, owned, candidates)
    # A probe is isolated from normal farming. Initially collect coverage and
    # alternate confirmations without forcing a map that is off the rotation.
    if farming and any(row["mode_training"].get("stage") in {"coverage", "trial"}
                       for row in rows[-(PROBE_EVERY - 1):]):
        return None
    pending = [(mode, name) for mode in modes for name in owned if pair_key(mode, name) not in coverage]
    pending.sort(key=lambda slot: (sum(pair_key(slot[0], name) in coverage for name in owned),
                                   slot[0] != current_mode,
                                   -returns.get(pair_key(*slot), {}).get("rate", 0), slot))
    eligible = []
    decisions = read_json(directory(state) / "field-decisions.json", {}) or {}
    for key, stats in comparisons.items():
        mode, name = key.split("/", 1)
        option = candidates[key]
        if (mode not in modes or name not in owned or stats["state"] != "collecting"
                or option["version"] in decisions or not option.get("offered")):
            continue
        count = Counter(row["mode_training"]["arm"] for row in rows
                        if row["mode_training"].get("version") == option["version"] and row.get("game_build") == build)
        eligible.append((mode != current_mode, -returns.get(key, {}).get("rate", 0),
                         mode, name, option, "reference" if count["reference"] <= count["candidate"] else "candidate"))
    prefer_trial = not pending or sum(row["mode_training"].get("stage") in {"coverage", "trial"} for row in rows) % 3 == 2
    if eligible and prefer_trial:
        _, _, mode, name, option, arm = min(eligible, key=lambda row: row[:4])
        return MatchSlot(name, mode), {"generation": plan["id"], "stage": "trial", "arm": arm,
                                      "version": option["version"]}, option
    if pending:
        mode, name = pending[0]
        return MatchSlot(name, mode), {"generation": plan["id"], "stage": "coverage", "arm": "reference"}, None
    return None
