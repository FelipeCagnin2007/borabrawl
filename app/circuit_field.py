"""Keep simulated candidates out of certification until a controlled comparison passes."""

from collections import defaultdict
import fcntl
import re
from statistics import median

from circuit_policy import SEED_POLICY, effective, load_policy, matches_tuning, read_json, revision, save_json
from circuit_rules import BALL, BOUNTY, CIRCUIT, GEMS, KNOCKOUT, SERIES_LENGTH, TRIO, qualifying_failure, series_complete
from gameplay_review import read_records, won


CANARY_SAMPLES = 6
TRIAL_SAMPLES = 20


def active_policy(state):
    active = state / "device_policy.json"
    return load_policy(active if active.is_file() else SEED_POLICY)


def read_trial(state):
    trial = read_json(state / "controlled_trial.json")
    if trial is None:
        return None
    from circuit_campaign import SLOTS

    if (not isinstance(trial, dict) or trial.get("slot") not in [f"{slot.mode}/{slot.brawler}" for slot in SLOTS]
            or trial.get("group") not in {"reference", "candidate"}
            or not re.fullmatch(r"[a-f0-9]{20}", str(trial.get("candidate", "")))):
        raise ValueError("A configuração do ensaio controlado está inválida.")
    return trial


def candidate_policy(state, candidate):
    path = state / "versions" / f"{candidate}.json"
    if not re.fullmatch(r"[a-f0-9]{20}", str(candidate)) or not path.is_file():
        raise ValueError("O candidato precisa ser uma versão arquivada pelo treino.")
    policy = load_policy(path)
    if revision(policy) != candidate:
        raise ValueError("O conteúdo do candidato não corresponde à versão registrada.")
    return policy


def _matched_rows(rows, slot, candidate, before, after):
    reference = defaultdict(list)
    trials = defaultdict(list)
    seen = set()
    for row in rows:
        trial = row.get("trial") or {}
        if (row.get("circuit") != CIRCUIT or row.get("source") != "device" or not row.get("venue")
                or row.get("started") is not True or row.get("confirmed") is not True
                or row.get("mode") != slot.mode or row.get("brawler") != slot.brawler
                or trial.get("candidate") != candidate or not row.get("attempt_id") or row["attempt_id"] in seen):
            continue
        seen.add(row["attempt_id"])
        trophies = row.get("started_trophies")
        tickets = (row.get("venue"), row.get("engine"), row.get("game_build"), row.get("map_id") or row.get("map"),
                   revision(row.get("loadout")), trophies // 100 if type(trophies) is int else None)
        if not all(tickets[:4]) or not row.get("loadout"):
            continue
        if trial.get("group") == "reference" and matches_tuning(before, row.get("tuning")):
            reference[tickets].append(row)
        elif trial.get("group") == "candidate" and matches_tuning(after, row.get("tuning")):
            trials[tickets].append(row)
    return [(base, other) for key, baseline in reference.items() for base, other in zip(baseline, trials[key])]


def _metrics(rows, mode):
    latency = [row["gesture_ms"]["p95"] for row in rows if row.get("gesture_ms") and "p95" in row["gesture_ms"]]
    valid = [not qualifying_failure(mode, row) for row in rows]
    series = sum(valid[i] and valid[i + 1] and series_complete(mode, rows[i:i + 2])
                 for i in range(0, len(rows) - 1, SERIES_LENGTH))
    objective = ("own_goals" if mode == BALL else "own_gems_collected" if mode == GEMS else None)
    contributions = sum((row.get(objective) or 0) if objective else
                        ((row.get("statistics") or {}).get("eliminations") or 0) if mode in {TRIO, BOUNTY, KNOCKOUT} else 0
                        for row in rows)
    area = [row["area_hazard"] for row in rows if isinstance(row.get("area_hazard"), dict)]
    return {"matches": len(rows), "qualified": sum(valid), "series": series, "objective": contributions,
            "wins": sum(won(mode, row["result"]) for row in rows),
            "area_samples": len(area), "area_encounters": sum(item.get("encounters", 0) for item in area),
            "area_exposure_ms": sum(item.get("exposure_ms", 0) for item in area),
            "area_deaths": sum(item.get("deaths", 0) for item in area),
            "deaths": sum(max(row.get("respawns_seen") or 0, (row.get("statistics") or {}).get("deaths") or 0) for row in rows),
            "gesture_p95": median(latency) if len(latency) == len(rows) and latency else None}


def compare_candidate(state, history, candidate, *, samples=TRIAL_SAMPLES, context=None):
    from circuit_campaign import SLOTS

    before, after = active_policy(state), candidate_policy(state, candidate)
    rows = read_records(history)
    if context:
        rows = [row for row in rows if all(row.get(key) == value for key, value in context.items())]
    checks = []
    for slot in SLOTS:
        old, new = effective(before, slot.mode, slot.brawler), effective(after, slot.mode, slot.brawler)
        if old == new:
            continue
        matches = _matched_rows(rows, slot, candidate, old, new)
        baseline = _metrics([pair[0] for pair in matches], slot.mode)
        trial = _metrics([pair[1] for pair in matches], slot.mode)
        outcomes = ("qualified", "wins", "series", "objective")
        comparable_area = len(matches) >= samples and baseline["area_samples"] == trial["area_samples"] == len(matches)
        passed = (len(matches) >= samples and baseline["gesture_p95"] is not None and trial["gesture_p95"] is not None
                  and trial["gesture_p95"] <= baseline["gesture_p95"] and trial["deaths"] <= baseline["deaths"]
                  and (not comparable_area or trial["area_deaths"] <= baseline["area_deaths"])
                  and all(trial[key] >= baseline[key] for key in outcomes))
        checks.append({"mode": slot.mode, "brawler": slot.brawler, "reference": baseline, "candidate": trial, "passed": passed})
    improved = any(check["passed"] and (
        any(check["candidate"][key] > check["reference"][key] for key in ("qualified", "wins", "series", "objective"))
        or check["reference"]["area_samples"] == check["candidate"]["area_samples"] == check["reference"]["matches"]
        and check["reference"]["area_encounters"] >= 5
        and check["candidate"]["area_exposure_ms"] < .85 * check["reference"]["area_exposure_ms"])
        for check in checks)
    return {"candidate": candidate, "baseline": revision(before), "passed": improved and all(c["passed"] for c in checks),
            "checks": checks, "context": context}


def promote_candidate(state, history, candidate, *, context=None):
    with (state / "device-policy.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = compare_candidate(state, history, candidate, context=context)
        save_json(state / "field_checks" / f"{candidate}.json", report)
        if report["passed"]:
            previous = active_policy(state)
            new = candidate_policy(state, candidate)
            save_json(state / "device_versions" / f"{revision(previous)}.json", previous)
            save_json(state / "device_versions" / f"{candidate}.json", new)
            save_json(state / "device_policy.json", new)
        return report


def automatic_trial(state, history, progress, available, context):
    """Choose the next comparable trial arm at a verified lobby."""
    from circuit_arena import ARENA_VERSION

    baseline = active_policy(state)
    baseline_id = revision(baseline)
    progress_by_key = {f"{slot.mode}/{slot.brawler}": report for slot, report in progress.items()}
    active_file = state / "automatic_trial.json"
    active = read_json(active_file, {})
    offer = read_json(state / "field_offers" / f"{active.get('version', '')}.json", {}) if active else {}
    if active.get("baseline") != baseline_id or offer.get("arena") not in (None, ARENA_VERSION):
        active = {}
    if not active:
        offers = sorted((state / "field_offers").glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in offers[:32]:
            offer = read_json(path, {})
            focus = offer.get("focus", {})
            key = f"{focus.get('mode')}/{focus.get('brawler')}"
            report = progress_by_key.get(key, {})
            if (offer.get("baseline") == baseline_id and offer.get("arena") in (None, ARENA_VERSION)
                    and focus.get("mode") in available and
                    (report.get("current") == 2 or report.get("matches", 0) >= 5 and report.get("current") == 0)
                    and re.fullmatch(r"[a-f0-9]{20}", str(offer.get("version", "")))
                    and not (state / "field_checks" / f"{offer['version']}.json").is_file()):
                active = {"version": offer["version"], "baseline": baseline_id}
                save_json(active_file, active)
                break
        if not active:
            return None, None
    version = active["version"]
    candidate = candidate_policy(state, version)
    rows = [row for row in read_records(history) if all(row.get(key) == value for key, value in context.items())]
    waiting, affected = False, []
    for slot, progress_item in progress.items():
        before, after = (effective(policy, slot.mode, slot.brawler) for policy in (baseline, candidate))
        if before == after:
            continue
        affected.append(progress_item)
        pairs = _matched_rows(rows, slot, version, before, after)
        if len(pairs) >= CANARY_SAMPLES:
            first = pairs[:CANARY_SAMPLES]
            previous = _metrics([pair[0] for pair in first], slot.mode)
            next_ = _metrics([pair[1] for pair in first], slot.mode)
            slow = (previous["gesture_p95"] and next_["gesture_p95"]
                    and next_["gesture_p95"] > 1.25 * previous["gesture_p95"])
            unsafe = next_["deaths"] >= previous["deaths"] + 4 or next_["wins"] + 4 <= previous["wins"]
            if slow or unsafe:
                result = {"candidate": version, "baseline": baseline_id, "passed": False, "canary": True,
                          "checks": [{"mode": slot.mode, "brawler": slot.brawler,
                                      "reference": previous, "candidate": next_, "passed": False}]}
                save_json(state / "field_checks" / f"{version}.json", result)
                active_file.unlink(missing_ok=True)
                return None, result
        if len(pairs) >= TRIAL_SAMPLES:
            continue
        waiting = True
        if slot.mode not in available or progress_item["current"] == 1:
            continue
        key = f"{slot.mode}/{slot.brawler}"
        samples = [row for row in rows if row.get("started") is True and (row.get("trial") or {}).get("candidate") == version
                   and (row.get("trial") or {}).get("slot") == key]
        if len(samples) >= 4 * TRIAL_SAMPLES:
            result = compare_candidate(state, history, version, context=context)
            save_json(state / "field_checks" / f"{version}.json", {**result, "incomplete": True})
            active_file.unlink(missing_ok=True)
            return None, result
        confirmed = [row for row in samples if row.get("confirmed") is True]
        count = sum(row["trial"].get("group") == "reference" for row in confirmed)
        arm = "reference" if count <= len(confirmed) - count else "candidate"
        return {"candidate": version, "group": arm, "slot": key, "automatic": True}, None
    if waiting or any(item["current"] == 1 for item in affected):
        return None, None
    report = promote_candidate(state, history, version, context=context)
    active_file.unlink(missing_ok=True)
    return None, report


def rollback(state, version):
    if not re.fullmatch(r"[a-f0-9]{20}", version):
        raise ValueError("Identificador de versão inválido.")
    path = state / "device_versions" / f"{version}.json"
    policy = load_policy(path)
    if not path.is_file() or revision(policy) != version:
        raise ValueError("Versão anterior não encontrada no histórico do Samsung.")
    with (state / "device-policy.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_json(state / "device_policy.json", policy)
