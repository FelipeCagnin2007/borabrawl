"""Keep simulated candidates out of certification until a controlled comparison passes."""

from collections import defaultdict
import fcntl
from functools import lru_cache
import math
from random import Random
import re
from statistics import median
import time

from circuit_audit import match_context, receipt_metrics, reconciled_matches
from circuit_policy import SEED_POLICY, effective, load_policy, matches_tuning, read_json, revision, save_json
from circuit_rules import BALL, BOUNTY, CIRCUIT, GEMS, HEIST, KNOCKOUT, SERIES_LENGTH, TRIO, ZONE, qualifying_failure, series_complete
from gameplay_review import read_records, won


CANARY_SAMPLES = 6
TRIAL_SAMPLES = 20
MAX_TRIAL_PAIRS = 40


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


def _paired(reference, candidate):
    groups = defaultdict(lambda: ([], []))
    for arm, rows in enumerate((reference, candidate)):
        for row in rows:
            if (key := match_context(row, field=True)) is not None:
                groups[key][arm].append(row)
    return sorted((pair for left, right in groups.values() for pair in zip(left, right)),
                  key=lambda pair: max(row["completed_at"] for row in pair))


def _trial_arms(rows, slot, candidate, before, after):
    reference, trials = [], []
    for row in rows:
        trial = row.get("trial") or {}
        if (row.get("circuit") != CIRCUIT or row.get("started") is not True or row.get("confirmed") is not True
                or row.get("mode") != slot.mode or row.get("brawler") != slot.brawler
                or trial.get("candidate") != candidate or not row.get("attempt_id")):
            continue
        if trial.get("group") == "reference" and matches_tuning(before, row.get("tuning")):
            reference.append(row)
        elif trial.get("group") == "candidate" and matches_tuning(after, row.get("tuning")):
            trials.append(row)
    return reference, trials


def _matched_rows(rows, slot, candidate, before, after):
    return _paired(*_trial_arms(rows, slot, candidate, before, after))


def _receipted(pairs):
    return [pair for pair in pairs if all(type(row.get("observed_delta")) is int for row in pair)]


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
            **receipt_metrics(rows),
            "area_samples": len(area), "area_encounters": sum(item.get("encounters", 0) for item in area),
            "area_exposure_ms": sum(item.get("exposure_ms", 0) for item in area),
            "area_deaths": sum(item.get("deaths", 0) for item in area),
            "deaths": sum(max(row.get("respawns_seen") or 0, (row.get("statistics") or {}).get("deaths") or 0) for row in rows),
            "gesture_p95": median(latency) if len(latency) == len(rows) and latency else None}


@lru_cache(maxsize=128)
def _intervals(values):
    rng = Random(7619)
    size = len(values)
    wins, trophies = [], []
    for _ in range(800):
        sample = rng.choices(values, k=size)
        wins.append(sum(value[0] for value in sample) / size)
        trophies.append(sum(value[1] for value in sample) / size)
    result = {}
    for key, readings in (("win_rate", wins), ("trophies_per_match", trophies)):
        readings.sort()
        result[key] = {"low": round(readings[79], 4), "high": round(readings[719], 4)}
    return result


def _paired_change(pairs, mode):
    values = tuple(sorted((int(won(mode, after["result"])) - int(won(mode, before["result"])),
                           after["observed_delta"] - before["observed_delta"])
                          for before, after in pairs))
    bounds = _intervals(values)
    return {key: {"delta": round(sum(row[index] for row in values) / len(values), 4), **bounds[key]}
            for index, key in enumerate(("win_rate", "trophies_per_match"))}


def _is_severe(baseline, candidate):
    speed = baseline["gesture_p95"], candidate["gesture_p95"]
    return (all(value is not None for value in speed) and speed[1] > 1.25 * speed[0]
            or candidate["deaths"] >= baseline["deaths"] + 4 or candidate["wins"] + 4 <= baseline["wins"])


def _objective_observation(mode, row):
    observed = row.get("objective_metrics") or {}
    if mode == ZONE:
        seen, duration, inside = observed.get("zone_readings"), row.get("seconds"), observed.get("zone_ms")
        if (type(seen) is int and seen >= 4 and type(duration) in (int, float) and math.isfinite(duration)
                and duration > 0 and type(inside) is int and 0 <= inside <= duration * 1000):
            return inside / (duration * 10)
    elif mode == HEIST:
        seen = observed.get("score_readings")
        first, last = observed.get("first_score"), observed.get("last_score")
        valid_scores = all(isinstance(score, (list, tuple)) and len(score) == 2
                           and all(type(value) is int and 0 <= value <= 100 for value in score) for score in (first, last))
        if type(seen) is int and seen >= 3 and valid_scores and all(end <= start for start, end in zip(first, last)):
            return (first[1] - last[1]) - (first[0] - last[0])
    return None


def _compare_objective(pairs, mode, samples):
    if mode not in {ZONE, HEIST}:
        return None
    observed = [(before, after) for reference, candidate in pairs
                if (before := _objective_observation(mode, reference)) is not None
                and (after := _objective_observation(mode, candidate)) is not None]
    reference, candidate = (sum(arm) / len(observed) for arm in zip(*observed)) if observed else (None, None)
    coverage = len(observed) / len(pairs) if pairs else 0
    enough = len(observed) >= math.ceil(samples * .90) and coverage >= .90
    return {"metric": "zone_time_percent" if mode == ZONE else "team_safe_swing", "pairs": len(observed),
            "coverage": round(coverage, 3), "reference": reference, "candidate": candidate,
            "regressed": enough and candidate < reference}


def _compare_slot(matches, slot, samples):
    pairs = _receipted(matches)
    baseline = _metrics([pair[0] for pair in pairs], slot.mode)
    candidate = _metrics([pair[1] for pair in pairs], slot.mode)
    change = _paired_change(pairs, slot.mode) if len(pairs) >= samples else {}
    receipt_coverage = len(pairs) / len(matches) if matches else 0
    protected = ("qualified", "wins", "series", "objective")
    area = baseline["area_samples"] == candidate["area_samples"] == len(pairs)
    objective = _compare_objective(pairs, slot.mode, samples)
    guardrails = (baseline["gesture_p95"] is not None and candidate["gesture_p95"] is not None
                  and candidate["gesture_p95"] <= baseline["gesture_p95"] and candidate["deaths"] <= baseline["deaths"]
                  and (not area or candidate["area_deaths"] <= baseline["area_deaths"])
                  and (objective is None or not objective["regressed"])
                  and all(candidate[key] >= baseline[key] for key in protected))
    preserved = bool(change and all(measure["delta"] >= 0 for measure in change.values())
                     and change["win_rate"]["low"] >= -.05 and change["trophies_per_match"]["low"] >= -.5)
    passed = bool(change and receipt_coverage >= .90 and guardrails and preserved)
    return {"mode": slot.mode, "brawler": slot.brawler, "reference": baseline, "candidate": candidate,
            "paired": len(matches), "paired_receipts": len(pairs), "receipt_coverage": round(receipt_coverage, 3),
            "change": change, "objective": objective, "passed": passed,
            "improved": passed and any(measure["low"] > 0 for measure in change.values()),
            "regressed": any(measure["high"] < 0 for measure in change.values())}


def _field_rows(history, context=None):
    rows = reconciled_matches(read_records(history))
    return [row for row in rows if not context or all(row.get(key) == value for key, value in context.items())]


def _compare_candidate(state, rows, candidate, samples, context):
    from circuit_campaign import SLOTS

    before, after = active_policy(state), candidate_policy(state, candidate)
    checks = []
    for slot in SLOTS:
        old, new = effective(before, slot.mode, slot.brawler), effective(after, slot.mode, slot.brawler)
        if old == new:
            continue
        checks.append(_compare_slot(_matched_rows(rows, slot, candidate, old, new), slot, samples))
    return {"candidate": candidate, "baseline": revision(before),
            "passed": all(check["passed"] for check in checks) and any(check["improved"] for check in checks),
            "checks": checks, "context": context}


def compare_candidate(state, history, candidate, *, samples=TRIAL_SAMPLES, context=None):
    return _compare_candidate(state, _field_rows(history, context), candidate, samples, context)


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
            save_json(state / "field_watch.json", {"baseline": revision(previous), "version": candidate,
                                                  "promoted_at": time.time(), "context": context})
        return report


def _observe_promotion(state, history, context):
    from circuit_campaign import SLOTS

    path = state / "field_watch.json"
    watch = read_json(path, {})
    if not watch:
        return False, None
    active = active_policy(state)
    version = watch["version"]
    if revision(active) != version:
        path.unlink(missing_ok=True)
        return False, None
    previous = load_policy(state / "device_versions" / f"{watch['baseline']}.json")
    rows = _field_rows(history, watch["context"] or context)
    since = watch["promoted_at"]
    review, bad = [], False
    for slot in SLOTS:
        before = effective(previous, slot.mode, slot.brawler)
        after = effective(active, slot.mode, slot.brawler)
        if before == after:
            continue
        reference, _ = _trial_arms(rows, slot, version, before, after)
        recent = [row for row in rows if row.get("circuit") == CIRCUIT and row["confirmed"] and not row.get("trial")
                  and (row["mode"], row["brawler"]) == (slot.mode, slot.brawler)
                  and row["completed_at"] >= since and row.get("policy_version") == version
                  and matches_tuning(after, row.get("tuning"))]
        pairs = _receipted(_paired(reference, recent))[:TRIAL_SAMPLES]
        change = _paired_change(pairs, slot.mode) if len(pairs) >= TRIAL_SAMPLES else {}
        if len(pairs) >= CANARY_SAMPLES:
            first = pairs[:CANARY_SAMPLES]
            bad |= _is_severe(_metrics([pair[0] for pair in first], slot.mode),
                              _metrics([pair[1] for pair in first], slot.mode))
        bad |= any(metric["high"] < 0 for metric in change.values())
        review.append({"mode": slot.mode, "brawler": slot.brawler, "paired": len(pairs), "played": len(recent),
                       "change": change})
    complete = all(item["paired"] >= TRIAL_SAMPLES for item in review)
    expired = time.time() - since > 7 * 86400 or any(item["played"] >= 4 * TRIAL_SAMPLES for item in review)
    if not (bad or complete or expired):
        if watch.get("checks") != review:
            save_json(path, {**watch, "checks": review})
        return True, None
    reverted = bad and rollback(state, watch["baseline"], expected=version)
    check_path = state / "field_checks" / f"{version}.json"
    report = read_json(check_path, {})
    followup = {"checked_at": time.time(), "complete": complete, "rolled_back": reverted,
                "checks": review, "incomplete": not complete and not reverted}
    save_json(check_path, {**report, "followup": followup})
    path.unlink(missing_ok=True)
    return False, {"candidate": version, "passed": not reverted, "rollback": reverted, "followup": followup}


def _recent_context_available(rows, mode, brawler):
    recent = [row for row in rows if row.get("confirmed") is True and row.get("circuit") == CIRCUIT
              and (row.get("mode"), row.get("brawler")) == (mode, brawler)][-2 * CANARY_SAMPLES:]
    return len(recent) < CANARY_SAMPLES or sum(match_context(row, field=True) is not None for row in recent) * 2 >= len(recent)


def automatic_trial(state, history, progress, available, context):
    """Choose the next comparable trial arm at a verified lobby."""
    from circuit_arena import ARENA_VERSION

    if any(item["current"] == 1 for item in progress.values()):
        return None, None
    watching, followup = _observe_promotion(state, history, context)
    if watching or followup:
        return None, followup
    baseline = active_policy(state)
    baseline_id = revision(baseline)
    records = _field_rows(history)
    venue = context.get("venue") if context else None
    device_rows = [row for row in records if venue is None or row.get("venue") == venue]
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
                    and _recent_context_available(device_rows, focus.get("mode"), focus.get("brawler"))
                    and re.fullmatch(r"[a-f0-9]{20}", str(offer.get("version", "")))
                    and not (state / "field_checks" / f"{offer['version']}.json").is_file()):
                active = {"version": offer["version"], "baseline": baseline_id}
                save_json(active_file, active)
                break
        if not active:
            return None, None
    version = active["version"]
    candidate = candidate_policy(state, version)
    rows = [row for row in device_rows if not context or all(row.get(key) == value for key, value in context.items())]
    report = _compare_candidate(state, rows, version, TRIAL_SAMPLES, context)
    checks = {(check["mode"], check["brawler"]): check for check in report["checks"]}
    eligible = []
    for slot in progress:
        if (check := checks.get((slot.mode, slot.brawler))) is None:
            continue
        before, after = (effective(policy, slot.mode, slot.brawler) for policy in (baseline, candidate))
        pairs = _matched_rows(rows, slot, version, before, after)
        if len(pairs) >= CANARY_SAMPLES:
            first = pairs[:CANARY_SAMPLES]
            previous = _metrics([pair[0] for pair in first], slot.mode)
            next_ = _metrics([pair[1] for pair in first], slot.mode)
            severe = _is_severe(previous, next_)
            if severe or check["regressed"]:
                result = {**report, "passed": False, "canary": severe}
                save_json(state / "field_checks" / f"{version}.json", result)
                active_file.unlink(missing_ok=True)
                return None, result
        eligible.append((slot, check))
    if report["passed"]:
        result = promote_candidate(state, history, version, context=context)
        active_file.unlink(missing_ok=True)
        return None, result
    focus = offer.get("focus", {})
    needy = [(slot, check) for slot, check in eligible if not check["passed"]]
    if not needy:
        needy = [(slot, check) for slot, check in eligible
                 if (slot.mode, slot.brawler) == (focus.get("mode"), focus.get("brawler"))] or eligible[:1]
    for slot, check in needy:
        key = f"{slot.mode}/{slot.brawler}"
        samples = [row for row in rows if row.get("started") is True and (row.get("trial") or {}).get("candidate") == version
                   and (row.get("trial") or {}).get("slot") == key]
        attempts = sum(row.get("started") is True and (row.get("trial") or {}).get("candidate") == version
                       and (row.get("trial") or {}).get("slot") == key for row in device_rows)
        no_overlap = attempts >= 4 * CANARY_SAMPLES and check["paired"] < CANARY_SAMPLES
        if no_overlap or check["paired_receipts"] >= MAX_TRIAL_PAIRS or attempts >= 2 * MAX_TRIAL_PAIRS:
            result = {**report, "incomplete": True, "interrupted_slot": key, "attempts": attempts,
                      "reason": "sem_pares_comparaveis" if no_overlap else "limite_do_ensaio"}
            save_json(state / "field_checks" / f"{version}.json", result)
            active_file.unlink(missing_ok=True)
            return None, result
        if slot.mode not in available:
            continue
        confirmed = [row for row in samples if row.get("confirmed") is True]
        count = sum(row["trial"].get("group") == "reference" for row in confirmed)
        arm = "reference" if count <= len(confirmed) - count else "candidate"
        return {"candidate": version, "group": arm, "slot": key, "automatic": True}, None
    return None, None


def rollback(state, version, *, expected=None):
    if not re.fullmatch(r"[a-f0-9]{20}", version):
        raise ValueError("Identificador de versão inválido.")
    path = state / "device_versions" / f"{version}.json"
    policy = load_policy(path)
    if not path.is_file() or revision(policy) != version:
        raise ValueError("Versão anterior não encontrada no histórico do Samsung.")
    with (state / "device-policy.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if expected is not None and revision(active_policy(state)) != expected:
            return False
        save_json(state / "device_policy.json", policy)
        return True
