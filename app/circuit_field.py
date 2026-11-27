"""Keep simulated candidates out of certification until a controlled comparison passes."""

from collections import defaultdict
from dataclasses import asdict
import re
from statistics import median

from circuit_policy import SEED_POLICY, effective, load_policy, read_json, revision, save_json
from circuit_rules import CIRCUIT, qualifying_failure
from gameplay_review import read_records, won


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
        tickets = (row.get("venue"), row.get("engine"), row.get("game_build"), row.get("map_id") or row.get("map"),
                   revision(row.get("loadout")), (row.get("started_trophies") or 0) // 100)
        if trial.get("group") == "reference" and row.get("tuning") == asdict(before):
            reference[tickets].append(row)
        elif trial.get("group") == "candidate" and row.get("tuning") == asdict(after):
            trials[tickets].append(row)
    return [(base, other) for key, baseline in reference.items() for base, other in zip(baseline, trials[key])]


def _metrics(rows, mode):
    latency = [row["gesture_ms"]["p95"] for row in rows if row.get("gesture_ms") and "p95" in row["gesture_ms"]]
    return {"matches": len(rows), "qualified": sum(not qualifying_failure(mode, row) for row in rows),
            "wins": sum(won(mode, row["result"]) for row in rows),
            "deaths": sum(max(row.get("respawns_seen") or 0, (row.get("statistics") or {}).get("deaths") or 0) for row in rows),
            "gesture_p95": median(latency) if len(latency) == len(rows) and latency else None}


def compare_candidate(state, history, candidate, *, samples=6):
    from circuit_campaign import SLOTS

    before, after = active_policy(state), candidate_policy(state, candidate)
    rows = read_records(history)
    checks = []
    for slot in SLOTS:
        old, new = effective(before, slot.mode, slot.brawler), effective(after, slot.mode, slot.brawler)
        if old == new:
            continue
        matches = _matched_rows(rows, slot, candidate, old, new)
        baseline = _metrics([pair[0] for pair in matches], slot.mode)
        trial = _metrics([pair[1] for pair in matches], slot.mode)
        passed = (len(matches) >= samples and baseline["gesture_p95"] is not None and trial["gesture_p95"] is not None
                  and trial["gesture_p95"] <= baseline["gesture_p95"] and trial["deaths"] <= baseline["deaths"]
                  and trial["qualified"] >= baseline["qualified"] and trial["wins"] >= baseline["wins"])
        checks.append({"mode": slot.mode, "brawler": slot.brawler, "reference": baseline, "candidate": trial, "passed": passed})
    improved = any(check["candidate"]["qualified"] > check["reference"]["qualified"] or
                   check["candidate"]["wins"] > check["reference"]["wins"] or
                   check["passed"] and check["candidate"]["gesture_p95"] < check["reference"]["gesture_p95"]
                   for check in checks)
    return {"candidate": candidate, "baseline": revision(before), "passed": improved and all(c["passed"] for c in checks),
            "checks": checks}


def promote_candidate(state, history, candidate):
    report = compare_candidate(state, history, candidate)
    save_json(state / "field_checks" / f"{candidate}.json", report)
    if report["passed"]:
        previous = active_policy(state)
        new = candidate_policy(state, candidate)
        save_json(state / "device_versions" / f"{revision(previous)}.json", previous)
        save_json(state / "device_versions" / f"{candidate}.json", new)
        save_json(state / "device_policy.json", new)
    return report


def rollback(state, version):
    if not re.fullmatch(r"[a-f0-9]{20}", version):
        raise ValueError("Identificador de versão inválido.")
    path = state / "device_versions" / f"{version}.json"
    policy = load_policy(path)
    if not path.is_file() or revision(policy) != version:
        raise ValueError("Versão anterior não encontrada no histórico do Samsung.")
    save_json(state / "device_policy.json", policy)
