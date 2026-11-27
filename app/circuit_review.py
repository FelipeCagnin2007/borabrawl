"""Summarize actionable failures from device results and their telemetry."""

from collections import Counter
import math
from statistics import median

from circuit_episodes import KINDS
from circuit_policy import read_json
from circuit_rules import BALL, CIRCUIT, GEMS, qualifying_failure
from gameplay_review import read_records


def diagnoses(row):
    mode = row.get("mode")
    if row.get("started") is False:
        return [("lobby", "lancamento_sem_partida")]
    reason = qualifying_failure(mode, row)
    if row.get("confirmed") is not True or "inconclusiv" in reason:
        return [("leitura", "evidencia_incompleta")]
    combat = row.get("combat") or {}
    powers = row.get("powers") or {}
    supers = row.get("supers") or {}
    latency = (row.get("gesture_ms") or {}).get("p95")
    issues = []
    area = row.get("area_hazard") or {}
    if area.get("deaths", 0) or area.get("exposure_ms", 0) >= 750:
        issues.append(("movimentação", "dano_em_area"))
    if type(latency) is int and latency > 300:
        issues.append(("gesto", "latencia_alta"))
    if combat.get("route_changes", 0) >= 3:
        issues.append(("movimentacao", "rota_repetida"))
    if combat.get("shots_held_for_wall", 0) >= 4:
        issues.append(("movimentacao", "linha_bloqueada"))
    if mode == BALL and combat.get("possessions") and row.get("own_goals") == 0:
        issues.append(("decisao", "posse_sem_gol"))
        if combat.get("ball_goal"):
            issues.append(("decisao", "chute_sem_gol"))
    if supers.get("charges", 0) >= 2 and not supers.get("consumed"):
        issues.append(("decisao", "super_sem_uso"))
    if powers.get("gadget_ready", 0) >= 1 and powers.get("gadget_unconfirmed", 0) >= 1 and not powers.get("gadget_consumed"):
        issues.append(("decisao", "gadget_sem_uso"))
    if (row.get("statistics") or {}).get("deaths") or row.get("respawns_seen"):
        issues.append(("decisao", "morte"))
    if mode == GEMS and row.get("own_gems_collected") == 0:
        issues.append(("decisao", "coleta_ausente"))
    if reason:
        issues.append(("resultado", reason))
    return issues


def diagnose(row):
    return next(iter(diagnoses(row)), None)


def _percentile(values, fraction):
    values = sorted(values)
    return values[math.ceil(len(values) * fraction) - 1] if values else None


def review_device(history, *, limit=55, reserved_sessions=()):
    rows = [row for row in read_records(history) if row.get("source") == "device"
            and (row.get("circuit") == CIRCUIT or row.get("training_round"))
            and not row.get("boundary") and not row.get("reconciles_attempt")
            and not row.get("trophy_adjusts") and row.get("session") not in reserved_sessions][-limit:] if history else []
    delays = {"p50": [], "p95": []}
    failures, pairs, by_pair = Counter(), Counter(), {}
    confirmed = 0
    for row in rows:
        if row.get("confirmed") is True and row.get("started") is True:
            confirmed += 1
        if issues := diagnoses(row):
            pair = f"{row['mode']}/{row['brawler']}"
            causes = [cause for _, cause in issues]
            failures.update(causes)
            pairs[pair] += 1
            by_pair.setdefault(pair, Counter()).update(causes)
        for percentile, values in delays.items():
            value = (row.get("gesture_ms") or {}).get(percentile)
            if type(value) is int and value >= 0:
                values.append(value)
    return {"matches": confirmed, "attempts": len(rows), "failures": dict(failures), "pairs": dict(pairs),
            "by_pair": {key: dict(counts) for key, counts in by_pair.items()},
            "latency_samples": len(delays["p50"]),
            "latency_ms": round(median(delays["p50"])) if delays["p50"] else None,
            "latency_p95_ms": _percentile(delays["p95"], .75)}


def review_replays(directory, *, mode, brawler, training_round, reserved_sessions=()):
    recent = []
    for path in directory.glob("*.json"):
        try:
            recent.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    count = blocked = attempts = 0
    latencies = []
    reserved = set(reserved_sessions)
    attacks = {KINDS[kind] for kind in ("attack", "quick_shot", "charge", "stream", "super")}
    for _, file in sorted(recent, reverse=True)[:32]:
        episode = read_json(file, {})
        meta = episode.get("metadata", {})
        if (meta.get("source") != "device" or meta.get("mode") != mode or meta.get("brawler") != brawler
                or meta.get("training_round") != training_round or meta.get("session") in reserved):
            continue
        count += 1
        info = episode.get("infos", {})
        for confidence, executed, latency, collision in zip(*(info.get(key, ()) for key in (
                "confidence", "executed", "latency_ms", "line_blocked"))):
            if confidence >= .75:
                blocked += bool(collision)
                if executed in attacks and 20 <= latency <= 650:
                    attempts += 1
                    latencies.append(latency)
    return {"episodes": count, "confirmed_actions": attempts, "blocked": blocked,
            "latency_p95_ms": _percentile(latencies, .95)}
