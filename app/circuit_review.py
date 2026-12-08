"""Summarize actionable failures from device results and their telemetry."""

from collections import Counter
import math
from pathlib import Path
from statistics import median

from circuit_audit import compare_outcomes, history_roots, load_audit, outcome, signals
from circuit_episodes import KINDS
from circuit_policy import read_json
from circuit_rules import BALL, CIRCUIT, GEMS, qualifying_failure
from gameplay_review import read_records


def diagnoses(row):
    mode = row.get("mode")
    if row.get("started") is False:
        return [("lobby", "lancamento_sem_partida")]
    if row.get("confirmed") is not True and "inatividade" in str(row.get("reason") or "").casefold():
        return [("conexão", "desconexao_por_inatividade")]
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


def _map(row):
    name = row.get("map") or ""
    return row.get("map_id") or "".join(letter for letter in name.casefold() if letter.isalnum())


def calibration_rows(history):
    if history is None:
        return []
    return [row for row in load_audit(Path(history).parent.parent, history=history, include_legacy=False)
            if row["confirmed"] and not row.get("trial")]


def _session(row):
    return row.get("session") or f"historico:{row.get('audit_source')}:{int(row['completed_at']) // 7200}"


def holdout(rows, mode):
    matches = [row for row in rows if row["mode"] == mode]
    sessions = tuple(dict.fromkeys(_session(row) for row in matches))[-2:]
    all_maps = {_map(row) for row in matches} - {""}
    recent_maps = tuple(dict.fromkeys(_map(row) for row in matches if _session(row) in sessions and _map(row)))
    reserved_maps = {recent_maps[-1]} if recent_maps and len(all_maps) > 1 else set()
    search = [row for row in matches if _session(row) not in sessions and _map(row) not in reserved_maps]
    return search, sessions, reserved_maps


def trophy_model(rows, brawler):
    """Estimate the signed receipt by result in a sampled starting trophy band."""
    eligible = [row for row in rows if type(row.get("started_trophies")) is int
                and type(row.get("observed_delta")) is int]
    focus = [row for row in eligible if row["brawler"] == brawler]
    if not focus:
        return {}
    band = focus[-1]["started_trophies"] // 100
    totals, samples = Counter(), Counter()
    for row in eligible:
        if row["started_trophies"] // 100 == band:
            result = row["result"]
            totals[result] += row["observed_delta"]
            samples[result] += 1
    if sum(samples.values()) < 20:
        return {}
    return {"band": band, "receipts": dict(samples),
            "values": {result: round(totals[result] / count, 4) for result, count in samples.items() if count >= 5}}


def _position(value):
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(x) in (int, float) for x in value):
        if 200 <= value[0] <= 760 and 49 <= value[1] <= 410:
            return tuple(value)
    return None


def _actor(data):
    point = _position(data.get("position"))
    if point is None:
        return None
    fraction = data.get("fraction")
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        fraction = None
    ammo = data.get("ammo")
    ammo = ammo[0] if ammo and type(ammo[0]) in (int, float) and 0 <= ammo[0] <= 20 else None
    return (point, fraction, ammo, data.get("super") == "ready")


def _opening(row, scene, label):
    view, geo = scene.get("observation") or {}, scene.get("geometry") or {}
    own = _actor(view.get("own") or {})
    if own is None or geo.get("tile") != 32:
        return None
    walls = []
    for wall in geo.get("walls") or ():
        if len(wall) != 4 or not all(type(coord) in (int, float) for coord in wall):
            continue
        x0, y0, x1, y1 = wall
        if not (10 <= x1 - x0 <= 170 and 10 <= y1 - y0 <= 170 and 155 < x0 < 790 and 35 < y0 < 410):
            continue
        x, y = own[0]
        if not (x0 - 13 <= x <= x1 + 13 and y0 - 13 <= y <= y1 + 13):
            walls.append((x0, y0, x1 - x0, y1 - y0))
    objective = geo.get("objective") or {}
    cubes = geo.get("cubes") or {}
    points = objective.get("pickups") or (cubes.get("drops", ()) if isinstance(cubes, dict) else cubes)
    gems = objective.get("gems")
    return {"attempt": row.get("attempt_id"), "map": _map(row), "outcome": outcome(row), "scene": label,
            "own": (own,), "walls": tuple(walls[:48]),
            "allies": tuple(actor for data in view.get("allies", ()) if (actor := _actor(data)) is not None),
            "enemies": tuple(actor for data in view.get("enemies", ()) if (actor := _actor(data)) is not None),
            "holding": bool((scene.get("ball") or {}).get("holding")),
            "gems": gems if type(gems) is int and 0 <= gems <= 29 else None,
            "pickups": tuple(point for each in points if (point := _position(each)) is not None),
            "zones": tuple(point for each in objective.get("zones", ()) if (point := _position(each)) is not None)}


def replay_openings(history, rows, brawler):
    if history is None:
        return ()
    roots = history_roots(Path(history).parent.parent)
    outcomes = {"win": [], "loss": []}
    for row in reversed(rows):
        kind = outcome(row)
        if kind not in outcomes or len(outcomes[kind]) >= 2 or not _map(row):
            continue
        source = roots.get(row.get("audit_source"))
        if source is None or row["brawler"] != brawler:
            continue
        path = source / "logs/gameplay_replays" / str(round(row["completed_at"] * 1000)) / "match.json"
        try:
            saved = read_json(path, {})
        except (OSError, ValueError):
            continue
        if saved.get("match", {}).get("attempt_id") != row.get("attempt_id"):
            continue
        scenes = saved.get("scenes", {})
        ordered = sorted(scenes, key=lambda key: key not in {"possession", "route_change", "super_held", "area-escape"})
        for label in ordered:
            if opening := _opening(row, scenes[label], label):
                outcomes[kind].append(opening)
                break
        if all(len(group) >= 2 for group in outcomes.values()):
            break
    return tuple(opening for index in range(2) for group in outcomes.values() if index < len(group)
                 for opening in (group[index],))


def _percentile(values, fraction):
    values = sorted(values)
    return values[math.ceil(len(values) * fraction) - 1] if values else None


def review_device(history, *, limit=55, reserved_sessions=(), reserved_maps=(), mode=None, brawler=None, selected=None):
    source = read_records(history) if selected is None and history else selected or ()
    rows = [row for row in source if row.get("source") == "device"
            and (row.get("circuit") == CIRCUIT or row.get("training_round"))
            and not row.get("boundary") and not row.get("reconciles_attempt")
            and not row.get("trophy_adjusts") and row.get("session") not in reserved_sessions
            and _map(row) not in reserved_maps and (mode is None or row.get("mode") == mode)
            and (brawler is None or row.get("brawler") == brawler)][-limit:]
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
        if signals(row)["morte_com_gemas"]:
            by_pair.setdefault(f"{row['mode']}/{row['brawler']}", Counter())["morte_com_gemas"] += 1
        for percentile, values in delays.items():
            value = (row.get("gesture_ms") or {}).get(percentile)
            if type(value) is int and value >= 0:
                values.append(value)
    return {"matches": confirmed, "attempts": len(rows), "failures": dict(failures), "pairs": dict(pairs),
            "by_pair": {key: dict(counts) for key, counts in by_pair.items()},
            "latency_samples": len(delays["p50"]),
            "latency_ms": round(median(delays["p50"])) if delays["p50"] else None,
            "latency_p95_ms": _percentile(delays["p95"], .75), "contrast": compare_outcomes(rows)}


def review_replays(directory, *, mode, brawler, training_round, reserved_sessions=(), reserved_maps=()):
    recent = []
    for path in directory.glob("*.json"):
        try:
            recent.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    count = blocked = attempts = 0
    observed = Counter()
    latencies = []
    reserved = set(reserved_sessions)
    attacks = {KINDS[kind] for kind in ("attack", "quick_shot", "charge", "stream", "super", "secondary_attack")}
    for _, file in sorted(recent, reverse=True)[:128]:
        episode = read_json(file, {})
        meta = episode.get("metadata", {})
        if (meta.get("source") != "device" or meta.get("mode") != mode or meta.get("brawler") != brawler
                or meta.get("training_round") != training_round or meta.get("session") in reserved
                or meta.get("trial")
                or reserved_maps and (not _map(meta) or _map(meta) in reserved_maps)):
            continue
        count += 1
        observed.update((episode.get("combat_trace") or {}).get("summary", {}).get("shots", {}))
        info = episode.get("infos", {})
        for confidence, executed, latency, collision in zip(*(info.get(key, ()) for key in (
                "confidence", "executed", "latency_ms", "line_blocked"))):
            if confidence >= .75:
                blocked += bool(collision)
                if executed in attacks and 20 <= latency <= 650:
                    attempts += 1
                    latencies.append(latency)
        if count >= 32:
            break
    return {"episodes": count, "confirmed_actions": attempts, "blocked": blocked,
            "observed_shots": dict(observed),
            "latency_p95_ms": _percentile(latencies, .95)}
