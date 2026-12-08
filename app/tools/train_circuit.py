"""Search bounded circuit adjustments and validate their scope with unseen seeds."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
from functools import lru_cache
from itertools import islice
import logging
import math
import os
from pathlib import Path
from multiprocessing import get_context
import time

from circuit_audit import compare_outcomes
from circuit_arena import ARENA_VERSION, SEARCH_CASES, simulate_match
from circuit_campaign import SLOTS
from circuit_combat_study import enabled_features
from circuit_field import active_policy
from circuit_policy import SEED_POLICY, STEPS, Tuning, effective, kit, load_policy, read_json, revision, save_json
from circuit_review import calibration_rows, holdout, replay_openings, review_device, review_replays, trophy_model
from circuit_rules import BALL, BOUNTY, CIRCUIT, EVENTS, GEMS, HEIST, KNOCKOUT, SELECTED, TRIO, ZONE, qualifying_failure
from circuit_scenarios import role_opening
from circuit_training_plan import load_plan
from gameplay_review import MatchSlot, read_records, won
from utils import normalize_brawler_name


LOG = logging.getLogger(__name__)
EXTRAS = tuple(name for name in ("barley", "bull", "colt", "dynamike", "frank", "jacky") if name not in SELECTED)
SIMULATION_SEED = SEED_POLICY.with_name("circuit_top3_sim_policy.json")
MIN_CONFIRMATION_TRIALS = 64
OBJECTIVES = {BALL: "goals", GEMS: "gems", KNOCKOUT: "kills", TRIO: "kills", BOUNTY: "kills"}
PREFERRED_MODES = (BALL, KNOCKOUT, TRIO, ZONE, GEMS, BOUNTY, HEIST)
TRAINING_ORDER = sorted(SLOTS, key=lambda slot: PREFERRED_MODES.index(slot.mode))


def _metrics(outcomes, mode=None, trophies=None):
    consecutive = sum(before.qualified and after.qualified and (mode != KNOCKOUT or before.kills > 0 or after.kills > 0)
                      for before, after in zip(outcomes[::2], outcomes[1::2]))
    latencies = sorted(item.reaction_ms for item in outcomes)
    objectives = sum(getattr(item, OBJECTIVES[mode]) for item in outcomes) if mode in OBJECTIVES else sum(
        getattr(item, "objective_value", 0) for item in outcomes)
    values = (trophies or {}).get("values", {})
    expected = [values.get(getattr(item, "result", None)) for item in outcomes]
    return {"trials": len(outcomes), "wins": sum(item.won for item in outcomes),
            "qualified": sum(item.qualified for item in outcomes), "score": sum(item.score for item in outcomes),
            "series": consecutive, "objectives": objectives,
            "deaths": sum(item.deaths for item in outcomes), "blocked": sum(item.blocked for item in outcomes),
            "area_exposure_ms": sum(getattr(item, "area_exposure_ms", 0) for item in outcomes),
            "area_deaths": sum(getattr(item, "area_deaths", 0) for item in outcomes),
            "turns": sum(item.turns for item in outcomes), "reaction_ms": latencies[math.ceil(len(latencies) * .95) - 1],
            "goals": sum(item.goals for item in outcomes), "gems": sum(item.gems for item in outcomes),
            "kills": sum(item.kills for item in outcomes), "estimated_trophies": (
                round(sum(expected) / len(expected), 4) if expected and None not in expected else None),
            "trophy_model": trophies or None}


def _simulate_group(group):
    return [simulate_match(mode, name, tuning, seed, **options)
            for mode, name, tuning, seed, options in group]


def simulate_batch(mode, name, tuning, seeds, options, *, pool=None, scenario=None):
    cases = scenario if isinstance(scenario, tuple) else (scenario,) if scenario else ()
    batch = [(mode, name, tuning, seed, {**options, "case": cases[(index // 2) % len(cases)]}
              if cases and index % 2 == 0 else options)
             for index, seed in enumerate(seeds)]
    if pool is None or len(batch) < 8:
        return _simulate_group(batch)
    size = min(16, max(4, math.ceil(len(batch) / 3)))
    items = iter(batch)
    groups = list(iter(lambda: tuple(islice(items, size)), ()))
    return [outcome for group in pool.map(_simulate_group, groups) for outcome in group]


def _regression(reference, candidate):
    before = reference.get("estimated_trophies")
    after = candidate.get("estimated_trophies")
    return (candidate["series"] < reference["series"] or candidate["objectives"] < reference["objectives"]
            or candidate["qualified"] < reference["qualified"] or candidate["wins"] < reference["wins"]
            or candidate["score"] < reference["score"] or candidate["deaths"] > reference["deaths"]
            or candidate["blocked"] > reference["blocked"] or candidate["turns"] > reference["turns"]
            or candidate.get("area_deaths", 0) > reference.get("area_deaths", 0)
            or before is not None and after is not None and after < before
            or candidate["reaction_ms"] > reference["reaction_ms"])


def _gain(reference, candidate):
    return (candidate["score"] - reference["score"],
            reference.get("area_exposure_ms", 0) - candidate.get("area_exposure_ms", 0))


def _confirmation_batches(start, samples, frame_delay_ms):
    size = max(MIN_CONFIRMATION_TRIALS, samples * 2)
    alternate = 100 if frame_delay_ms >= 113 else 125
    return ((tuple(range(start, start + size)), frame_delay_ms),
            (tuple(range(start + size, start + size * 2)), alternate))


def _scope(policy, kind, focus, changes):
    candidate = deepcopy(policy)
    if kind == "shared":
        overrides = candidate["shared"]
    elif kind == "mode":
        overrides = candidate["modes"].setdefault(focus.mode, {})
    elif kind == "kit":
        overrides = candidate["kits"].setdefault(f"{focus.mode}/{kit(focus.brawler)}", {})
    else:
        overrides = candidate["pairs"].setdefault(f"{focus.mode}/{focus.brawler}", {})
    overrides.update(changes)
    return candidate


def _verified_scopes(policy, focus, changes):
    if "role_play" in changes:
        return ("pair",)
    if "objective_play" not in changes:
        return ("shared", "mode", "kit", "pair")
    peers = [slot for slot in SLOTS if slot != focus and
             all(getattr(effective(policy, slot.mode, slot.brawler), name) == value for name, value in changes.items())]
    scopes = []
    if sum(slot.mode == focus.mode for slot in peers) >= 2:
        scopes.append("mode")
    if any(slot.mode == focus.mode and kit(slot.brawler) == kit(focus.brawler) for slot in peers):
        scopes.append("kit")
    return (*scopes, "pair")


def _field_calibration(history, focus, model):
    if history is None:
        return {"ready": False, "samples": 0}
    rows = [row for row in read_records(history)
            if (row.get("circuit") == CIRCUIT or row.get("training_round"))
            and row.get("profile") != "collab"
            and row.get("source") == "device" and row.get("confirmed") is True
            and row.get("started") is True and not row.get("trial") and row.get("session")
            and row["mode"] == focus.mode and row.get("brawler") == focus.brawler]
    if not rows:
        return {"ready": False, "samples": 0}
    context = ("venue", "engine", "game_build", "strategy")
    sessions = defaultdict(list)
    for row in rows:
        if all(row.get(key) == rows[-1].get(key) for key in context):
            sessions[row["session"]].append(row)
    # Keep complete recent sessions out of the scenario tuning set.
    keys = list(sessions)[-2:]
    reserve = [row for key in keys for row in sessions[key]] if len(sessions) >= 3 else []
    maps = {row.get("map_id") or row.get("map") for row in reserve} - {None, ""}
    if len(reserve) < 12 or len(maps) < 2:
        return {"ready": False, "samples": len(reserve)}
    actual = {"wins": sum(won(focus.mode, row["result"]) for row in reserve) / len(reserve),
              "qualified": sum(not qualifying_failure(focus.mode, row) for row in reserve) / len(reserve),
              "deaths": sum((row.get("statistics") or {}).get("deaths") or row.get("respawns_seen", 0)
                            for row in reserve) / len(reserve)}
    simulated = {key: model[key] / model["trials"] for key in actual}
    errors = {key: round(abs(actual[key] - simulated[key]), 4) for key in actual}
    return {"ready": max(errors.values()) <= .25, "samples": len(reserve), "maps": len(maps), "errors": errors}


def _steps(mode, *, official=False):
    return {name: bounds for name, bounds in STEPS.items()
            if (mode == BALL or name != "extra_goal_lanes") and (official or name != "role_play")}


def _combination_candidates(reference, evaluate, baseline, *, seed, steps):
    steps = {name: bounds for name, bounds in steps.items() if name != "role_play"}
    if len(steps) < 2:
        return [], False
    try:
        import optuna
    except ImportError:
        return [], False
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    results = {}

    def score(trial):
        proposed = {}
        for name, (low, high, step) in steps.items():
            current = getattr(reference, name)
            choices = tuple(value for value in range(current - 2 * step, current + 2 * step + 1, step)
                            if low <= value <= high)
            value = trial.suggest_categorical(name, choices)
            if value != current:
                proposed[name] = value
        if len(proposed) < 2:
            return float(baseline["score"])
        metrics = evaluate(replace(reference, **proposed))
        if _regression(baseline, metrics):
            return float(baseline["score"] - 1)
        if metrics["score"] > baseline["score"]:
            results[tuple(proposed.items())] = metrics["score"]
        return float(metrics["score"])

    study.optimize(score, n_trials=12)
    return [(score, dict(changes)) for changes, score in results.items()], True


def _field_offer(state, accepted, focus, evaluate, batches):
    baseline = active_policy(state)
    candidate = _scope(baseline, accepted["scope"], focus, accepted["changes"])
    changed = [slot for slot in SLOTS if effective(baseline, slot.mode, slot.brawler)
               != effective(candidate, slot.mode, slot.brawler)]
    if focus not in changed:
        return None
    checks = {}
    for slot in changed:
        before, after = (effective(policy, slot.mode, slot.brawler) for policy in (baseline, candidate))
        comparison = [{"latency_ms": delay, "reference": evaluate(slot, before, seeds, delay),
                       "candidate": evaluate(slot, after, seeds, delay)} for seeds, delay in batches]
        if any(_regression(row["reference"], row["candidate"]) for row in comparison):
            return None
        checks[f"{slot.mode}/{slot.brawler}"] = comparison
    if not any(_gain(row["reference"], row["candidate"]) > (0, 0)
               for row in checks[f"{focus.mode}/{focus.brawler}"]):
        return None
    version = revision(candidate)
    offer = {"version": version, "baseline": revision(baseline), "created": time.time(), "focus": asdict(focus),
             "arena": ARENA_VERSION, "slots": list(checks), "confirmation": checks}
    save_json(state / "versions" / f"{version}.json", candidate)
    save_json(state / "field_offers" / f"{version}.json", offer)
    return version


def _review_focus(state, history, focus, round_id, index, *, rows=None):
    rows = calibration_rows(history) if rows is None else rows
    search_rows, reserved, maps = holdout(rows, focus.mode)
    review = review_device(history, mode=focus.mode, selected=search_rows)
    # Keep interruptions visible without treating them as tactical outcomes.
    recent = review_device(history, mode=focus.mode, brawler=focus.brawler, limit=30)
    technical = ("lancamento_sem_partida", "desconexao_por_inatividade", "evidencia_incompleta")
    review["recent_phone_attempts"] = {"attempts": recent["attempts"], "confirmed": recent["matches"],
                                       **{key: recent["failures"].get(key, 0) for key in technical}}
    delay = min(190, max(85, round(review["latency_ms"] * .65))) if review["latency_samples"] >= 8 else 125
    replay = review_replays(state / "episodes", mode=focus.mode, brawler=focus.brawler,
                           training_round=round_id, reserved_sessions=reserved, reserved_maps=maps)
    reasons = dict(review["by_pair"].get(f"{focus.mode}/{focus.brawler}", {}))
    if replay["blocked"] >= 6:
        reasons["linha_bloqueada"] = max(1, reasons.get("linha_bloqueada", 0))
    if replay["confirmed_actions"] >= 8 and replay["latency_p95_ms"] > 300:
        reasons["latencia_alta"] = max(1, reasons.get("latencia_alta", 0))
    contrast = compare_outcomes([row for row in search_rows if row["brawler"] == focus.brawler])

    def priority(key):
        gap = contrast["gaps"].get(key)
        excess = gap["loss_minus_win"] if gap and gap["weight"] >= 3 else 0
        return excess, reasons[key]

    recurring = sorted((key for key in reasons if key in SEARCH_CASES), key=priority, reverse=True)
    openings = replay_openings(history, search_rows, focus.brawler)
    fallback = (recurring[index % min(len(recurring), 3)],) if recurring else ()
    annotated = role_opening(focus.mode, focus.brawler)
    scenario = (annotated, *openings, *fallback)
    review["split"] = {"sessions": reserved, "maps": sorted(maps, key=str), "search": len(search_rows),
                       "replay_openings": len(openings), "video_opening": annotated["scenario"]}
    review["trophy_model"] = trophy_model(search_rows, focus.brawler)
    review["pair_contrast"] = contrast
    return review, replay, delay, scenario


def _run(state, *, samples, history, pool=None):
    started_at = time.monotonic()
    trials = 0
    policy_file = state / "policy.json"
    previous = read_json(state / "training.json", {})
    policy = load_policy(policy_file if policy_file.is_file() else SIMULATION_SEED)
    arena_changed = policy_file.is_file() and previous.get("arena") != ARENA_VERSION
    if arena_changed:
        save_json(state / "versions" / f"{revision(policy)}.json", policy)
        policy = active_policy(state)
    index = int(previous.get("cycle", 0)) + 1
    requested = read_json(state / "focus.json", {})
    on_phone = next((slot for slot in SLOTS if asdict(slot) == requested), None)
    rotated = index - index // 3 - 1 if on_phone else index - 1
    focus = on_phone if on_phone and index % 3 == 0 else TRAINING_ORDER[rotated % len(SLOTS)]
    round_info = read_json(state / "round.json", {})
    device_rows = calibration_rows(history)
    review, replay, frame_delay, scenario = _review_focus(state, history, focus, round_info.get("id"), index,
                                                         rows=device_rows)
    search_start = 1703 + index * 101 if index <= 21 else (1 << 40) + index * 256
    holdout_start = 19237 + index * 127 if index <= 21 else (2 << 40) + index * 256
    seed_offset = int(revision(round_info["id"])[:8], 16) << 16 if round_info.get("id") else 0
    search_start += seed_offset
    holdout_start += seed_offset
    search_seeds = tuple(range(search_start, search_start + samples))
    holdout_seeds = tuple(range(holdout_start, holdout_start + samples * 2))
    confirmation_start = (3 << 40) + index * 256 + seed_offset
    confirmation_batches = _confirmation_batches(confirmation_start, samples, frame_delay)
    focus_key = f"{focus.mode}/{focus.brawler}"
    calibrations = {} if arena_changed else previous.get("calibrations", {})
    rival_policy = active_policy(state) if calibrations.get(focus_key, {}).get("ready") else None

    @lru_cache(maxsize=len(SLOTS))
    def model(slot):
        if slot == focus:
            return review["trophy_model"]
        return trophy_model(holdout(device_rows, slot.mode)[0], slot.brawler)

    @lru_cache(maxsize=None)
    def evaluate(slot, tuning, seeds, delay=frame_delay):
        nonlocal trials
        trials += len(seeds)
        options = {"frame_delay_ms": delay, "heldout": seeds != search_seeds}
        if rival_policy is not None and slot == focus and seeds != search_seeds:
            options["rival_tuning"] = effective(rival_policy, slot.mode, slot.brawler)
        if features := enabled_features(state, slot):
            options["combat_features"] = features
        return _metrics(simulate_batch(slot.mode, slot.brawler, tuning, seeds, options, pool=pool,
                                      scenario=scenario if seeds == search_seeds and slot == focus else None),
                        slot.mode, model(slot))

    reference = effective(policy, focus.mode, focus.brawler)
    base_training = evaluate(focus, reference, search_seeds)
    candidates = []
    report_candidates = []
    steps = _steps(focus.mode, official=True)
    for name, (low, high, step) in steps.items():
        for value in (getattr(reference, name) + delta * step for delta in (-2, -1, 1, 2)):
            if low <= value <= high:
                metrics = evaluate(focus, replace(reference, **{name: value}), search_seeds)
                report_candidates.append({"parameter": name, "value": value, "search_score": metrics["score"]})
                if _gain(base_training, metrics) > (0, 0) and not _regression(base_training, metrics):
                    candidates.append((metrics["score"], {name: value}))
    stagnation = {} if arena_changed else previous.get("stagnation", {})
    extra_options, used_optuna = (_combination_candidates(reference, lambda tuning: evaluate(focus, tuning, search_seeds),
                                                          base_training, seed=index, steps=steps)
                                  if stagnation.get(focus_key, 0) >= 3 else ([], False))
    candidates.extend(extra_options)
    accepted = None
    field_offer = None
    for _, changes in sorted(candidates, key=lambda item: item[0], reverse=True):
        detail = {"changes": changes}
        if len(changes) == 1:
            name, value = next(iter(changes.items()))
            detail.update(parameter=name, value=value)
        for kind in _verified_scopes(policy, focus, changes):
            candidate = _scope(policy, kind, focus, changes)
            changed = [slot for slot in SLOTS if effective(policy, slot.mode, slot.brawler)
                       != effective(candidate, slot.mode, slot.brawler)]
            if focus not in changed:
                continue
            baseline = {slot: evaluate(slot, effective(policy, slot.mode, slot.brawler), holdout_seeds)
                        for slot in SLOTS}
            proposed = {slot: evaluate(slot, effective(candidate, slot.mode, slot.brawler), holdout_seeds)
                        if slot in changed else baseline[slot] for slot in SLOTS}
            failed = [f"{slot.mode}/{slot.brawler}" for slot in SLOTS if _regression(baseline[slot], proposed[slot])]
            attempt = {**detail, "scope": kind, "regressions": failed,
                       "holdout_delta": proposed[focus]["score"] - baseline[focus]["score"]}
            report_candidates.append(attempt)
            if failed or _gain(baseline[focus], proposed[focus]) <= (0, 0):
                continue
            confirmation = {}
            confirmation_failed = []
            for slot in changed:
                original = effective(policy, slot.mode, slot.brawler)
                updated = effective(candidate, slot.mode, slot.brawler)
                key = f"{slot.mode}/{slot.brawler}"
                checks = [{"frame_delay_ms": delay, "baseline": evaluate(slot, original, seeds, delay),
                           "candidate": evaluate(slot, updated, seeds, delay)} for seeds, delay in confirmation_batches]
                confirmation[key] = checks
                if any(_regression(check["baseline"], check["candidate"]) for check in checks):
                    confirmation_failed.append(key)
            checked_focus = confirmation[f"{focus.mode}/{focus.brawler}"]
            gains = [_gain(check["baseline"], check["candidate"]) for check in checked_focus]
            delta, area_saved = (sum(values) for values in zip(*gains))
            attempt.update(confirmation_delta=delta, confirmation_area_saved_ms=area_saved,
                           confirmation_regressions=confirmation_failed)
            if confirmation_failed or (delta, area_saved) <= (0, 0):
                continue
            accepted = {**detail, "scope": kind, "previous": revision(policy),
                        "baseline": {f"{slot.mode}/{slot.brawler}": baseline[slot] for slot in SLOTS},
                        "candidate": {f"{slot.mode}/{slot.brawler}": proposed[slot] for slot in SLOTS},
                        "confirmation": confirmation}
            policy = candidate
            break
        if accepted:
            break
    results = [{**asdict(slot), **evaluate(slot, effective(policy, slot.mode, slot.brawler), holdout_seeds)}
               for slot in SLOTS]
    if accepted:
        field_offer = _field_offer(state, accepted, focus, evaluate, confirmation_batches)
    stagnation[focus_key] = 0 if accepted else stagnation.get(focus_key, 0) + 1
    calibrations[focus_key] = _field_calibration(history, focus, evaluate(focus, reference, holdout_seeds))
    elapsed = round(max(0.01, time.monotonic() - started_at), 2)
    report = {"schema": 2, "arena": ARENA_VERSION, "circuit": CIRCUIT, "source": "simulation",
              "training_round": round_info.get("id"),
              "cycle": index, "focus": asdict(focus),
              "policy": revision(policy), "search_seeds": search_seeds, "holdout_seeds": holdout_seeds,
              "confirmation_seeds": tuple(seed for seeds, _ in confirmation_batches for seed in seeds),
              "confirmation_delays_ms": tuple(delay for _, delay in confirmation_batches),
              "holdout_geometry": "distinct", "frame_delay_ms": frame_delay, "observed": review, "candidates": report_candidates,
              "replay_observations": replay,
              "accepted": accepted, "results": results, "simulations": trials, "duration_seconds": elapsed,
              "stagnation": stagnation, "optimizer": "bounded+tpe" if used_optuna else "bounded",
              "field_offer": field_offer, "calibrations": calibrations, "self_play": rival_policy is not None,
              "search_case": scenario,
              "simulations_per_hour": round(trials * 3600 / elapsed)}
    report["simulations_per_wall_hour"] = _rolling_rate(state / "cycles", trials, elapsed)
    save_json(state / "versions" / f"{revision(policy)}.json", policy)
    save_json(state / "cycles" / f"{index:06d}.json", report)
    if accepted or arena_changed or not policy_file.is_file():
        save_json(policy_file, policy)
    save_json(state / "training.json", report)
    if requested and read_json(state / "focus.json", {}) == requested:
        (state / "focus.json").unlink(missing_ok=True)
    old = state / "cycles" / f"{index - 128:06d}.json"
    if index > 128 and not read_json(old, {}).get("accepted"):
        old.unlink(missing_ok=True)
    return report


def run_cycle(state, *, samples=8, history=None, pool=None):
    state = Path(state)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "training.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(state, samples=samples, history=Path(history) if history else None, pool=pool)


def extra_cycle(state, *, samples, pool=None):
    state = Path(state)
    extra = state / "extras"
    extra.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (extra / "training.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_extra_cycle(state, extra, samples=samples, pool=pool)


def _run_extra_cycle(state, extra, *, samples, pool=None):
    policy_file = state / "policy.json"
    policy = load_policy(policy_file if policy_file.is_file() else SIMULATION_SEED)
    previous = read_json(extra / "training.json", {})
    index = int(previous.get("cycle", 0)) + 1
    from brawl_ball_catalog import load_catalog

    names = {normalize_brawler_name(profile.name) for profile in load_catalog().roster()} - set(SELECTED)
    queue = [(mode, name) for name in sorted(names or EXTRAS, key=lambda item: (kit(item), item)) for mode in EVENTS]
    mode, name = queue[(index - 1) % len(queue)]
    key = f"{mode}/{name}"
    overrides_path = extra / "overrides.json"
    if overrides_path.is_file() and previous.get("arena") != ARENA_VERSION:
        save_json(extra / "archives" / f"cycle-{index - 1}.json", read_json(overrides_path, {}))
        save_json(overrides_path, {})
    overrides = read_json(overrides_path, {})
    tuning = Tuning(**overrides[key]) if key in overrides else effective(policy, mode, name)
    now = time.monotonic()
    seeds = tuple(range(521213 + index * 149, 521213 + index * 149 + samples))
    heldout = tuple(range(823133 + index * 137, 823133 + index * 137 + samples * 2))
    confirmation_start = (4 << 40) + index * 256
    confirmation_batches = _confirmation_batches(confirmation_start, samples, 125)
    comparison = _search_pair(mode, name, tuning, seeds, heldout, confirmation_batches, pool=pool)
    if comparison["promoted"] is not None:
        overrides[key] = comparison["promoted"]
        save_json(extra / "overrides.json", overrides)
    report = {"source": "simulation-extra", "arena": ARENA_VERSION, "cycle": index,
              "focus": {"mode": mode, "brawler": name, "kit": kit(name)}, "base_policy": revision(policy), **comparison}
    return _save_pair_cycle(extra, report, now)


def _search_pair(mode, name, tuning, seeds, heldout, confirmation_batches, *, frame_delay=125, scenario=None,
                 optimizer_seed=None, pool=None, trophies=None, combat_features=()):
    simulations = 0

    @lru_cache(maxsize=None)
    def evaluate(settings, batch, delay=frame_delay):
        nonlocal simulations
        simulations += len(batch)
        options = {"frame_delay_ms": delay, "heldout": batch != seeds}
        if combat_features:
            options["combat_features"] = combat_features
        return _metrics(simulate_batch(mode, name, settings, batch, options, pool=pool,
                                      scenario=scenario if batch == seeds else None), mode, trophies)

    baseline = evaluate(tuning, seeds)
    base_holdout = evaluate(tuning, heldout)
    approved = None
    update = base_holdout
    base_confirmation = approved_confirmation = None
    steps = _steps(mode)
    candidates = []
    for parameter, (low, high, step) in steps.items():
        current = getattr(tuning, parameter)
        candidates.extend(replace(tuning, **{parameter: value}) for value in (current - step, current + step)
                          if low <= value <= high)
    combinations, used_optuna = ([], False) if optimizer_seed is None else _combination_candidates(
        tuning, lambda settings: evaluate(settings, seeds), baseline, seed=optimizer_seed, steps=steps)
    candidates.extend(replace(tuning, **changes) for _, changes in combinations)
    for candidate in candidates:
        compare = evaluate(candidate, seeds)
        if _gain(baseline, compare) <= (0, 0) or _regression(baseline, compare):
            continue
        potential = evaluate(candidate, heldout)
        if _gain(update, potential) <= (0, 0) or _regression(base_holdout, potential):
            continue
        if base_confirmation is None:
            base_confirmation = [evaluate(tuning, batch, delay) for batch, delay in confirmation_batches]
        confirmed = [evaluate(candidate, batch, delay) for batch, delay in confirmation_batches]
        comparisons = tuple(zip(base_confirmation, confirmed))
        gains = [_gain(base, new) for base, new in comparisons]
        if (any(_regression(base, new) for base, new in comparisons)
                or tuple(sum(values) for values in zip(*gains)) <= (0, 0)):
            continue
        approved, update, approved_confirmation = candidate, potential, confirmed
    return {"baseline": base_holdout, "candidate": update, "promoted": asdict(approved) if approved else None,
            "search_seeds": seeds, "holdout_seeds": heldout,
            "confirmation_seeds": tuple(seed for seeds, _ in confirmation_batches for seed in seeds),
            "confirmation_delays_ms": tuple(delay for _, delay in confirmation_batches),
            "confirmation_baseline": base_confirmation, "confirmation_candidate": approved_confirmation,
            "simulations": simulations, "optimizer": "bounded+tpe" if used_optuna else "bounded"}


def custom_cycle(state, plan, *, samples, history=None, pool=None):
    state = Path(state)
    custom = state / "custom"
    custom.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (custom / "training.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_custom_cycle(state, custom, plan, samples=samples, history=history, pool=pool)


def _run_custom_cycle(state, custom, plan, *, samples, history, pool):
    started = time.monotonic()
    previous = read_json(custom / "training.json", {})
    index = previous.get("cycle", 0) + 1
    queue = [MatchSlot(name, event["mode"]) for event in plan["events"] for name in event["brawlers"]]
    last = previous.get("focus") or {}
    last_slot = MatchSlot(last.get("brawler"), last.get("mode"))
    focus = queue[(queue.index(last_slot) + 1) % len(queue)] if last_slot in queue else queue[0]
    key = f"{focus.mode}/{focus.brawler}"
    results = previous.get("results", {}) if previous.get("arena") == ARENA_VERSION else {}
    progress = results.get(key, {})
    policy = active_policy(state)
    reference = Tuning(**progress["tuning"]) if progress else effective(policy, focus.mode, focus.brawler)
    round_id = read_json(state / "round.json", {}).get("id")
    offset = (int(revision(round_id)[:8], 16) << 16 if round_id else 0) + index * 256
    observed, replay, delay, scenario = _review_focus(state, history, focus, round_id, index)
    search, holdout = (5 << 40) + offset, (6 << 40) + offset
    seeds = tuple(range(search, search + samples))
    heldout = tuple(range(holdout, holdout + samples * 2))
    batches = _confirmation_batches((7 << 40) + offset, samples, delay)
    stagnation = progress.get("stagnation", 0)
    comparison = _search_pair(focus.mode, focus.brawler, reference, seeds, heldout, batches,
                              frame_delay=delay, scenario=scenario, optimizer_seed=index if stagnation >= 3 else None,
                              pool=pool, trophies=observed["trophy_model"], combat_features=enabled_features(state, focus))
    promoted = comparison["promoted"]
    results[key] = {**comparison["candidate"], "cycles": progress.get("cycles", 0) + 1,
                    "adjustments": progress.get("adjustments", 0) + bool(promoted),
                    "stagnation": 0 if promoted else stagnation + 1, "tuning": promoted or asdict(reference)}
    report = {"source": "simulation-custom", "arena": ARENA_VERSION, "cycle": index, "focus": asdict(focus),
              "training_round": round_id, "base_policy": revision(policy), "reference_tuning": asdict(reference),
              "observed": observed, "replay_observations": replay, "search_case": scenario, **comparison}
    return _save_pair_cycle(custom, report, started, results=results)


def _save_pair_cycle(folder, report, started, *, results=None):
    elapsed = max(.01, time.monotonic() - started)
    index, simulations = report["cycle"], report["simulations"]
    cycles = folder / "cycles"
    audit = cycles / f"{index:06d}.json"
    audit.unlink(missing_ok=True)
    report.update(duration_seconds=round(elapsed, 2), simulations_per_hour=round(simulations * 3600 / elapsed),
                  simulations_per_wall_hour=_rolling_rate(cycles, simulations, elapsed))
    save_json(audit, report)
    saved = report if results is None else {**report, "results": results}
    save_json(folder / "training.json", saved)
    old = cycles / f"{index - 96:06d}.json"
    if index > 96 and not read_json(old, {}).get("promoted"):
        old.unlink(missing_ok=True)
    return saved


def _rolling_rate(cycles, simulations, elapsed):
    now = time.time()
    end = now - min(3600, elapsed)
    total = simulations
    for path in sorted(cycles.glob("*.json"), reverse=True):
        try:
            written = path.stat().st_mtime
        except FileNotFoundError:
            continue
        if now - written > 3600:
            break
        previous = read_json(path, {})
        end = max(now - 3600, min(end, written - previous.get("duration_seconds", 0)))
        total += previous.get("simulations", 0)
    return round(total * 3600 / max(.01, now - end))


def main():
    parser = argparse.ArgumentParser(description="Calibração offline do circuito BoraBrawl")
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--cycles", type=int, default=1, help="Use 0 para persistir até receber um sinal de encerramento")
    parser.add_argument("--samples", type=int, choices=range(4, 65), metavar="4–64", default=8)
    parser.add_argument("--queue", choices=("circuit", "extras", "mixed"), default="circuit")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--export", type=Path, help="Escreve o último relatório reproduzível e a política")
    args = parser.parse_args()
    if args.cycles < 0:
        parser.error("A quantidade de ciclos deve ser não negativa.")
    os.nice(12)
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        if allowed:
            os.sched_setaffinity(0, set(sorted(allowed)[-args.workers:]))
    pool = (ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
            if args.workers > 1 else None)
    remaining = args.cycles
    cycle = read_json(args.state_dir / "training.json", {}).get("cycle", 0)
    extra = read_json(args.state_dir / "extras/training.json", {}).get("cycle", 0)
    portfolio_turn = True
    try:
        while not args.cycles or remaining > 0:
            try:
                plan = load_plan(args.state_dir) if args.queue == "mixed" else None
                if plan and plan["kind"] == "top3" and portfolio_turn:
                    from tools.train_modes import run as run_modes

                    report = run_modes(args.state_dir, args.history, pool=pool)
                    portfolio_turn = False
                    if report is not None:
                        if args.export:
                            save_json(args.export, {"report": report})
                        print(f"Treino geral · {report['focus']['mode']}/{report['focus']['brawler']} · "
                              f"{len(report['coverage'])}/{report['total']} · {report['seconds']} s", flush=True)
                        remaining -= 1
                        continue
                portfolio_turn = True
                if plan and plan["kind"] == "custom":
                    report = custom_cycle(args.state_dir, plan, samples=args.samples, history=args.history, pool=pool)
                elif args.queue == "extras" or (args.queue == "mixed" and cycle >= (extra + 1) * 3):
                    report = extra_cycle(args.state_dir, samples=args.samples, pool=pool)
                    extra = report["cycle"]
                else:
                    report = run_cycle(args.state_dir, samples=args.samples, history=args.history, pool=pool)
                    cycle = report["cycle"]
            except BlockingIOError:
                parser.error("Já há um treino usando esse diretório de estado.")
            queue_name = " personalizado" if report["source"] == "simulation-custom" else ""
            print(f"Ciclo{queue_name} {report['cycle']} · {report['focus']['mode']}/{report['focus']['brawler']} · "
                  f"{'ajuste aprovado na arena' if report.get('accepted') or report.get('promoted') else 'referência mantida'}",
                  flush=True)
            if args.export:
                save_json(args.export, {"report": report, "policy": load_policy(args.state_dir / "policy.json")})
            remaining -= 1
    finally:
        if pool is not None:
            pool.shutdown()


if __name__ == "__main__":
    main()
