"""Search bounded circuit adjustments and validate their scope with unseen seeds."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
from functools import lru_cache
import logging
import math
import os
from pathlib import Path
import time

from circuit_arena import ARENA_VERSION, SEARCH_CASES, simulate_match
from circuit_campaign import SLOTS
from circuit_field import active_policy
from circuit_policy import SEED_POLICY, STEPS, Tuning, effective, kit, load_policy, read_json, revision, save_json
from circuit_review import review_device
from circuit_rules import BALL, BOUNTY, CIRCUIT, EVENTS, GEMS, KNOCKOUT, SELECTED, TRIO, qualifying_failure
from gameplay_review import read_records, won


LOG = logging.getLogger(__name__)
EXTRAS = tuple(name for name in ("barley", "bull", "colt", "dynamike", "frank", "jacky") if name not in SELECTED)
SIMULATION_SEED = SEED_POLICY.with_name("circuit_top3_sim_policy.json")
MIN_CONFIRMATION_TRIALS = 64
OBJECTIVES = {BALL: "goals", GEMS: "gems", KNOCKOUT: "kills", TRIO: "kills", BOUNTY: "kills"}


def _metrics(outcomes, mode=None):
    consecutive = sum(before.qualified and after.qualified and (mode != KNOCKOUT or before.kills > 0 or after.kills > 0)
                      for before, after in zip(outcomes[::2], outcomes[1::2]))
    latencies = sorted(item.reaction_ms for item in outcomes)
    objectives = sum(getattr(item, OBJECTIVES[mode]) for item in outcomes) if mode in OBJECTIVES else 0
    return {"trials": len(outcomes), "wins": sum(item.won for item in outcomes),
            "qualified": sum(item.qualified for item in outcomes), "score": sum(item.score for item in outcomes),
            "series": consecutive, "objectives": objectives,
            "deaths": sum(item.deaths for item in outcomes), "blocked": sum(item.blocked for item in outcomes),
            "turns": sum(item.turns for item in outcomes), "reaction_ms": latencies[math.ceil(len(latencies) * .95) - 1],
            "goals": sum(item.goals for item in outcomes), "gems": sum(item.gems for item in outcomes),
            "kills": sum(item.kills for item in outcomes)}


def _regression(reference, candidate):
    return (candidate["series"] < reference["series"] or candidate["objectives"] < reference["objectives"]
            or candidate["qualified"] < reference["qualified"] or candidate["wins"] < reference["wins"]
            or candidate["score"] < reference["score"] or candidate["deaths"] > reference["deaths"]
            or candidate["blocked"] > reference["blocked"] or candidate["turns"] > reference["turns"]
            or candidate["reaction_ms"] > reference["reaction_ms"])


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


def _field_calibration(history, focus, model):
    if history is None:
        return {"ready": False, "samples": 0}
    rows = [row for row in read_records(history)
            if row.get("circuit") == CIRCUIT and row.get("source") == "device" and row.get("confirmed") is True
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


def _steps(mode):
    return {name: bounds for name, bounds in STEPS.items() if mode == BALL or name != "extra_goal_lanes"}


def _combination_candidates(reference, evaluate, baseline, *, seed, steps):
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
    if not any(row["candidate"]["score"] > row["reference"]["score"]
               for row in checks[f"{focus.mode}/{focus.brawler}"]):
        return None
    version = revision(candidate)
    offer = {"version": version, "baseline": revision(baseline), "created": time.time(), "focus": asdict(focus),
             "arena": ARENA_VERSION, "slots": list(checks), "confirmation": checks}
    save_json(state / "versions" / f"{version}.json", candidate)
    save_json(state / "field_offers" / f"{version}.json", offer)
    return version


def _run(state, *, samples, history):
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
    focus = next((slot for slot in SLOTS if asdict(slot) == requested), SLOTS[(index - 1) % len(SLOTS)])
    review = review_device(history)
    frame_delay = min(190, max(85, round(review["latency_ms"] * .65))) if review["latency_samples"] >= 8 else 125
    search_start = 1703 + index * 101 if index <= 21 else (1 << 40) + index * 256
    holdout_start = 19237 + index * 127 if index <= 21 else (2 << 40) + index * 256
    search_seeds = tuple(range(search_start, search_start + samples))
    holdout_seeds = tuple(range(holdout_start, holdout_start + samples * 2))
    confirmation_start = (3 << 40) + index * 256
    confirmation_batches = _confirmation_batches(confirmation_start, samples, frame_delay)
    focus_key = f"{focus.mode}/{focus.brawler}"
    reasons = review["by_pair"].get(focus_key, {})
    recurring = sorted((key for key in reasons if key in SEARCH_CASES), key=reasons.get, reverse=True)
    scenario = recurring[index % min(len(recurring), 3)] if recurring else None
    calibrations = {} if arena_changed else previous.get("calibrations", {})
    rival_policy = active_policy(state) if calibrations.get(focus_key, {}).get("ready") else None

    @lru_cache(maxsize=None)
    def evaluate(slot, tuning, seeds, delay=frame_delay):
        nonlocal trials
        trials += len(seeds)
        options = {"frame_delay_ms": delay, "heldout": seeds != search_seeds}
        if rival_policy is not None and slot == focus and seeds != search_seeds:
            options["rival_tuning"] = effective(rival_policy, slot.mode, slot.brawler)
        return _metrics([simulate_match(slot.mode, slot.brawler, tuning, seed, **options,
                                        **({"case": scenario} if scenario and seeds == search_seeds and index % 2 == 0 else {}))
                         for index, seed in enumerate(seeds)], slot.mode)

    reference = effective(policy, focus.mode, focus.brawler)
    base_training = evaluate(focus, reference, search_seeds)
    candidates = []
    report_candidates = []
    steps = _steps(focus.mode)
    for name, (low, high, step) in steps.items():
        for value in (getattr(reference, name) + delta * step for delta in (-2, -1, 1, 2)):
            if low <= value <= high:
                metrics = evaluate(focus, replace(reference, **{name: value}), search_seeds)
                report_candidates.append({"parameter": name, "value": value, "search_score": metrics["score"]})
                if metrics["score"] > base_training["score"] and not _regression(base_training, metrics):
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
        for kind in ("shared", "mode", "kit", "pair"):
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
            if failed or proposed[focus]["score"] <= baseline[focus]["score"]:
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
            delta = sum(check["candidate"]["score"] - check["baseline"]["score"] for check in checked_focus)
            attempt.update(confirmation_delta=delta, confirmation_regressions=confirmation_failed)
            if confirmation_failed or delta <= 0:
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
              "cycle": index, "focus": asdict(focus),
              "policy": revision(policy), "search_seeds": search_seeds, "holdout_seeds": holdout_seeds,
              "confirmation_seeds": tuple(seed for seeds, _ in confirmation_batches for seed in seeds),
              "confirmation_delays_ms": tuple(delay for _, delay in confirmation_batches),
              "holdout_geometry": "distinct", "frame_delay_ms": frame_delay, "observed": review, "candidates": report_candidates,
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


def run_cycle(state, *, samples=8, history=None):
    state = Path(state)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "training.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(state, samples=samples, history=Path(history) if history else None)


def extra_cycle(state, *, samples):
    state = Path(state)
    extra = state / "extras"
    extra.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (extra / "training.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_extra_cycle(state, extra, samples=samples)


def _run_extra_cycle(state, extra, *, samples):
    policy_file = state / "policy.json"
    policy = load_policy(policy_file if policy_file.is_file() else SIMULATION_SEED)
    previous = read_json(extra / "training.json", {})
    index = int(previous.get("cycle", 0)) + 1
    queue = [(mode, name) for mode in EVENTS for name in sorted(EXTRAS, key=lambda item: (kit(item), item))]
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
    simulations = 0

    def evaluate(settings, batch, delay=125):
        nonlocal simulations
        simulations += len(batch)
        return _metrics([simulate_match(mode, name, settings, seed, frame_delay_ms=delay, heldout=batch != seeds)
                         for seed in batch], mode)

    baseline = evaluate(tuning, seeds)
    base_holdout = evaluate(tuning, heldout)
    approved = None
    update = base_holdout
    base_confirmation = approved_confirmation = None
    for parameter, (low, high, step) in _steps(mode).items():
        for value in (getattr(tuning, parameter) - step, getattr(tuning, parameter) + step):
            if not low <= value <= high:
                continue
            candidate = replace(tuning, **{parameter: value})
            compare = evaluate(candidate, seeds)
            if compare["score"] <= baseline["score"] or _regression(baseline, compare):
                continue
            potential = evaluate(candidate, heldout)
            if potential["score"] <= update["score"] or _regression(base_holdout, potential):
                continue
            if base_confirmation is None:
                base_confirmation = [evaluate(tuning, batch, delay) for batch, delay in confirmation_batches]
            confirmed = [evaluate(candidate, batch, delay) for batch, delay in confirmation_batches]
            comparisons = tuple(zip(base_confirmation, confirmed))
            if (any(_regression(base, new) for base, new in comparisons)
                    or sum(new["score"] - base["score"] for base, new in comparisons) <= 0):
                continue
            approved, update, approved_confirmation = candidate, potential, confirmed
    if approved is not None:
        overrides[key] = asdict(approved)
        save_json(extra / "overrides.json", overrides)
    elapsed = max(.01, time.monotonic() - now)
    report = {"source": "simulation-extra", "arena": ARENA_VERSION, "cycle": index,
              "focus": {"mode": mode, "brawler": name, "kit": kit(name)},
              "base_policy": revision(policy), "baseline": base_holdout, "candidate": update,
              "promoted": asdict(approved) if approved else None, "search_seeds": seeds, "holdout_seeds": heldout,
              "confirmation_seeds": tuple(seed for seeds, _ in confirmation_batches for seed in seeds),
              "confirmation_delays_ms": tuple(delay for _, delay in confirmation_batches),
              "confirmation_baseline": base_confirmation,
              "confirmation_candidate": approved_confirmation,
              "simulations": simulations, "simulations_per_hour": round(simulations * 3600 / elapsed),
              "simulations_per_wall_hour": _rolling_rate(extra / "cycles", simulations, elapsed)}
    save_json(extra / "cycles" / f"{index:06d}.json", report)
    save_json(extra / "training.json", report)
    old = extra / "cycles" / f"{index - 96:06d}.json"
    if index > 96 and not read_json(old, {}).get("promoted"):
        old.unlink(missing_ok=True)
    return report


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
    parser.add_argument("--queue", choices=("circuit", "extras"), default="circuit")
    parser.add_argument("--export", type=Path, help="Escreve o último relatório reproduzível e a política")
    args = parser.parse_args()
    if args.cycles < 0:
        parser.error("A quantidade de ciclos deve ser não negativa.")
    os.nice(12)
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        if allowed:
            os.sched_setaffinity(0, {max(allowed)})
    remaining = args.cycles
    while not args.cycles or remaining > 0:
        try:
            if args.queue == "extras":
                report = extra_cycle(args.state_dir, samples=args.samples)
            else:
                report = run_cycle(args.state_dir, samples=args.samples, history=args.history)
        except BlockingIOError:
            parser.error("Já há um treino usando esse diretório de estado.")
        print(f"Ciclo {report['cycle']} · {report['focus']['mode']}/{report['focus']['brawler']} · "
              f"{'promovido' if report.get('accepted') or report.get('promoted') else 'referência mantida'}", flush=True)
        if args.export:
            save_json(args.export, {"report": report, "policy": load_policy(args.state_dir / "policy.json")})
        remaining -= 1
        if not args.cycles:
            time.sleep(1)


if __name__ == "__main__":
    main()
