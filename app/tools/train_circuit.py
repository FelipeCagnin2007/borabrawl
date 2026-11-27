"""Search bounded circuit adjustments and validate their scope with unseen seeds."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from statistics import median
import time

from circuit_campaign import SLOTS
from circuit_policy import SEED_POLICY, STEPS, Tuning, effective, kit, load_policy, read_json, revision, save_json
from circuit_rules import CIRCUIT, EVENTS, SELECTED
from circuit_simulator import simulate_match


LOG = logging.getLogger(__name__)
EXTRAS = tuple(name for name in ("barley", "bull", "colt", "dynamike", "frank", "jacky") if name not in SELECTED)
SIMULATION_SEED = SEED_POLICY.with_name("circuit_top3_sim_policy.json")


def _metrics(outcomes):
    return {"trials": len(outcomes), "wins": sum(item.won for item in outcomes),
            "qualified": sum(item.qualified for item in outcomes), "score": sum(item.score for item in outcomes),
            "deaths": sum(item.deaths for item in outcomes), "blocked": sum(item.blocked for item in outcomes),
            "turns": sum(item.turns for item in outcomes), "reaction_ms": int(median(item.reaction_ms for item in outcomes)),
            "goals": sum(item.goals for item in outcomes), "gems": sum(item.gems for item in outcomes),
            "kills": sum(item.kills for item in outcomes)}


def _regression(reference, candidate):
    return (candidate["qualified"] < reference["qualified"] or candidate["wins"] < reference["wins"]
            or candidate["score"] < reference["score"] or candidate["deaths"] > reference["deaths"]
            or candidate["blocked"] > reference["blocked"] or candidate["turns"] > reference["turns"]
            or candidate["reaction_ms"] > reference["reaction_ms"])


def _scope(policy, kind, focus, name, value):
    candidate = deepcopy(policy)
    if kind == "shared":
        overrides = candidate["shared"]
    elif kind == "mode":
        overrides = candidate["modes"].setdefault(focus.mode, {})
    elif kind == "kit":
        overrides = candidate["kits"].setdefault(f"{focus.mode}/{kit(focus.brawler)}", {})
    else:
        overrides = candidate["pairs"].setdefault(f"{focus.mode}/{focus.brawler}", {})
    overrides[name] = value
    return candidate


def _review(history):
    if not history or not history.is_file():
        return {"matches": 0, "failures": {}, "latency_ms": None}
    recent = []
    with history.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("started") is not False and item.get("confirmed") is True:
                recent.append(item)
                if len(recent) > 55:
                    recent.pop(0)
    counts = Counter()
    delays = []
    for row in recent:
        combat = row.get("combat") or {}
        if row.get("mode") == "brawl-ball" and combat.get("possessions") and not row.get("own_goals"):
            counts["posse_sem_gol"] += 1
        if combat.get("route_changes"):
            counts["rota_recalculada"] += 1
        if (row.get("statistics") or {}).get("deaths", 0) not in (0, None):
            counts["morte"] += 1
        if isinstance((value := (row.get("gesture_ms") or {}).get("p50")), int):
            delays.append(value)
    return {"matches": len(recent), "failures": dict(counts), "latency_ms": int(median(delays)) if delays else None}


def _run(state, *, samples, history):
    started_at = time.monotonic()
    trials = 0
    policy_file = state / "policy.json"
    policy = load_policy(policy_file if policy_file.is_file() else SIMULATION_SEED)
    previous = read_json(state / "training.json", {})
    index = int(previous.get("cycle", 0)) + 1
    requested = read_json(state / "focus.json", {})
    focus = next((slot for slot in SLOTS if asdict(slot) == requested), SLOTS[(index - 1) % len(SLOTS)])
    review = _review(history)
    if not review["matches"] and previous.get("observed", {}).get("matches"):
        review = previous["observed"]
    frame_delay = min(190, max(85, review["latency_ms"] // 2)) if review["latency_ms"] else 125
    search_start = 1703 + index * 101 if index <= 21 else (1 << 40) + index * 256
    holdout_start = 19237 + index * 127 if index <= 21 else (2 << 40) + index * 256
    search_seeds = tuple(range(search_start, search_start + samples))
    holdout_seeds = tuple(range(holdout_start, holdout_start + samples * 2))

    @lru_cache(maxsize=None)
    def evaluate(slot, tuning, seeds):
        nonlocal trials
        trials += len(seeds)
        return _metrics([simulate_match(slot.mode, slot.brawler, tuning, seed, frame_delay_ms=frame_delay,
                                        heldout=seeds == holdout_seeds) for seed in seeds])

    reference = effective(policy, focus.mode, focus.brawler)
    base_training = evaluate(focus, reference, search_seeds)
    candidates = []
    report_candidates = []
    for name, (low, high, step) in STEPS.items():
        for value in (getattr(reference, name) + delta * step for delta in (-2, -1, 1, 2)):
            if low <= value <= high:
                metrics = evaluate(focus, replace(reference, **{name: value}), search_seeds)
                report_candidates.append({"parameter": name, "value": value, "search_score": metrics["score"]})
                if metrics["score"] > base_training["score"] and not _regression(base_training, metrics):
                    candidates.append((metrics["score"], name, value))
    accepted = None
    for _, name, value in sorted(candidates, reverse=True):
        for kind in ("shared", "mode", "kit", "pair"):
            candidate = _scope(policy, kind, focus, name, value)
            changed = [slot for slot in SLOTS if effective(policy, slot.mode, slot.brawler)
                       != effective(candidate, slot.mode, slot.brawler)]
            if focus not in changed:
                continue
            baseline = {slot: evaluate(slot, effective(policy, slot.mode, slot.brawler), holdout_seeds)
                        for slot in SLOTS}
            proposed = {slot: evaluate(slot, effective(candidate, slot.mode, slot.brawler), holdout_seeds)
                        if slot in changed else baseline[slot] for slot in SLOTS}
            failed = [f"{slot.mode}/{slot.brawler}" for slot in SLOTS if _regression(baseline[slot], proposed[slot])]
            report_candidates.append({"parameter": name, "value": value, "scope": kind, "regressions": failed,
                                      "holdout_delta": proposed[focus]["score"] - baseline[focus]["score"]})
            if failed or proposed[focus]["score"] <= baseline[focus]["score"]:
                continue
            accepted = {"scope": kind, "parameter": name, "value": value, "previous": revision(policy),
                        "baseline": {f"{slot.mode}/{slot.brawler}": baseline[slot] for slot in SLOTS},
                        "candidate": {f"{slot.mode}/{slot.brawler}": proposed[slot] for slot in SLOTS}}
            policy = candidate
            break
        if accepted:
            break
    results = [{**asdict(slot), **evaluate(slot, effective(policy, slot.mode, slot.brawler), holdout_seeds)}
               for slot in SLOTS]
    elapsed = round(max(0.01, time.monotonic() - started_at), 2)
    report = {"schema": 1, "circuit": CIRCUIT, "source": "simulation", "cycle": index, "focus": asdict(focus),
              "policy": revision(policy), "search_seeds": search_seeds, "holdout_seeds": holdout_seeds,
              "holdout_geometry": "distinct", "frame_delay_ms": frame_delay, "observed": review, "candidates": report_candidates,
              "accepted": accepted, "results": results, "simulations": trials, "duration_seconds": elapsed,
              "simulations_per_hour": round(trials * 3600 / elapsed)}
    save_json(state / "versions" / f"{revision(policy)}.json", policy)
    save_json(state / "cycles" / f"{index:06d}.json", report)
    if accepted or not policy_file.is_file():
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
    extra = state / "extras"
    policy_file = state / "policy.json"
    policy = load_policy(policy_file if policy_file.is_file() else SIMULATION_SEED)
    previous = read_json(extra / "training.json", {})
    index = int(previous.get("cycle", 0)) + 1
    queue = [(mode, name) for mode in EVENTS for name in sorted(EXTRAS, key=lambda item: (kit(item), item))]
    mode, name = queue[(index - 1) % len(queue)]
    key = f"{mode}/{name}"
    overrides = read_json(extra / "overrides.json", {})
    tuning = Tuning(**overrides[key]) if key in overrides else effective(policy, mode, name)
    now = time.monotonic()
    seeds = tuple(range(521213 + index * 149, 521213 + index * 149 + samples))
    heldout = tuple(range(823133 + index * 137, 823133 + index * 137 + samples * 2))
    simulations = 0

    def evaluate(settings, batch):
        nonlocal simulations
        simulations += len(batch)
        return _metrics([simulate_match(mode, name, settings, seed, heldout=batch == heldout) for seed in batch])

    baseline = evaluate(tuning, seeds)
    base_holdout = evaluate(tuning, heldout)
    approved = None
    update = base_holdout
    for parameter, (low, high, step) in STEPS.items():
        for value in (getattr(tuning, parameter) - step, getattr(tuning, parameter) + step):
            if not low <= value <= high:
                continue
            candidate = replace(tuning, **{parameter: value})
            compare = evaluate(candidate, seeds)
            if compare["score"] <= baseline["score"] or _regression(baseline, compare):
                continue
            potential = evaluate(candidate, heldout)
            if potential["score"] > update["score"] and not _regression(base_holdout, potential):
                approved, update = candidate, potential
    if approved is not None:
        overrides[key] = asdict(approved)
        save_json(extra / "overrides.json", overrides)
    elapsed = max(.01, time.monotonic() - now)
    report = {"source": "simulation-extra", "cycle": index, "focus": {"mode": mode, "brawler": name, "kit": kit(name)},
              "base_policy": revision(policy), "baseline": base_holdout, "candidate": update,
              "promoted": asdict(approved) if approved else None, "search_seeds": seeds, "holdout_seeds": heldout,
              "simulations": simulations, "simulations_per_hour": round(simulations * 3600 / elapsed)}
    save_json(extra / "cycles" / f"{index:06d}.json", report)
    save_json(extra / "training.json", report)
    old = extra / "cycles" / f"{index - 96:06d}.json"
    if index > 96 and not read_json(old, {}).get("promoted"):
        old.unlink(missing_ok=True)
    return report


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
