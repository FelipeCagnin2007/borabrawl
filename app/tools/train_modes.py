"""Run resumable paired simulations and fit a small tactical model on the Ubuntu trainer."""

import argparse
from dataclasses import replace
import fcntl
from functools import partial
from pathlib import Path
import time

from brawl_ball_catalog import load_catalog
from circuit_arena import simulate_match
from circuit_field import active_policy
from circuit_policy import effective, read_json, revision, save_json
from circuit_review import calibration_rows, holdout, replay_openings
from circuit_rules import EVENTS, TRIO
from circuit_scenarios import practice_openings
from gameplay_review import read_records
from mode_training import (
    DEFAULT_SAMPLES, PORTFOLIO_ARENA, best_returns, campaign, directory, finish_review, pair_key, roster, start,
)
from tactical_policy import FEATURES, load_model, train_model


EVIDENCE_KIND = "paired-actions-1"


def _pair(task, *, mode, brawler, reference, candidate, model):
    seed, delay, held_out, case = task
    options = {"portfolio": True, "heldout": held_out, "case": case,
               "frame_delay_ms": delay, "rival_tuning": reference}
    trace = [] if not held_out else None
    before = simulate_match(mode, brawler, reference, seed, **options)
    after = simulate_match(mode, brawler, candidate, seed, coached=True, coach_model=model,
                           coach_trace=trace, **options)
    return seed, before, after, trace


def _stats(rows):
    return {"matches": len(rows), "wins": sum(row.won and row.placement_confirmed for row in rows),
            "qualified": sum(row.qualified and row.placement_confirmed for row in rows),
            "deaths": sum(row.deaths for row in rows), "kills": sum(row.kills for row in rows),
            "contribution": sum(row.objective_value + row.goals + row.gems for row in rows),
            "blocked": sum(row.blocked for row in rows), "turns": sum(row.turns for row in rows),
            "area_deaths": sum(row.area_deaths for row in rows),
            "score": sum(row.score if row.placement_confirmed else row.score - (30 if row.won else 0)
                         for row in rows), "placements": sum(row.placement_confirmed for row in rows)}


def _offered(before, after, mode):
    # Protect real simulated placement, team objective, survival and shot clearance.
    if any(after[key] < before[key] for key in ("wins", "qualified", "contribution")):
        return False
    if any(after[key] > before[key] for key in ("deaths", "blocked", "area_deaths")):
        return False
    return after["score"] > before["score"] and (after["wins"] > before["wins"]
            or after["contribution"] > before["contribution"] or mode == TRIO and after["kills"] > before["kills"])


def _focus(names, coverage, returns, cycle):
    matrix = [(mode, brawler) for mode in EVENTS for brawler in names]
    scored = lambda slot: returns.get(pair_key(*slot), {})
    course = cycle % 10
    if course < 5:
        group = [slot for slot in matrix if scored(slot).get("established") and scored(slot)["rate"] > 0]
    elif course < 8:
        group = [slot for slot in matrix if scored(slot).get("rate", 0) < 115]
    else:
        group = matrix
    unfinished = [slot for slot in matrix if pair_key(*slot) not in coverage]
    if unfinished and (course >= 5 or not group):
        group = [slot for slot in group if slot in unfinished] or unfinished
    counts = {mode: sum(key.startswith(mode + "/") for key in coverage) for mode in EVENTS}
    return min(group or matrix, key=lambda slot: (coverage.get(pair_key(*slot), {}).get("cycle", 0),
                                                   counts[slot[0]], -scored(slot).get("rate", 0), slot))


def _real_samples(state, history):
    samples = []
    finished = [row for row in history if row.get("source") == "device" and row.get("confirmed")
                and (row.get("mode_training") or {}).get("stage") in {"trial", "coverage", "farm"}]
    for row in finished[-48:]:
        attempt = row.get("attempt_id")
        if not attempt or len(attempt) != 32 or any(c not in "0123456789abcdef" for c in attempt):
            continue
        clip = read_json(state / "episodes" / f"{attempt}.json", {}) or {}
        data = clip.get("tactical_samples") or ()
        for item in data[:8]:
            vector = item.get("features")
            success = item.get("effect")
            arm = item.get("candidate")
            if (isinstance(vector, list) and len(vector) == FEATURES and type(success) is int
                    and success in (0, 1) and type(arm) is bool):
                samples.append((attempt, vector, int(arm == bool(success))))
    return samples


def run(state, history_path=None, *, samples=DEFAULT_SAMPLES, pool=None):
    plan = campaign(state)
    if not plan:
        return None
    folder = directory(state)
    with (folder / "trainer.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _cycle(state, folder, plan, history_path, samples, pool)


def _cycle(state, folder, plan, history_path, samples, pool):
    started = time.monotonic()
    catalog = load_catalog()
    names = tuple(name for name in roster(state) if catalog.get(name))
    if not names:
        return None
    roster_path = folder / "roster.json"
    snapshot = {"brawlers": list(names)}
    if read_json(roster_path) != snapshot:
        save_json(roster_path, snapshot)
    saved = read_json(folder / "simulation.json", {}) or {}
    if saved.get("arena") != PORTFOLIO_ARENA:
        saved = {}
    cycle = saved.get("cycle", 0) + 1
    coverage = saved.get("coverage", {})
    history = read_records(history_path) if history_path and history_path.exists() else []
    returns = best_returns(history)
    mode, name = _focus(names, coverage, returns, cycle)
    key = pair_key(mode, name)
    reference = effective(active_policy(state), mode, name)
    changes = ({"role_play": 1, "objective_play": 1}, {"role_play": 1, "retreat_percent": 31},
               {"role_play": 1, "hazard_margin": 38}, {"role_play": 1, "lead_ms": 7})
    variant = coverage.get(key, {}).get("iterations", 0)
    candidate = replace(reference, **changes[variant % len(changes)])
    evidence, reserved_sessions, reserved_maps = holdout(calibration_rows(history_path), mode)
    openings = (*practice_openings(mode, name), *replay_openings(history_path, evidence, name))
    base_seed = int(revision([plan["id"], key, cycle])[:11], 16) * 512
    search = [(base_seed + i, (95, 125, 175, 245)[i % 4], False, openings[i % len(openings)])
              for i in range(16)]
    run = partial(_pair, mode=mode, brawler=name, reference=reference, candidate=candidate, model=None)
    batches = list(map(run, search))
    examples_path = folder / "examples.json"
    examples = (read_json(examples_path, []) or []) if saved.get("evidence") == EVIDENCE_KIND else []
    batch_seeds = {str(seed) for seed, _, _, _ in batches}
    examples = [row for row in examples if row[0] not in batch_seeds]
    for seed, _, _, trace in batches:
        examples.extend((str(seed), vector, effect) for vector, effect in trace)
    examples = examples[-4600:]
    save_json(examples_path, examples)
    latest_model = saved.get("model") or {}
    if len(examples) >= 92 and (cycle % 8 == 0 or saved.get("examples", 0) < 92):
        learned = train_model([*examples, *_real_samples(state, history)], folder / "models", seed=cycle)
        latest_model = learned or latest_model
    model_path = folder / "models" / f"{latest_model.get('version', '')}.npz"
    model = load_model(model_path) if latest_model and cycle % 2 == 0 else None
    seeds = [(base_seed + 128 + i, (95, 125, 175, 245)[i % 4], True, None) for i in range(samples)]
    validate = partial(_pair, mode=mode, brawler=name, reference=reference, candidate=candidate, model=model)
    tests = list(pool.map(validate, seeds, chunksize=8) if pool is not None else map(validate, seeds))
    baseline = _stats([before for _, before, _, _ in tests])
    proposed = _stats([after for _, _, after, _ in tests])
    passes = samples >= DEFAULT_SAMPLES and _offered(baseline, proposed, mode)
    payload = {"slot": key, "arena": PORTFOLIO_ARENA, "tuning": vars(candidate), "model": model.version if model else None,
               "reference_tuning": vars(reference), "reference": baseline, "candidate": proposed,
               "seed_start": base_seed + 128, "reserved_maps": sorted(str(m) for m in reserved_maps),
               "reserved_sessions": len(reserved_sessions), "offered": passes}
    payload["version"] = revision({field: payload[field] for field in ("slot", "arena", "tuning", "model", "reference_tuning")})
    if passes:
        target = folder / "candidates" / (key.replace("/", "--") + ".json")
        previous = read_json(target, {}) or {}
        decisions = read_json(folder / "field-decisions.json", {}) or {}
        if payload["version"] != previous.get("version") and (previous.get("arena") != PORTFOLIO_ARENA or previous.get("version") in decisions):
            # Prior offers retain their rows while this new version collects comparable matches.
            save_json(folder / "offers" / (payload["version"] + ".json"), payload)
            save_json(target, payload)
    coverage[key] = {**payload, "cycle": cycle, "iterations": variant + 1}
    count = (len(search) + len(seeds)) * 2
    elapsed = time.monotonic() - started
    status = {"source": "simulation-all-modes", "arena": PORTFOLIO_ARENA, "evidence": EVIDENCE_KIND,
              "examples": len(examples), "cycle": cycle, "focus": {"mode": mode, "brawler": name},
              "coverage": coverage, "total": len(EVENTS) * len(names), "model": latest_model,
              "matches": saved.get("matches", 0) + count, "last_count": count, "seconds": round(elapsed, 1),
              "simulations_per_hour": round(count * 3600 / max(.001, elapsed)), "accepted": passes}
    save_json(folder / "simulation.json", status)
    finish_review(state, history, names)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--sample", type=int, choices=range(8, DEFAULT_SAMPLES + 1),
                        metavar="8–128", default=DEFAULT_SAMPLES)
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    if args.activate:
        print(start(args.state)["id"])
        return
    for _ in range(args.cycles):
        status = run(args.state, args.history, samples=args.sample)
        if status:
            print(f"{status['focus']['mode']}/{status['focus']['brawler']} · "
                  f"{len(status['coverage'])}/{status['total']} · {status['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
