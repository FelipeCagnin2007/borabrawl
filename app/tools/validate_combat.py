"""Measure the same combat variants in two independent reactive-arena batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from circuit_arena import ARENA_VERSION, simulate_match
from circuit_campaign import SLOTS, engine_revision
from circuit_combat_study import CONTROL_SLOTS, STUDY, enabled_features
from circuit_field import active_policy
from circuit_policy import effective, read_json, revision, save_json
from combat_adaptation import BURST_FEATURE, COMBAT_FEATURES, FEATURES, RELEASE_AIM, ROUTE_SURVIVAL, SURVIVAL_FEATURE
from combat_geometry import SHARED_GEOMETRY


BATCHES = ((761_294_127, 105), (974_660_433, 185))
SCOUT = ((399_021_137, 115), (439_891_129, 170))
CONFIRMATION = ((849_230_429, 105), (966_992_459, 185))
EXTRA_CONFIRMATION = ((185_632_747, 115), (263_377_179, 175))
SURVIVAL_SCOUT = ((680_329_497, 115), (393_653_743, 175))
SURVIVAL_CONFIRMATION = ((719_207_563, 105), (832_559_071, 185))
SURVIVAL_ADDITIONAL_CONFIRMATION = ((565_945_207, 110), (907_765_391, 180))
BURST_SCOUT = ((468_229_141, 115), (654_311_273, 175))
BURST_CONFIRMATION = ((512_824_957, 115), (836_713_089, 180))
CONTROL_SCOUT = ((370_721_416, 120), (578_613_223, 190))
CONTROL_HOLDOUT = ((742_605_917, 115), (295_648_031, 195))
GEOMETRY_HOLDOUT = ((507_826_341, 115), (918_753_054, 195))
MEASUREMENT_VERSION = "independent-2"


def metrics(outcomes):
    active = sum(row.combat_active_ms for row in outcomes)
    commanded = sum(row.combat_command_ms for row in outcomes)
    attacks = sum(row.combat_shots for row in outcomes)
    results = {key: sum(getattr(row, key) for row in outcomes) for key in (
        "won", "qualified", "kills", "deaths", "goals", "gems", "objective_value", "blocked", "combat_hits",
        "combat_stalled_ms", "area_deaths")}
    results.update(matches=len(outcomes), attacks=attacks, hit_rate=results["combat_hits"] / attacks if attacks else 0,
                   stalled_share=results["combat_stalled_ms"] / commanded if commanded else 0,
                   deaths_per_minute=results["deaths"] * 60_000 / active if active else 0)
    return results


def _no_regression(a, b):
    # The screen for trying a variant is deliberately separate from approval on the phone.
    return (b["won"] >= a["won"] - max(2, a["matches"] // 12)
            and b["qualified"] >= a["qualified"] - max(2, a["matches"] // 12)
            and b["deaths"] <= a["deaths"] + max(2, int(.12 * a["deaths"]))
            and b["area_deaths"] <= a["area_deaths"] + 2
            and b["attacks"] >= .87 * a["attacks"]
            and all(b[key] >= .85 * a[key] - 2 for key in ("kills", "goals", "gems", "objective_value"))
            and b["stalled_share"] <= a["stalled_share"] + .02
            and b["hit_rate"] >= a["hit_rate"] - .045
            and b["blocked"] <= a["blocked"] + 2)


def _outcomes(slot, tuning, features, seeds, delay):
    options = {"heldout": True, "frame_delay_ms": delay, "measure_combat": True}
    return metrics([simulate_match(slot.mode, slot.brawler, tuning, seed, combat_features=features, **options)
                    for seed in seeds])


def replay_pair(args):
    slot, tuning, features, count, source, reserve = args
    if source is None:
        row = _compare(slot, tuning, features, count, EXTRA_CONFIRMATION if reserve else BATCHES)
    else:
        row = _refine(slot, tuning, count, source)
    return f"{slot.mode}/{slot.brawler}", row


def _compare(slot, tuning, features, count, schedule, reference=None, *, reference_features=()):
    batches = []
    for index, (start, delay) in enumerate(schedule):
        seeds = tuple(range(start, start + count))
        left = reference[index] if reference is not None else _outcomes(slot, tuning, reference_features, seeds, delay)
        right = _outcomes(slot, tuning, features, seeds, delay)
        batches.append({"seeds": seeds, "frame_delay_ms": delay, "reference": left, "candidate": right,
                        "passed": _no_regression(left, right)})
    return {"features": features, "batches": batches, "passed": all(batch["passed"] for batch in batches)}


def _survival_pair(job):
    slot, tuning, previous, count, holdout, keep_previous, target = job
    features = tuple(feature for feature in COMBAT_FEATURES if feature in (*previous, target)
                     and (feature != "survival" or keep_previous or target == BURST_FEATURE))
    if target == BURST_FEATURE:
        schedule = BURST_CONFIRMATION if holdout else BURST_SCOUT
    elif holdout:
        schedule = SURVIVAL_ADDITIONAL_CONFIRMATION if keep_previous else SURVIVAL_CONFIRMATION
    else:
        schedule = SURVIVAL_SCOUT
    result = _compare(slot, tuning, features, count, schedule, reference_features=previous)
    batches = result["batches"]
    left = {key: sum(batch["reference"][key] for batch in batches) for key in ("deaths", "won", "qualified")}
    right = {key: sum(batch["candidate"][key] for batch in batches) for key in left}
    target = max(1, (left["deaths"] + 9) // 10)
    result["reference_features"] = list(previous)
    result["passed"] = (result["passed"] and left["deaths"] - right["deaths"] >= target
                        and all(b["candidate"]["deaths"] <= b["reference"]["deaths"] for b in batches)
                        and all(right[key] >= left[key] - 1 for key in ("won", "qualified")))
    return f"{slot.mode}/{slot.brawler}", result


def _refine(slot, tuning, count, source):
    if source.get("passed"):
        return source
    arms = (("aim", "walls", "survival"), ("aim", "walls", "movement"), ("aim", "walls"),
            ("walls", "movement"), ("walls", "survival"), ("walls",), ("aim",))
    scout_count = 12
    reference = [_outcomes(slot, tuning, (), range(start, start + scout_count), delay) for start, delay in SCOUT]
    trials = [_compare(slot, tuning, variant, scout_count, SCOUT, reference) for variant in arms]

    def score(record):
        changes = [(batch["reference"], batch["candidate"]) for batch in record["batches"]]
        return (record["passed"], sum(a["passed"] for a in record["batches"]),
                sum(3 * (b["qualified"] - a["qualified"]) + 2 * (b["won"] - a["won"])
                    + (a["deaths"] - b["deaths"]) for a, b in changes), len(record["features"]))

    selected = max(trials, key=score)
    final = _compare(slot, tuning, selected["features"], count, CONFIRMATION)
    return {**final, "initial_features": source["features"], "selected_on": [start for start, _ in SCOUT],
            "scout": [{"features": item["features"], "passed": item["passed"]} for item in trials]}


def _control_pair(job):
    slot, tuning, count, baseline, geometry_only = job
    name = f"{slot.mode}/{slot.brawler}"
    holdout = GEOMETRY_HOLDOUT if geometry_only else CONTROL_HOLDOUT
    scout = [_outcomes(slot, tuning, baseline, range(seed, seed + 12), delay) for seed, delay in CONTROL_SCOUT]
    verified = [_outcomes(slot, tuning, baseline, range(seed, seed + count), delay) for seed, delay in holdout]
    variants = ((SHARED_GEOMETRY,), (SHARED_GEOMETRY, RELEASE_AIM), (SHARED_GEOMETRY, RELEASE_AIM, ROUTE_SURVIVAL))
    checked = []
    for flags in (variants[:1] if geometry_only else variants):
        features = tuple(key for key in COMBAT_FEATURES if key in (*baseline, *flags))
        if features == baseline:
            continue
        screened = _compare(slot, tuning, features, 12, CONTROL_SCOUT, scout)
        checked.append(screened)

    def differences(row, field):
        return sum(item["candidate"][field] - item["reference"][field] for item in row["batches"])

    preferred = [item for item in checked if item["passed"] and (
        ROUTE_SURVIVAL not in set(item["features"]) - set(baseline) or differences(item, "deaths") < 0)]
    preferred.sort(key=lambda row: (differences(row, "won"), -differences(row, "deaths"),
                                     len(row["features"])), reverse=True)
    for item in preferred or checked[:1]:
        result = _compare(slot, tuning, item["features"], count, holdout, verified)
        result["passed"] &= all(batch["candidate"]["attacks"] >= .90 * batch["reference"]["attacks"]
                                for batch in result["batches"])
        if ROUTE_SURVIVAL in set(item["features"]) - set(baseline):
            old = sum(batch["reference"]["deaths"] for batch in result["batches"])
            result["passed"] &= old > 0 and old + differences(result, "deaths") <= old * .90
        checked_record = {**result, "reference_features": list(baseline),
                          "scout": [{"features": x["features"], "passed": x["passed"], "batches": x["batches"]}
                                    for x in checked]}
        if result["passed"]:
            return name, checked_record
    return name, checked_record if checked else {"passed": False, "reference_features": list(baseline), "batches": []}


def main():
    parser = argparse.ArgumentParser(description="Compara mira, paredes, sobrevivência e deslocamento na arena.")
    parser.add_argument("--state-dir", required=True, type=Path, help="Diretório do perfil circuit-top3.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=64, choices=range(4, 65), metavar="4–64")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--slot", action="append", choices=[f"{slot.mode}/{slot.brawler}" for slot in SLOTS])
    parser.add_argument("--features", nargs="+", choices=COMBAT_FEATURES, default=FEATURES)
    parser.add_argument("--refine-from", type=Path, help="Isola regressões e confirma em novos lotes reservados.")
    parser.add_argument("--survival-from", type=Path, help="Compara a nova sobrevivência com os perfis de um estudo anterior.")
    parser.add_argument("--keep-previous-survival", action="store_true", help="Mantém a checagem anterior antes da nova.")
    parser.add_argument("--burst-recovery", action="store_true", help="Acrescenta o recuo após perda rápida de vida à referência.")
    parser.add_argument("--control", action="store_true", help="Avalia parede, mira na soltura e cobertura nos perfis piloto.")
    parser.add_argument("--geometry-only", action="store_true", help="Ensaia só a geometria contra a referência, com lotes reservados.")
    parser.add_argument("--extra-holdout", action="store_true", help="Usa um terceiro conjunto independente de mapas, latências e sementes.")
    args = parser.parse_args()
    if args.geometry_only and not args.control:
        parser.error("Use --geometry-only com --control.")
    if args.control and (args.survival_from or args.refine_from):
        parser.error("O piloto de controle usa as proteções ativas no Samsung como referência.")
    state = args.state_dir / "data" / "circuit"
    study = read_json(state / STUDY, {})
    policy = (study["policy"] if study.get("engine") == engine_revision() and study.get("policy")
              else active_policy(state))
    earlier = read_json(args.survival_from, {}) if args.survival_from else None
    if earlier is not None:
        if not earlier.get("policy") or not earlier.get("arena") or args.refine_from:
            parser.error("A comparação de sobrevivência exige um estudo anterior com política e perfis.")
        policy = earlier["policy"]
    elif args.keep_previous_survival or args.burst_recovery:
        parser.error("Use --keep-previous-survival ou --burst-recovery junto com --survival-from.")
    if args.burst_recovery and args.keep_previous_survival:
        parser.error("O teste de recuo já mantém os recursos da referência.")
    source = read_json(args.refine_from, {}) if args.refine_from else None
    if source is not None and (source.get("samples_per_batch") != args.samples or source.get("engine") != engine_revision()
                               or source.get("policy", revision(policy)) != revision(policy)):
        parser.error("O relatório de origem precisa pertencer à mesma revisão, amostra e política.")
    features = tuple(dict.fromkeys(args.features))
    selected = [(slot, f"{slot.mode}/{slot.brawler}") for slot in SLOTS
                if not args.slot or f"{slot.mode}/{slot.brawler}" in args.slot]
    jobs = [(slot, effective(policy, slot.mode, slot.brawler), features, args.samples,
             source.get("pairs", {}).get(f"{slot.mode}/{slot.brawler}") if source is not None else None, args.extra_holdout)
            for slot, _ in selected]
    compare = replay_pair
    if earlier is not None:
        target = BURST_FEATURE if args.burst_recovery else SURVIVAL_FEATURE
        reference = (earlier["reference_features"] if args.burst_recovery and earlier.get("focus") == "survival"
                     else earlier["arena"])
        jobs = [(slot, effective(policy, slot.mode, slot.brawler), tuple(reference[key]), args.samples,
                 args.extra_holdout, args.keep_previous_survival, target)
                for slot, key in selected if key in reference
                and (not args.keep_previous_survival or "survival" in reference[key])]
        compare = _survival_pair
    elif args.control:
        jobs = [(slot, effective(policy, slot.mode, slot.brawler), args.samples, enabled_features(state, slot), args.geometry_only)
                for slot, key in selected if args.slot or key in CONTROL_SLOTS]
        compare = _control_pair
    pairs = {}
    def collect(results):
        for key, row in results:
            pairs[key] = row
            print(key, "passou" if row["passed"] else "revisar", flush=True)
            save_json(args.output, {"schema": 1, "engine": engine_revision(), "arena": ARENA_VERSION, "policy": revision(policy),
                                    "movement_measurement": MEASUREMENT_VERSION,
                                    "samples_per_batch": args.samples, "pairs": pairs,
                                    **({"focus": "control", "holdout": True} if args.control else {}),
                                    **({"geometry_only": True} if args.geometry_only else {}),
                                    **({"focus": "survival", "parent_study": earlier["id"], "holdout": args.extra_holdout,
                                        "candidate_feature": target}
                                       if earlier is not None else {})})

    if args.workers == 1:
        collect(map(compare, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(compare, jobs))


if __name__ == "__main__":
    main()
