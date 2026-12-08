"""Compare brawler decisions, seeded arena outcomes and eligible field proposals."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
import time

from circuit_arena import ARENA_VERSION, Arena, simulate_match
from circuit_campaign import engine_revision
from circuit_field import active_policy
from circuit_policy import effective, revision, save_json
from circuit_review import calibration_rows, holdout, trophy_model
from circuit_rules import EVENTS
from circuit_scenarios import role_opening
from tools.train_circuit import TRAINING_ORDER, _confirmation_batches, _field_offer, _gain, _metrics, _regression, simulate_batch


def compare_pairs(state, history, output, *, modes=(), names=(), offer=False, seed_offset=0):
    policy = active_policy(state)
    version = revision(policy)
    rows = calibration_rows(history)
    report = {"arena": ARENA_VERSION, "engine": engine_revision(), "reference_version": version, "episodes": 0, "pairs": []}
    for index, slot in enumerate(TRAINING_ORDER):
        if (modes and slot.mode not in modes) or (names and slot.brawler not in names):
            continue
        start = time.monotonic()
        reference = effective(policy, slot.mode, slot.brawler)
        candidate = replace(reference, role_play=1)
        episode = role_opening(slot.mode, slot.brawler)
        model = trophy_model(holdout(rows, slot.mode)[0], slot.brawler)
        base_seed = (9 << 40) + index * 256 + seed_offset
        small = tuple(range(base_seed, base_seed + 8))
        batches = _confirmation_batches(base_seed + 16, 8, 125)

        @lru_cache(maxsize=None)
        def heldout(target, tuning, seeds, delay):
            outcomes = simulate_batch(target.mode, target.brawler, tuning, seeds, {"heldout": True, "frame_delay_ms": delay})
            return _metrics(outcomes, target.mode, model)

        annotated = {}
        for label, tune in (("reference", reference), ("candidate", candidate)):
            outcomes = [simulate_match(slot.mode, slot.brawler, tune, seed, case=episode) for seed in small]
            annotated[label] = {"metrics": _metrics(outcomes, slot.mode), "first_decisions": [
                Arena(slot.mode, slot.brawler, tune, seed, case=episode).decision().reason for seed in small]}
        checked = [{"delay_ms": delay, "seeds": seeds, "reference": heldout(slot, reference, seeds, delay),
                    "candidate": heldout(slot, candidate, seeds, delay)} for seeds, delay in batches]
        for batch in checked:
            batch["regressed"] = _regression(batch["reference"], batch["candidate"])
        eligible = (candidate != reference and not any(batch["regressed"] for batch in checked)
                    and any(_gain(batch["reference"], batch["candidate"]) > (0, 0) for batch in checked))
        proposal = None
        if offer and eligible and revision(active_policy(state)) == version:
            proposal = _field_offer(state, {"scope": "pair", "changes": {"role_play": 1}}, slot, heldout, batches)
        report["episodes"] += 2 * (len(small) + sum(len(seeds) for seeds, _ in batches))
        report["pairs"].append({**asdict(slot), "video": episode["clip"], "video_type": episode["source"],
                                "observation": episode["observation"], "annotated_opening": annotated,
                                "heldout": checked, "eligible": eligible, "field_offer": proposal,
                                "elapsed_s": round(time.monotonic() - start, 2)})
        save_json(output, report)
        print(f"{slot.mode}/{slot.brawler} · {report['episodes']} episódios · "
              f"{'elegível para Samsung' if eligible else 'retém referência'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--mode", action="append", choices=EVENTS, default=[])
    parser.add_argument("--brawler", action="append", default=[])
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--offer", action="store_true", help="Registra candidatas elegíveis para o ensaio já existente")
    args = parser.parse_args()
    report = compare_pairs(args.state_dir, args.history, args.report, modes=args.mode, names=args.brawler,
                           offer=args.offer, seed_offset=args.seed_offset)
    if not report["pairs"]:
        parser.error("Nenhum par do Circuito Top 3 corresponde aos filtros.")


if __name__ == "__main__":
    main()
