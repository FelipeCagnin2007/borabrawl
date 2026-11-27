"""Prepare controlled trials and approve or roll back a device policy."""

import argparse
import json
from pathlib import Path

from circuit_campaign import SLOTS
from circuit_field import candidate_policy, promote_candidate, rollback
from circuit_policy import save_json


def main():
    parser = argparse.ArgumentParser(description="Gerencia versões testadas no Samsung")
    parser.add_argument("--state-dir", required=True, type=Path, help="Diretório do perfil circuit-top3")
    actions = parser.add_subparsers(dest="action", required=True)
    trial = actions.add_parser("trial")
    trial.add_argument("group", choices=("reference", "candidate"))
    trial.add_argument("slot", choices=[f"{slot.mode}/{slot.brawler}" for slot in SLOTS])
    trial.add_argument("version")
    actions.add_parser("clear-trial")
    actions.add_parser("promote").add_argument("version")
    actions.add_parser("rollback").add_argument("version")
    args = parser.parse_args()
    state = args.state_dir / "data" / "circuit"
    try:
        if args.action == "trial":
            candidate_policy(state, args.version)
            save_json(state / "controlled_trial.json", {"group": args.group, "slot": args.slot, "candidate": args.version})
        elif args.action == "clear-trial":
            (state / "controlled_trial.json").unlink(missing_ok=True)
        elif args.action == "promote":
            report = promote_candidate(state, args.state_dir / "logs" / "gameplay_matches.jsonl", args.version)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if not report["passed"]:
                raise SystemExit(1)
        else:
            rollback(state, args.version)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
