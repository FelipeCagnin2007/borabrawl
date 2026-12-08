"""Prepare controlled trials and approve or roll back a device policy."""

import argparse
import fcntl
import json
from pathlib import Path
from uuid import uuid4

from circuit_campaign import SLOTS, engine_revision
from circuit_combat_study import ACTIVE, REPORT, STUDY, enabled_features, rollback_slot
from circuit_field import active_policy, candidate_policy, promote_candidate, rollback
from circuit_policy import read_json, revision, save_json
from combat_adaptation import BURST_FEATURE, COMBAT_FEATURES, RELEASE_AIM, ROUTE_SURVIVAL, SURVIVAL_FEATURE
from combat_geometry import SHARED_GEOMETRY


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
    start = actions.add_parser("combat-start")
    start.add_argument("--arena", required=True, type=Path)
    start.add_argument("--replace-profiles", action="store_true", help="Retesta uma candidata aprovada na arena e conserva as referências.")
    actions.add_parser("combat-status").add_argument("--detail", action="store_true")
    actions.add_parser("combat-pause")
    actions.add_parser("combat-resume")
    target = actions.add_parser("combat-rollback")
    target.add_argument("slot", choices=[f"{slot.mode}/{slot.brawler}" for slot in SLOTS])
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
        elif args.action.startswith("combat-"):
            combat_command(args, state)
        else:
            rollback(state, args.version)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def combat_command(args, state):
    study_path = state / STUDY
    if args.action == "combat-rollback":
        rollback_slot(state, args.slot)
        return
    if args.action == "combat-status":
        study = read_json(study_path, {})
        report = read_json(state / REPORT, {})
        if report.get("id") != study.get("id"):
            report = {}
        if not args.detail:
            report = {key: value for key, value in report.items()
                      if key not in {"slots", "events", "movement_evidence", "trophy_evidence", "wall_line_evidence"}}
        print(json.dumps({"enabled": study.get("enabled", False), "engine_current": study.get("engine") == engine_revision(),
                          "activated": sorted(read_json(state / ACTIVE, {})), **report}, ensure_ascii=False, indent=2))
        return
    if args.action == "combat-start":
        state.mkdir(parents=True, exist_ok=True)
    with (state / "combat_study.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        study = read_json(study_path, {})
        if args.action == "combat-start":
            updated = _prepare_combat_study(study, state, read_json(args.arena, {}), replace_profiles=args.replace_profiles)
            same_study = study.get("id") == updated["id"]
            if study.get("id") and (not same_study or study.get("arena") != updated["arena"]):
                archive = state / "combat_studies" / study["id"]
                if same_study:
                    archive = archive / "profiles" / revision(study["arena"])
                save_json(archive / STUDY, study)
                report = read_json(state / REPORT, {})
                if report.get("id") == study["id"]:
                    save_json(archive / REPORT, report)
            study = updated
        elif not study or args.action == "combat-resume" and study.get("engine") != engine_revision():
            raise ValueError("Não há um estudo compatível com a revisão atual.")
        else:
            study["enabled"] = args.action == "combat-resume"
        save_json(study_path, study)
    if args.action == "combat-start":
        total = len(study["arena"]) if study.get("focus") in {"survival", "control"} else len(SLOTS)
        print(json.dumps({"id": study["id"], "candidate_ready": len(study["arena"]), "total": total}))


def _prepare_combat_study(study, state, arena, *, replace_profiles):
    engine = engine_revision()
    if arena.get("samples_per_batch") != 64 or arena.get("engine") != engine:
        raise ValueError("O relatório precisa ter dois lotes de 64 cenários e a revisão atual do combate.")
    focus, parent = arena.get("focus"), arena.get("parent_study")
    candidate_feature = arena.get("candidate_feature", SURVIVAL_FEATURE)
    if focus == "survival" and candidate_feature not in {SURVIVAL_FEATURE, BURST_FEATURE}:
        raise ValueError("O relatório não identifica um ajuste de sobrevivência compatível.")
    ongoing = (study.get("engine") == engine and bool(study.get("policy"))
               and (focus != "control" or study.get("focus") == focus)
               and (focus != "survival" or study.get("candidate_feature", SURVIVAL_FEATURE) == candidate_feature))
    if replace_profiles and not ongoing:
        raise ValueError("A troca de perfis exige um estudo da revisão atual.")
    previous = {}
    if focus == "control" and arena.get("holdout") is not True:
        raise ValueError("O piloto de controle exige comparação em lotes reservados.")
    if focus == "survival":
        if arena.get("holdout") is not True or not parent or not study.get("policy"):
            raise ValueError("O ensaio de sobrevivência precisa de lotes reservados e um estudo anterior.")
        if study.get("id") == parent:
            source = "reference_features" if candidate_feature == BURST_FEATURE and study.get("focus") == "survival" else "arena"
            previous = study[source]
        elif ongoing and study.get("parent_study") == parent:
            previous = study["reference_features"]
        else:
            raise ValueError("Os perfis anteriores não pertencem ao estudo indicado.")
    if ongoing and study.get("focus") != focus:
        raise ValueError("Use um relatório do mesmo tipo para atualizar o estudo ativo.")
    policy = study["policy"] if ongoing or previous else active_policy(state)
    if arena.get("policy") != revision(policy):
        raise ValueError("O relatório não usou a política da referência do Samsung.")
    pairs, references = {}, {}
    for slot in SLOTS:
        key = f"{slot.mode}/{slot.brawler}"
        record = arena.get("pairs", {}).get(key, {})
        batches = record.get("batches", ())
        if record.get("passed") and len(batches) == 2 and all(
                len(batch.get("seeds", ())) == 64 and batch.get("passed") for batch in batches):
            profile = [feature for feature in COMBAT_FEATURES if feature in record.get("features", ())]
            if not profile:
                continue
            if focus == "survival":
                reference = previous.get(key)
                with_guard = {*reference, candidate_feature} if reference else set()
                admitted = (with_guard, with_guard - {"survival"}) if candidate_feature == SURVIVAL_FEATURE else (with_guard,)
                if (list(reference or ()) != record.get("reference_features")
                        or candidate_feature in (reference or ()) or set(profile) not in admitted):
                    raise ValueError(f"O perfil de referência não confere para {key}.")
                references[key] = reference
            elif focus == "control":
                reference = (study["reference_features"].get(key, list(enabled_features(state, slot))) if ongoing
                             else list(enabled_features(state, slot)))
                additions = set(profile) - set(reference)
                if (reference != record.get("reference_features") or not set(reference).issubset(profile)
                        or not additions or not additions.issubset({SHARED_GEOMETRY, RELEASE_AIM, ROUTE_SURVIVAL})
                        or SHARED_GEOMETRY not in profile):
                    raise ValueError(f"O perfil piloto não corresponde à referência congelada de {key}.")
                references[key] = reference
            pairs[key] = profile
    if not pairs:
        raise ValueError("A arena ainda não liberou nenhum par para a candidata no Samsung.")
    if ongoing:
        profiles = {**study["arena"], **pairs} if replace_profiles else {**pairs, **study["arena"]}
        updated = {**study, "arena": profiles, "enabled": True}
    else:
        updated = {"schema": 1, "id": uuid4().hex, "enabled": True, "engine": engine,
                   "policy": policy, "arena": pairs, "skip": []}
    if focus == "survival":
        updated.update(focus=focus, parent_study=parent, candidate_feature=candidate_feature,
                       reference_features={**updated.get("reference_features", {}), **references})
    elif focus == "control":
        updated.update(focus=focus, reference_features={**updated.get("reference_features", {}), **references})
    return updated


if __name__ == "__main__":
    main()
