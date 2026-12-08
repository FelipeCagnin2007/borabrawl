"""Archive the circuit's policies and de-identified training evidence."""

import argparse
import base64
import binascii
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

from circuit_field import active_policy
from circuit_policy import SEED_POLICY, encode, load_policy, read_json, revision, save_json
from gameplay_review import read_records


STATE_FILES = frozenset({
    "round.json", "policy.json", "device_policy.json", "training.json", "certification.json", "lobby_timings.json",
    "automatic_trial.json", "field_watch.json",
    "extras/training.json", "extras/overrides.json", "custom/plan.json", "custom/training.json",
    "all-modes/campaign.json", "all-modes/simulation.json", "all-modes/device.json", "all-modes/roster.json",
    "all-modes/examples.json", "all-modes/champions.json", "all-modes/field-decisions.json",
})
HISTORY_FILES = {
    "cycles": r"\d+\.json", "extras/cycles": r"\d+\.json", "extras/archives": r"cycle-\d+\.json",
    "custom/cycles": r"\d+\.json",
    "versions": r"[a-f0-9]{20}\.json", "device_versions": r"[a-f0-9]{20}\.json",
    "field_offers": r"[a-f0-9]{20}\.json", "field_checks": r"[a-f0-9]{20}\.json",
    "episodes": r"[a-f0-9]{32}\.json",
    "all-modes/candidates": r"[a-z0-9-]+--[a-z0-9]+\.json",
    "all-modes/offers": r"[a-f0-9]{20}\.json",
}
MODEL_FILE = re.compile(r"all-modes/models/([a-f0-9]{20})\.npz")
ROUND_ID = re.compile(r"(?:circuit-top3-)?\d{8}T\d{6}Z(?:-[a-f0-9]{8})?")
EPISODE_FIELDS = ("schema", "observations", "actions", "rewards", "terminations", "truncations", "infos", "tactical_samples")
EPISODE_METADATA = (
    "source", "mode", "brawler", "map_id", "strategy", "game_build", "loadout", "catalog",
    "statistics_confirmed", "session", "training_round", "map", "result", "trophies_observed", "trophy_delta",
    "objective_metrics",
)
MATCH_FIELDS = (
    "attempt_id", "mode", "brawler", "catalog", "circuit", "combat", "area_hazard", "combat_mode", "completed_at", "confirmed",
    "engine", "equipped_gadget", "evidence", "game_build", "gem_support", "gems_confirmed", "gesture_ms", "goal_id",
    "goal_source", "last_visible_score", "launch", "loadout", "map", "map_id", "own_gems_collected", "own_goals",
    "policy", "policy_version", "power", "powers", "respawns_seen", "result", "revision", "seconds", "session",
    "skin", "source", "started", "started_at", "started_trophies", "statistics", "statistics_confirmed", "strategy",
    "supers", "objective_metrics", "training_round", "trophies", "trophies_observed", "trophy_delta", "tuning", "useful_actions",
    "validation", "venue", "verified_start", "win_streak", "trial", "boundary", "reconciles_attempt", "trophy_adjusts",
    "mode_training", "prestige_cycle_seconds", "prestige_choice", "prestige_trophies_before", "profile",
)


def _select(data, fields):
    return {key: data[key] for key in fields if key in data}


def _history_file(relative):
    directory, _, name = relative.rpartition("/")
    return directory in HISTORY_FILES and re.fullmatch(HISTORY_FILES[directory], name) is not None


def _write_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            name = Path(temporary.name)
            temporary.write(content)
        name.replace(path)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


def _read_bundle(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    if bundle.get("schema") != 1 or not ROUND_ID.fullmatch(bundle.get("round", {}).get("id", "")):
        raise ValueError("Checkpoint de treinamento inválido.")
    return bundle


def _files(state, previous, *, current):
    # Keep previously published samples after the local retention window expires.
    files = {key: data for key, data in previous.items() if _history_file(key) or MODEL_FILE.fullmatch(key)}
    report = read_json(state / "training.json", {})
    if report:
        files["training.json"] = report
    for key in sorted(STATE_FILES - {"training.json"}):
        path = state / key
        if not path.is_symlink() and (data := read_json(path)) is not None:
            files[key] = data
    model_dir = state / "all-modes/models"
    if not model_dir.is_symlink():
        for path in model_dir.glob("*.npz"):
            key = path.relative_to(state).as_posix()
            match = MODEL_FILE.fullmatch(key)
            if match and not path.is_symlink() and path.stat().st_size <= 65536:
                raw = path.read_bytes()
                if sha256(raw).hexdigest()[:20] == match[1]:
                    files[key] = base64.b64encode(raw).decode("ascii")
    last_cycle = {"cycles": report.get("cycle"), "extras/cycles": files.get("extras/training.json", {}).get("cycle"),
                  "custom/cycles": files.get("custom/training.json", {}).get("cycle")}
    for directory in HISTORY_FILES:
        folder = state / directory
        if folder.is_symlink():
            continue
        for path in folder.glob("*.json"):
            key = path.relative_to(state).as_posix()
            if path.is_symlink() or not _history_file(key) or (data := read_json(path)) is None:
                continue
            if (limit := last_cycle.get(directory)) is not None and data.get("cycle", 0) > limit:
                continue
            if directory == "episodes":
                data = {**_select(data, EPISODE_FIELDS), "metadata": _select(data.get("metadata", {}), EPISODE_METADATA)}
            files[key] = data
    if (version := files.get("versions/" + str(report.get("policy")) + ".json")) is not None:
        files["policy.json"] = version
    if current:
        files["device_policy.json"] = active_policy(state)
    elif "device_policy.json" not in files:
        expected = read_json(state / "monitor.json", {}).get("latest", {}).get("device_policy")
        baseline = load_policy(SEED_POLICY)
        if expected == revision(baseline):
            files["device_policy.json"] = baseline
        elif expected and (recorded := files.get(f"device_versions/{expected}.json")) is not None:
            files["device_policy.json"] = recorded
    return files


def _round_info(root):
    return _select(read_json(root / "data/circuit/round.json", {"id": root.name}), ("id", "created_at", "reference"))


def _archive(root, destination, round_info, *, current):
    state = root / "data/circuit"
    identity = round_info["id"]
    if not ROUND_ID.fullmatch(identity):
        raise ValueError("Identificador da rodada inválido.")
    relative = f"rounds/{identity}.json.gz"
    path = destination / relative
    previous = _read_bundle(path) if path.is_file() else {}
    files = _files(state, previous.get("files", {}), current=current)
    files["round.json"] = round_info
    matches = {row["attempt_id"]: row for row in previous.get("matches", [])}
    for row in read_records(root / "logs/gameplay_matches.jsonl"):
        if row.get("source") == "device" and row.get("attempt_id"):
            matches[row["attempt_id"]] = _select(row, MATCH_FIELDS)
    payload = {"schema": 1, "round": round_info, "files": files, "matches": list(matches.values())}
    packed = gzip.compress((encode(payload) + "\n").encode(), compresslevel=6, mtime=0)
    if not path.is_file() or path.read_bytes() != packed:
        _write_bytes(path, packed)
    return {
        "round": identity, "bundle": relative, "sha256": sha256(packed).hexdigest(),
        "cycle": files.get("training.json", {}).get("cycle", 0),
        "experimental_cycle": files.get("extras/training.json", {}).get("cycle", 0),
        "episodes": sum(key.startswith("episodes/") for key in files),
        "matches": sum(row.get("confirmed") is True and row.get("started") is True for row in matches.values()),
        "versions": sum(key.startswith("versions/") for key in files),
        "field_offers": sum(key.startswith("field_offers/") for key in files),
        "device_policy": revision(files["device_policy.json"]) if "device_policy.json" in files else None,
        "simulation_policy": revision(files["policy.json"]) if "policy.json" in files else None,
        "mode_coverage": files.get("all-modes/device.json", {}).get("covered", 0),
        "tactical_models": sum(MODEL_FILE.fullmatch(key) is not None for key in files),
    }


def export_checkpoint(root, destination):
    root, destination = Path(root), Path(destination)
    active = _archive(root, destination, _round_info(root), current=True)
    manifest = destination / "manifest.json"
    existing = read_json(manifest, {}).get("rounds", [])
    rounds = {entry["round"]: entry for entry in existing}
    archive_dir = root.parent / "archives"
    for archived in sorted(archive_dir.glob("circuit-top3-*")):
        if archived.is_dir() and not archived.is_symlink() and ROUND_ID.fullmatch(archived.name):
            info = _round_info(archived)
            if info["id"] != active["round"]:
                rounds[info["id"]] = _archive(archived, destination, info, current=False)
    rounds.pop(active["round"], None)
    result = {"schema": 1, "current": active["round"],
              "rounds": [active, *sorted(rounds.values(), key=lambda r: r["round"], reverse=True)]}
    readable = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    if not manifest.is_file() or manifest.read_bytes() != readable:
        _write_bytes(manifest, readable)
    return result


def restore_checkpoint(bundle, destination):
    destination = Path(destination)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Restaure a rodada em um diretório vazio.")
    data = _read_bundle(Path(bundle))
    files = data["files"]
    if any(key not in STATE_FILES and not _history_file(key) and not MODEL_FILE.fullmatch(key) for key in files):
        raise ValueError("O checkpoint contém um caminho de treinamento inválido.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "round"
        for key, artifact in files.items():
            path = staged / "data/circuit" / key
            match = MODEL_FILE.fullmatch(key)
            if match:
                try:
                    model = base64.b64decode(artifact, validate=True)
                except (binascii.Error, TypeError, ValueError) as error:
                    raise ValueError("Checkpoint contém pesos táticos inválidos.") from error
                if len(model) > 65536 or sha256(model).hexdigest()[:20] != match[1]:
                    raise ValueError("Checkpoint contém pesos táticos inválidos.")
                _write_bytes(path, model)
            else:
                save_json(path, artifact)
        matches = "".join(encode(row) + "\n" for row in data["matches"])
        _write_bytes(staged / "logs/gameplay_matches.jsonl", matches.encode())
        staged.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export", help="Atualizar os arquivos de aprendizado do repositório")
    export.add_argument("--state-dir", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    restore = commands.add_parser("restore", help="Extrair uma rodada para um diretório vazio")
    restore.add_argument("--bundle", required=True, type=Path)
    restore.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "export":
        result = export_checkpoint(args.state_dir, args.output)
        print(f"{len(result['rounds'])} rodada(s) exportadas em {args.output / 'manifest.json'}")
    else:
        restore_checkpoint(args.bundle, args.output)
        print(f"Rodada extraída em {args.output}")


if __name__ == "__main__":
    main()
