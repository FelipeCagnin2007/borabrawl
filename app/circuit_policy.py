"""Bounds and persistence shared by the circuit engine and offline trainer."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from circuit_rules import BALL, EVENTS


@dataclass(frozen=True)
class Tuning:
    lead_ms: int = 0
    route_ms: int = 720
    quick_margin: int = 0
    retreat_percent: int = 28
    extra_goal_lanes: int = 0
    hazard_margin: int = 28
    objective_play: int = 0
    role_play: int = 0


STEPS = {
    "lead_ms": (-28, 28, 7),
    "route_ms": (480, 960, 120),
    "quick_margin": (-12, 12, 4),
    "retreat_percent": (20, 40, 4),
    "extra_goal_lanes": (0, 1, 1),
    "hazard_margin": (12, 52, 8),
    "objective_play": (0, 1, 1),
    "role_play": (0, 1, 1),
}
DEFAULT = Tuning()
SEED_POLICY = Path(__file__).resolve().parent / "cfg" / "circuit_top3_policy.json"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def revision(value):
    return sha256(encode(value).encode()).hexdigest()[:20]


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(encode(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def validate_overrides(values):
    if not isinstance(values, dict):
        raise ValueError("A calibração precisa ser um objeto JSON.")
    for name, value in values.items():
        if name not in STEPS or type(value) is not int or not STEPS[name][0] <= value <= STEPS[name][1]:
            raise ValueError(f"Parâmetro de calibração inválido · {name}")
    return values


def load_policy(path):
    data = read_json(path, {"shared": {}, "modes": {}, "kits": {}, "pairs": {}})
    if not isinstance(data, dict) or set(data) - {"shared", "modes", "kits", "pairs"} or not {"shared", "modes", "pairs"} <= set(data):
        raise ValueError("Versão de calibração incompatível.")
    data.setdefault("kits", {})
    validate_overrides(data["shared"])
    modes, kits, pairs = data["modes"], data["kits"], data["pairs"]
    if any(not isinstance(scope, dict) for scope in (modes, kits, pairs)):
        raise ValueError("Escopos de calibração inválidos.")
    valid_pairs = {f"{mode}/{brawler}" for mode, spec in EVENTS.items() for brawler in spec.brawlers}
    for scope, allowed in ((modes, set(EVENTS)), (pairs, valid_pairs)):
        for key, values in scope.items():
            if key not in allowed:
                raise ValueError(f"Escopo de calibração inválido · {key}")
            validate_overrides(values)
    allowed_roles = {f"{mode}/{kit(name)}" for mode, spec in EVENTS.items() for name in spec.brawlers}
    for key, values in kits.items():
        if key not in allowed_roles:
            raise ValueError(f"Perfil de calibração inválido · {key}")
        validate_overrides(values)
    if any("role_play" in values for values in (data["shared"], *modes.values(), *kits.values())):
        raise ValueError("A estratégia por brawler precisa de um par de brawler e evento.")
    return data


@lru_cache(maxsize=128)
def kit(brawler):
    from brawl_ball_catalog import load_catalog

    profile = load_catalog().get(brawler)
    return profile.role if profile else "unknown"


def effective(policy, mode, brawler):
    overrides = {**policy["shared"], **policy["modes"].get(mode, {}),
                 **policy.get("kits", {}).get(f"{mode}/{kit(brawler)}", {}),
                 **policy["pairs"].get(f"{mode}/{brawler}", {})}
    if mode != BALL:
        overrides.pop("extra_goal_lanes", None)
    return replace(DEFAULT, **overrides)


def matches_tuning(tuning, snapshot):
    return isinstance(snapshot, dict) and asdict(tuning) == {**asdict(DEFAULT), **snapshot}


def tuning_revision(tuning):
    return revision(asdict(tuning))
