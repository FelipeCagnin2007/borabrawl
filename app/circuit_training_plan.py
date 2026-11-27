"""Selection shared by the training worker and dashboard."""

from circuit_policy import read_json
from circuit_rules import EVENTS
from utils import normalize_brawler_name


MAX_BRAWLERS_PER_EVENT = 5


def validate_plan(payload):
    if not isinstance(payload, dict) or payload.get("kind") not in ("top3", "custom"):
        raise ValueError("Escolha Circuito Top 3 ou Treino personalizado.")
    events = payload.get("events")
    if not isinstance(events, list) or len(events) > len(EVENTS):
        raise ValueError("A lista de eventos do treino é inválida.")

    selection = []
    seen = set()
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("O evento de treino é inválido.")
        mode, names = event.get("mode"), event.get("brawlers")
        if not isinstance(mode, str) or mode not in EVENTS or mode in seen:
            raise ValueError("Inclua cada evento válido uma única vez.")
        if not isinstance(names, list) or not 1 <= len(names) <= MAX_BRAWLERS_PER_EVENT:
            raise ValueError(f"Selecione de um a {MAX_BRAWLERS_PER_EVENT} brawlers por evento.")
        if not all(isinstance(name, str) for name in names):
            raise ValueError("A seleção de brawlers é inválida.")
        brawlers = [normalize_brawler_name(name) for name in names]
        if not all(brawlers) or len(brawlers) != len(set(brawlers)):
            raise ValueError("Selecione brawlers diferentes dentro do mesmo evento.")
        selection.append({"mode": mode, "brawlers": brawlers})
        seen.add(mode)

    if payload["kind"] == "custom" and not selection:
        raise ValueError("Adicione pelo menos um brawler a um evento para treinar.")
    return {"kind": payload["kind"], "events": selection}


def load_plan(state):
    return read_json(state / "custom/plan.json", {"kind": "top3", "events": []})
