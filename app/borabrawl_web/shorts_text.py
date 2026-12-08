"""Write grounded captions with a local model and a deterministic fallback."""

import json
import re

import requests

from circuit_rules import EVENTS


OLLAMA = "http://127.0.0.1:11439/api/chat"
FORMAT = {"type": "object", "additionalProperties": False, "required": ["title", "description"],
          "properties": {"title": {"type": "string"}, "description": {"type": "string"}}}


def _safe(value):
    return re.sub(r"[\x00-\x09\x0b-\x1f<>]", "", value).strip()


def _description(value):
    return _safe(value).encode("utf-8")[:5000].decode("utf-8", errors="ignore")


def metadata(clip, url, settings):
    mode = EVENTS.get(clip.match["mode"])
    display = {"elprimo": "El Primo", "mrp": "Mr. P", "8bit": "8-Bit"}
    brawler = clip.match["brawler"]
    facts = {
        "lance": clip.event["label"],
        "brawler": display.get(brawler, brawler.title()),
        "evento": mode.title if mode else "Brawl Stars",
        "mapa": (clip.match.get("map") or "mapa da rodada").strip(),
        "resultado": "Vitória" if clip.result and clip.result.get("victory") else "",
        "live": url,
    }
    title = f"{facts['lance']} com {facts['brawler']} | {facts['evento']}"
    description = f"{facts['lance']} de {facts['brawler']} em {facts['evento']}, no mapa {facts['mapa']}."
    if facts["resultado"]:
        description += f" Resultado confirmado da partida: {facts['resultado'].lower()}."
    model_status = "template"
    if not settings["title_pattern"] or not settings["description_pattern"]:
        try:
            generated = local_model(settings["model"], {key: value for key, value in facts.items() if key != "live"})
            title, description, model_status = generated["title"], generated["description"], "local"
        except (requests.RequestException, ValueError, TypeError, KeyError):
            pass
    if settings["title_pattern"]:
        title = settings["title_pattern"].format(**facts)
    if settings["description_pattern"]:
        description = settings["description_pattern"].format(**facts)
    if url and url not in description:
        description += "\n\nLive original\n" + url
    return _safe(title)[:100] or "BoraBrawl | Melhor lance da partida", _description(description), model_status


def local_model(model, facts):
    team = "da equipe" in facts["lance"].casefold()
    schema = FORMAT
    if team:
        event, brawler, mode, map_name = (facts[key] for key in ("lance", "brawler", "evento", "mapa"))
        schema = {**FORMAT, "properties": {
            "title": {"type": "string", "enum": [
                f"{event} com {brawler} em campo | {mode}", f"{event} em {mode} com {brawler}",
                f"{event} no mapa {map_name} com {brawler}",
            ]},
            "description": {"type": "string", "enum": [
                f"{brawler} em campo durante um lance de {mode} no mapa {map_name}. {event}.",
                f"{event} em uma partida de {mode} no mapa {map_name}, com {brawler} em campo.",
            ]},
        }}
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(OLLAMA, timeout=(2, 30), json={
            "model": model, "stream": False, "think": False, "format": schema, "keep_alive": "2m",
            "options": {"num_thread": 2, "num_predict": 136, "num_ctx": 1024, "temperature": .20},
            "messages": [
                {"role": "system", "content": (
                    "Escreva título e descrição curtos e naturais para um Short de Brawl Stars em português brasileiro. "
                    "Os campos de entrada são fatos. Inclua a expressão exata do campo lance no título. "
                    "Se o lance for da equipe, cite o brawler apenas como participante. "
                    "Exemplo: Gol da equipe com Edgar em campo. Use somente os fatos dados. "
                    "Evite números extras, links, citações e hashtags. "
                    "Devolva JSON com title e description."
                )},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
            ],
        })
        response.raise_for_status()
        candidate = json.loads(response.json()["message"]["content"])
    if not all(isinstance(candidate.get(key), str) and candidate[key].strip() for key in ("title", "description")):
        raise ValueError("Resposta de texto incompleta.")
    merged = f"{candidate['title']} {candidate['description']}".casefold()
    numbers = re.findall(r"\d+", " ".join(facts.values()))
    if team and any(candidate[key] not in schema["properties"][key]["enum"] for key in ("title", "description")):
        raise ValueError("O texto precisa preservar a autoria do lance.")
    if (facts["lance"].casefold() not in candidate["title"].casefold()
            or facts["brawler"].casefold() not in merged or "http" in merged
            or any(number not in numbers for number in re.findall(r"\d+", merged))
            or "vitória" in merged and not facts["resultado"]
            or "gol" in merged and "gol" not in facts["lance"].casefold()
            or "elimina" in merged and "elimina" not in facts["lance"].casefold()):
        raise ValueError("Texto fora das evidências observadas.")
    return candidate
