"""Editor settings and private paths for automatic YouTube Shorts."""

from datetime import datetime
import os
from pathlib import Path
import re
from string import Formatter
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from circuit_policy import read_json, save_json


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
CHANNEL_ID = re.compile(r"UC[A-Za-z0-9_-]{22}")
LIVE_KEY = re.compile(r"[A-Za-z0-9_-]{8,128}")
HIGHLIGHTS = ("goal", "elimination", "decisive")
PRIVACY = ("public", "unlisted", "private")
TEXT_FIELDS = frozenset({"lance", "brawler", "evento", "mapa", "resultado", "live"})
BRASILIA = ZoneInfo("America/Sao_Paulo")
DEFAULTS = {
    "enabled": False, "live_url": "", "visibility": "public", "audience": None,
    "daily_limit": 30, "min_seconds": 15, "max_seconds": 35, "highlights": list(HIGHLIGHTS),
    "model": "qwen3:1.7b", "title_pattern": "", "description_pattern": "", "notify_subscribers": False,
}


def today():
    return datetime.now(BRASILIA).date().isoformat()


class ShortsPaths:
    def __init__(self, *, state=None, config=None, runtime=None):
        self.state = Path(state or Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "borabrawl")
        self.config = Path(config or Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "borabrawl")
        self.runtime = Path(runtime or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "borabrawl-shorts")
        self.settings = self.config / "shorts.json"
        self.oauth_client = self.config / "shorts-oauth-client.json"
        self.oauth = self.config / "shorts-oauth.json"
        self.shared_publisher = self.config / "shorts-boletim.json"
        self.shared_quota = self.config / "shorts-boletim-quota.json"
        self.ledger = self.config / "shorts-uploads.json"
        self.test = self.config / "shorts-test.json"
        self.status = self.state / "shorts-status.json"
        self.health = self.state / "logs/live_health.json"
        self.socket = self.runtime / "capture.sock"
        self.capture = self.runtime / "capture.json"

    def read(self):
        value = read_json(self.settings, {})
        return validate_settings({**DEFAULTS, **value})


def video_id(url):
    if not isinstance(url, str) or len(url) > 400:
        raise ValueError("Informe um link válido da live no YouTube.")
    if not url.strip():
        return ""
    parts = urlsplit(url.strip())
    host = parts.netloc.casefold()
    if parts.scheme != "https" or host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        raise ValueError("Use um link HTTPS da live no YouTube.")
    if host == "youtu.be":
        value = parts.path.strip("/")
    elif parts.path.startswith("/live/"):
        value = parts.path.removeprefix("/live/").rstrip("/")
    elif parts.path == "/watch":
        value = parse_qs(parts.query).get("v", [""])[0]
    else:
        value = ""
    if not VIDEO_ID.fullmatch(value):
        raise ValueError("Informe o link da transmissão, com o identificador do vídeo.")
    return value


def video_url(video):
    return f"https://www.youtube.com/watch?v={video}" if video else ""


def _pattern(value, maximum):
    if not isinstance(value, str) or len(value.encode("utf-8")) > maximum:
        raise ValueError("O modelo de texto é longo demais.")
    if "<" in value or ">" in value:
        raise ValueError("O título e a descrição aceitam texto simples.")
    try:
        if any(field is not None and (field not in TEXT_FIELDS or spec or conversion)
               for _, field, spec, conversion in Formatter().parse(value)):
            raise ValueError()
    except ValueError:
        raise ValueError("Use campos como {lance}, {brawler}, {evento}, {mapa}, {resultado} ou {live}.") from None
    return value.strip()


def validate_settings(settings):
    if not isinstance(settings, dict) or settings.keys() - DEFAULTS.keys():
        raise ValueError("A configuração de Shorts é inválida.")
    values = {**DEFAULTS, **settings}
    for key in ("enabled", "notify_subscribers"):
        if type(values[key]) is not bool:
            raise ValueError("Informe uma opção válida.")
    if type(values["daily_limit"]) is not int or not 1 <= values["daily_limit"] <= 30:
        raise ValueError("O limite diário deve ficar entre 1 e 30.")
    minimum, maximum = values["min_seconds"], values["max_seconds"]
    if type(minimum) is not int or type(maximum) is not int or not 10 <= minimum <= maximum <= 55:
        raise ValueError("A duração deve ficar entre 10 e 55 segundos, com o mínimo menor ou igual ao máximo.")
    if values["visibility"] not in PRIVACY or values["audience"] is not None and type(values["audience"]) is not bool:
        raise ValueError("Escolha a visibilidade e o público dos Shorts.")
    kinds = values["highlights"]
    if not isinstance(kinds, list) or not kinds or any(kind not in HIGHLIGHTS for kind in kinds):
        raise ValueError("Escolha pelo menos um tipo de lance.")
    values["highlights"] = [kind for kind in HIGHLIGHTS if kind in kinds]
    if not isinstance(values["model"], str) or not re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,80}", values["model"]):
        raise ValueError("Informe um nome de modelo Ollama válido.")
    values["live_url"] = video_url(video_id(values["live_url"]))
    values["title_pattern"] = _pattern(values["title_pattern"], 300)
    values["description_pattern"] = _pattern(values["description_pattern"], 2000)
    return values


def save_live_key(paths, key):
    import tempfile

    if not isinstance(key, str) or not LIVE_KEY.fullmatch(key.strip()):
        raise ValueError("A chave de transmissão tem formato inválido.")
    paths.config.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=paths.config, mode="w", encoding="ascii", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(key.strip() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(paths.config / "youtube-stream-key")
        finally:
            tmp.unlink(missing_ok=True)


def status(paths):
    try:
        settings = paths.read()
        oauth = read_json(paths.oauth, {})
        ledger = read_json(paths.ledger, {})
        state = read_json(paths.status, {})
        test = read_json(paths.test, {})
    except (OSError, ValueError, TypeError):
        raise RuntimeError("O painel não conseguiu ler a configuração de Shorts.") from None
    rows = list(ledger.values())
    confirmed = [row for row in rows if row.get("video") and row.get("state") == "confirmed"]
    recent = sorted(confirmed, key=lambda row: row["updated"], reverse=True)[:20]
    return {
        "settings": settings,
        "client_configured": paths.oauth_client.is_file(),
        "key_configured": (paths.config / "youtube-stream-key").is_file(),
        "channel": oauth.get("channel"),
        "tested": any(row.get("test") is True and row.get("channel") == oauth.get("channel", {}).get("id")
                      for row in confirmed),
        "worker": {key: state.get(key) for key in ("phase", "reason", "queued", "source", "updated", "model")},
        "test": {key: test.get(key) for key in ("pending", "expires")},
        "today": sum(row.get("day") == today() and row.get("state") == "confirmed" for row in rows),
        "recent": [{key: row.get(key) for key in ("video", "title", "visibility", "test", "updated", "channel")}
                   for row in recent],
    }
