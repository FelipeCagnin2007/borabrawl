"""Localized game names and their corresponding BrawlAPI identifiers."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import logging
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import Request, urlopen

from brawl_ball_catalog import load_catalog
from utils import write_state_json


BASE_URL = "https://api.brawlapi.com/v2/raw/"
TABLES = ("csv_logic/skins", "csv_logic/skin_confs", "csv_logic/characters",
          "localization/pt", "localization/texts", "csv_logic/locations")
MAP_MODES = {"BrawlBall": "brawl-ball", "TrioShowdown": "showdown-trio", "GemGrab": "gem-grab",
             "SmashGrab": "gem-grab", "Knockout": "knockout", "HotZone": "hot-zone", "KingOfHill": "hot-zone", "Bounty": "bounty",
             "Heist": "heist"}
BOOTSTRAP = {"elvamprimo": ("elprimo",), "vamprimo": ("elprimo",)}
OCR_PAIRS = frozenset(("0o", "1i", "1l", "2z", "5s", "8b", "bd", "cg", "ft", "il"))
REFRESH_SECONDS = 12 * 60 * 60
LOG = logging.getLogger(__name__)


def label_key(value):
    value = re.sub(r"<[^>]+>", "", str(value))
    value = unicodedata.normalize("NFKD", value.casefold())
    return re.sub(r"[^a-z0-9]", "", value)


def build_skin_index(snapshots, catalog=None):
    catalog = catalog or load_catalog()
    generations = set()
    tables = []
    for path in TABLES:
        snapshot = snapshots[path]
        metadata, rows = snapshot["metadata"], snapshot["data"]
        if (metadata.get("file") != path + ".csv" or not isinstance(rows, dict)
                or not rows or len(rows) != metadata.get("rowCount") or not metadata.get("generatedAt")):
            raise ValueError(f"Tabela de skins incompleta: {path}")
        generations.add(metadata["generatedAt"])
        tables.append(rows)
    if len(generations) != 1:
        raise ValueError("As tabelas de skins pertencem a versões diferentes.")

    skins, confs, characters, pt, en, locations = tables
    names = {base.id: label_key(base.name) for base in catalog.roster()}
    owners_by_form = {profile.form: brawler_id for brawler_id, profiles in catalog.variants.items() for profile in profiles}
    aliases = {}
    for skin in skins.values():
        if skin.get("Disabled"):
            continue
        conf = confs.get(skin.get("Conf"), {})
        form = conf.get("Character")
        owner = names.get(owners_by_form.get(form, characters.get(form, {}).get("id")))
        if not owner:
            continue
        for table, language in ((pt, "PT"), (en, "EN")):
            title = table.get(skin.get("TID"), {}).get(language)
            if title and (key := label_key(title)):
                aliases.setdefault(key, set()).add(owner)
    if not aliases:
        raise ValueError("A BrawlAPI não retornou skins com brawler reconhecido.")
    maps = {mode: {} for mode in dict.fromkeys(MAP_MODES.values())}
    for location in locations.values():
        mode = MAP_MODES.get(location.get("GameModeVariation"))
        identifier = location.get("id")
        if not mode or location.get("Disabled") or not isinstance(identifier, int):
            continue
        for table, language in ((pt, "PT"), (en, "EN")):
            title = table.get(location.get("TID"), {}).get(language)
            if title and (key := label_key(title)):
                maps[mode].setdefault(key, set()).add(identifier)
    return {"version": generations.pop(),
            "aliases": {key: sorted(owners) for key, owners in sorted(aliases.items())},
            "maps": {mode: {name: sorted(ids) for name, ids in sorted(names.items())} for mode, names in maps.items()}}


def fetch_skin_index():
    def fetch(path):
        request = Request(BASE_URL + path + ".json", headers={"User-Agent": "Borabrawl", "Accept": "application/json"})
        with urlopen(request, timeout=8) as response:
            return json.load(response)

    with ThreadPoolExecutor(max_workers=len(TABLES)) as executor:
        return build_skin_index(dict(zip(TABLES, executor.map(fetch, TABLES))))


def identify_card(texts, target, known_names, aliases, normalize_base):
    confirmed = False
    skin = None
    for text in texts:
        base = normalize_base(text)
        variants = set(aliases.get(label_key(text), ()))
        owners = variants | ({base} if base in known_names or base == target else set())
        if owners and target not in owners:
            return False, None
        if owners == {target}:
            confirmed = True
            if variants and label_key(text) != target:
                skin = str(text).strip()
    return confirmed, skin


class SkinCache:
    def __init__(self, path):
        self.path = Path(path)
        self.aliases = dict(BOOTSTRAP)
        self.version = None
        self.maps = {}
        self.retry_at = 0.0
        self.job = None
        try:
            self._load(json.loads(self.path.read_text(encoding="utf-8")))
            age = max(0, time.time() - self.path.stat().st_mtime)
            self.retry_at = time.monotonic() + max(0, REFRESH_SECONDS - age)
        except (OSError, TypeError, ValueError, KeyError):
            pass

    def _load(self, data):
        aliases = data["aliases"]
        if not isinstance(data["version"], str) or not isinstance(aliases, dict) or not aliases:
            raise ValueError("Cache de skins inválido.")
        if any(not key or not isinstance(values, list) or not values
               or any(not isinstance(value, str) or not value for value in values) for key, values in aliases.items()):
            raise ValueError("Apelidos de skins inválidos.")
        self.version = data["version"]
        self.aliases = {**BOOTSTRAP, **{key: tuple(values) for key, values in aliases.items()}}
        self.maps = data.get("maps", {})

    def map_id(self, mode, title):
        maps = self.maps.get(mode, {})
        key = label_key(title)
        ids = maps.get(key, ())
        if not ids and len(key) >= 8:
            allowed = 8 if len(key) >= 17 else 4
            matches = set()
            for name, candidates in maps.items():
                if len(key) == len(name) + 1 and any(
                        character in "fijl1" and key[index + 1:index + 2] in {"i", "l"}
                        and key[:index] + key[index + 1:] == name for index, character in enumerate(key)):
                    matches.update(candidates)
                    continue
                if len(name) != len(key):
                    continue
                cost = sum(1 if "".join(sorted((left, right))) in OCR_PAIRS else 4
                           for left, right in zip(name, key) if left != right)
                if cost <= allowed:
                    matches.update(candidates)
            ids = tuple(matches)
        return ids[0] if len(ids) == 1 else None

    def refresh_in_lobby(self):
        """Collect a finished refresh here so identity rules change only in the lobby."""
        now = time.monotonic()
        if self.job is not None:
            if not self.job.done():
                return
            try:
                data = self.job.result()
                write_state_json(self.path, data)
                self._load(data)
                self.retry_at = now + REFRESH_SECONDS
                LOG.info("Skins BrawlAPI %s · %d nomes", self.version, len(self.aliases))
            except (OSError, TypeError, ValueError, KeyError) as exc:
                self.retry_at = now + 300
                LOG.warning("Atualização de skins adiada: %s", exc)
            finally:
                self.job = None
        if now >= self.retry_at:
            self.job = _REFRESH_WORKER.submit(fetch_skin_index)


_REFRESH_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brawlapi-skins")


@lru_cache(maxsize=4)
def skin_cache(path):
    return SkinCache(path)
