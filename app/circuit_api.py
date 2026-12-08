"""Small, read-only cache of the official API fields used by the circuit."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
import time

import requests

from circuit_policy import read_json, save_json
from circuit_rules import BALL, BOUNTY, EVENTS, GEMS, HEIST, KNOCKOUT, TRIO, ZONE
from gameplay_review import result_matches
from phone_skins import label_key
from utils import _extract_api_token, _load_brawl_stars_api_toml_config, get_config_player_tag, normalize_brawler_name


MODES = {"brawlball": BALL, "trioshowdown": TRIO, "showdowntrio": TRIO, "gemgrab": GEMS,
         "knockout": KNOCKOUT, "hotzone": ZONE, "kingofhill": ZONE, "bounty": BOUNTY, "heist": HEIST}
_FETCHER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="circuit-api")


def _stamp(value):
    if not isinstance(value, str):
        return None
    for fmt in ("%Y%m%dT%H%M%S.%fZ", "%Y%m%dT%H%M%SZ"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _get(path, token):
    response = requests.get(f"https://api.brawlstars.com/v1/{path}", headers={"Authorization": f"Bearer {token}"},
                            timeout=(3, 5))
    response.raise_for_status()
    return response.json()


def _credentials():
    config = _load_brawl_stars_api_toml_config("cfg/brawl_stars_api.toml")
    token = _extract_api_token(config.get("api_token", ""))
    tag = "#" + get_config_player_tag(config).strip().upper().lstrip("#")
    return (token, tag) if token and re.fullmatch(r"#[0289PYLQGRJCUV]{3,20}", tag) else None


def _player(raw):
    roster = {normalize_brawler_name(row["name"]): {"power": row.get("power"), "trophies": row.get("trophies"),
                                                     "id": row.get("id")}
              for row in raw.get("brawlers", ()) if isinstance(row.get("name"), str)}
    return {"roster": roster, "player": {"tag": raw.get("tag"), "name": raw.get("name")}}


def _rotation(raw):
    rotations = []
    for row in raw:
        event = row.get("event") or {}
        mode = MODES.get(label_key(event.get("mode", "")))
        start, end = _stamp(row.get("startTime")), _stamp(row.get("endTime"))
        if mode and start is not None and end is not None:
            rotations.append({"mode": mode, "map": event.get("map"), "id": event.get("id"), "start": start, "end": end})
    return {"rotation": rotations}


def _matches(raw, tag, *, prestige=False):
    matches = []
    for row in raw.get("items", ()):
        battle, event = row.get("battle") or {}, row.get("event") or {}
        mode = MODES.get(label_key(event.get("mode") or battle.get("mode") or ""))
        when = _stamp(row.get("battleTime"))
        teams = battle.get("teams") or [battle.get("players") or ()]
        fighter = next((entry.get("brawler") for team in teams for entry in team if entry.get("tag") == tag), None)
        result = battle.get("result")
        if prestige and mode == TRIO and type(battle.get("rank")) is int:
            rank = battle["rank"]
            result = ("1st", "2nd", "3rd", "4th")[rank - 1] if 1 <= rank <= 4 else None
        if mode in EVENTS and (prestige or mode != TRIO) and when is not None and fighter and result_matches(mode, result):
            receipt = {"mode": mode, "map": event.get("map"), "id": event.get("id"), "time": when,
                       "brawler": normalize_brawler_name(fighter.get("name", "")), "result": result}
            delta = battle.get("trophyChange")
            if prestige and type(delta) is int and -100 <= delta <= 100:
                receipt["delta"] = delta
            matches.append(receipt)
    return {"matches": matches}


def fetch_snapshot():
    if not (credentials := _credentials()):
        return None
    token, tag = credentials
    path = f"players/%23{tag[1:]}"
    return {"updated_at": time.time(), **_player(_get(path, token)), **_rotation(_get("events/rotation", token)),
            **_matches(_get(path + "/battlelog", token), tag)}


def _retry_after(response):
    value = response.headers.get("Retry-After", "")
    if value.isdecimal():
        return int(value)
    try:
        return max(0, int(parsedate_to_datetime(value).timestamp() - time.time()))
    except (TypeError, ValueError, OverflowError):
        return 120


def fetch_prestige_snapshot(previous):
    if not (credentials := _credentials()):
        return None, 120
    token, tag = credentials
    path = f"players/%23{tag[1:]}"
    snapshot = dict(previous) if previous.get("account_tag") == tag else {"account_tag": tag}
    retry = 90
    successes = 0
    for key, endpoint, decode in (
        ("matches", path + "/battlelog", lambda raw: _matches(raw, tag, prestige=True)),
        ("roster", path, _player),
        ("rotation", "events/rotation", _rotation),
    ):
        try:
            snapshot.update(decode(_get(endpoint, token)))
        except requests.HTTPError as error:
            response = error.response
            if response is not None and response.status_code in {401, 403, 429}:
                retry = max(retry, 600 if response.status_code in {401, 403} else _retry_after(response))
                break
        except (OSError, ValueError, TypeError, KeyError, AttributeError, requests.RequestException):
            continue
        else:
            snapshot[f"{key}_at"] = time.time()
            successes += 1
    snapshot["status"] = "ready" if successes == 3 else "partial" if successes else "unavailable"
    return snapshot, retry


class CircuitApi:
    def __init__(self, path):
        self.path = path
        self.snapshot = read_json(path, {})
        self._request = None
        self._next_fetch = 0.0
        self.status = "cached" if self.snapshot else "pending"

    def advance(self):
        if self._request is not None and self._request.done():
            try:
                if snapshot := self._request.result():
                    self.snapshot = snapshot
                    save_json(self.path, snapshot)
                    self.status = "ready"
                else:
                    self.status = "unconfigured"
            except (OSError, ValueError, KeyError, TypeError, requests.RequestException):
                self.status = "cached" if self.snapshot else "unavailable"
            self._request = None
        if self._request is None and time.monotonic() >= self._next_fetch:
            self._next_fetch = time.monotonic() + 120
            self._request = _FETCHER.submit(fetch_snapshot)

    def rotation(self):
        now = time.time()
        if not self.snapshot or now - self.snapshot["updated_at"] > 420:
            return ()
        return tuple(row for row in self.snapshot["rotation"] if row["start"] <= now < row["end"])

    def result_for(self, attempt, *, require_map=True):
        if require_map and not attempt.get("map_id") and not attempt.get("map"):
            return None
        candidates = [row for row in self.snapshot.get("matches", ())
                      if row["mode"] == attempt["mode"] and row["brawler"] == attempt["brawler"]
                      and (not require_map or attempt.get("map_id") == row["id"]
                           or label_key(attempt.get("map")) == label_key(row["map"]))
                      and -3 <= row["time"] - attempt["started_at"] <= 260]
        return candidates[0] if len(candidates) == 1 else None


class PrestigeApi:
    def __init__(self, path):
        self.path = path
        try:
            cached = read_json(path, {})
        except (OSError, ValueError):
            cached = {}
        self.snapshot = cached if isinstance(cached, dict) else {}
        self.status = "pending"
        self._request = None
        self._next_fetch = 0
        self._failures = 0

    def advance(self):
        now = time.monotonic()
        if self._request is not None and self._request.done():
            try:
                snapshot, retry = self._request.result()
                self.snapshot = snapshot or {}
                self.status = self.snapshot.get("status", "unconfigured")
                if snapshot:
                    save_json(self.path, snapshot)
            except (OSError, ValueError, KeyError, TypeError, requests.RequestException):
                self.status, retry = "unavailable", 120
            self._failures = self._failures + 1 if self.status == "unavailable" else 0
            self._next_fetch = now + max(retry, min(900, 30 * 2 ** min(self._failures, 5)))
            self._request = None
        if self._request is None and now >= self._next_fetch:
            self._request = _FETCHER.submit(fetch_prestige_snapshot, self.snapshot)

    def rotation(self, now):
        if self.status in {"pending", "unconfigured"} or not 0 <= now - self.snapshot.get("rotation_at", 0) <= 420:
            return {}
        groups = {}
        for event in self.snapshot.get("rotation", []):
            if event["start"] <= now < event["end"]:
                groups.setdefault(event["mode"], []).append(event)
        return {mode: events[0] for mode, events in groups.items() if len(events) == 1}

    def receipts(self, now):
        if self.status in {"pending", "unconfigured"} or not 0 <= now - self.snapshot.get("matches_at", 0) <= 420:
            return ()
        player = self.snapshot.get("player", {})
        if not player.get("tag") or player["tag"] != self.snapshot.get("account_tag"):
            return ()
        return self.snapshot.get("matches", ())
