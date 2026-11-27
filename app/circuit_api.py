"""Small, read-only cache of the official API fields used by the circuit."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import re
import time

import requests

from circuit_policy import read_json, save_json
from circuit_rules import BALL, BOUNTY, EVENTS, GEMS, HEIST, KNOCKOUT, TRIO, ZONE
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


def fetch_snapshot():
    config = _load_brawl_stars_api_toml_config("cfg/brawl_stars_api.toml")
    token = _extract_api_token(config.get("api_token", ""))
    tag = "#" + get_config_player_tag(config).strip().upper().lstrip("#")
    if not token or not re.fullmatch(r"#[0289PYLQGRJCUV]{3,20}", tag):
        return None
    encoded = "%23" + tag[1:]
    player = _get(f"players/{encoded}", token)
    roster = {normalize_brawler_name(row["name"]): {"power": row.get("power"), "trophies": row.get("trophies"),
                                                     "id": row.get("id")}
              for row in player.get("brawlers", ()) if isinstance(row.get("name"), str)}
    rotations = []
    for row in _get("events/rotation", token):
        event = row.get("event") or {}
        mode = MODES.get(label_key(event.get("mode", "")))
        start, end = _stamp(row.get("startTime")), _stamp(row.get("endTime"))
        if mode and start is not None and end is not None:
            rotations.append({"mode": mode, "map": event.get("map"), "id": event.get("id"), "start": start, "end": end})
    matches = []
    for row in _get(f"players/{encoded}/battlelog", token).get("items", ()):
        battle, event = row.get("battle") or {}, row.get("event") or {}
        mode = MODES.get(label_key(event.get("mode") or battle.get("mode") or ""))
        when = _stamp(row.get("battleTime"))
        teams = battle.get("teams") or [battle.get("players") or ()]
        fighter = next((entry.get("brawler") for team in teams for entry in team if entry.get("tag") == tag), None)
        # Team-mode result is a reliable cross-check. Trio placements use the in-game receipt.
        if mode in EVENTS and mode != TRIO and when is not None and fighter and battle.get("result") in {
                "victory", "defeat", "draw"}:
            matches.append({"mode": mode, "map": event.get("map"), "id": event.get("id"), "time": when,
                            "brawler": normalize_brawler_name(fighter.get("name", "")), "result": battle["result"]})
    return {"updated_at": time.time(), "rotation": rotations, "roster": roster, "matches": matches}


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

    def result_for(self, attempt):
        if not attempt.get("map_id") and not attempt.get("map"):
            return None
        candidates = [row for row in self.snapshot.get("matches", ())
                      if row["mode"] == attempt["mode"] and row["brawler"] == attempt["brawler"]
                      and (attempt.get("map_id") == row["id"] or label_key(attempt.get("map")) == label_key(row["map"]))
                      and -3 <= row["time"] - attempt["started_at"] <= 260]
        return candidates[0] if len(candidates) == 1 else None
