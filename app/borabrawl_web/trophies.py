"""Account-scoped trophy readings and compact history for the panel."""

from collections import defaultdict
from pathlib import Path
from threading import Lock
import time

from brawl_ball_catalog import load_catalog
from circuit_audit import reconciled_matches
from circuit_policy import read_json, save_json
from gameplay_review import read_records
from utils import normalize_brawler_name


PERIODS = {"24h": (86_400, 3600), "7d": (7 * 86_400, 86_400), "30d": (30 * 86_400, 86_400)}


class TrophyPanel:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.history = self.directory / "logs/gameplay_matches.jsonl"
        self.path = self.directory / "data/account_trophies.json"
        self._totals = self._read(self.path)
        self._account = self._read(self.directory / "data/validation_roster.json").get("player")
        self._history_version = None
        self._history_rows = []
        self._cache_key = None
        self._rank = []
        self._activity = {}
        self._lock = Lock()
        self._next_read = 0.
        self._pending = None

    @staticmethod
    def _read(path):
        try:
            data = read_json(path, {})
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _version(path):
        try:
            stat = path.stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
        except OSError:
            return None

    def records(self):
        with self._lock:
            return self._records()

    def _records(self):
        version = self._version(self.history)
        if version != self._history_version:
            self._history_rows = read_records(self.history)
            self._history_version = version
        return self._history_rows

    def total(self):
        return self._totals.get(self._account) if self._account else None

    def sample(self, controller):
        from phone_trophies import read_account_trophy_total, read_lobby_player
        from state_finder import is_in_lobby
        import cv2

        now = time.monotonic()
        if now < self._next_read:
            return
        frame = controller.latest()
        if not frame or frame.raw is None or not 0 <= time.time() - frame.timestamp < .8:
            return
        if not is_in_lobby(cv2.cvtColor(frame.raw, cv2.COLOR_RGB2BGR)):
            self._pending = None
            return
        self._next_read = now + 1
        account = read_lobby_player(frame.raw)
        value = read_account_trophy_total(frame.raw) if account else None
        if value is None:
            self._pending = None
            self._next_read = now + 5
            return
        previous = self._pending
        self._pending = account, value, frame.number, now
        if previous is None or previous[:2] != (account, value) or previous[2] == frame.number or now - previous[3] > 8:
            return
        self._account = account
        self._next_read = now + 18
        self._pending = None
        totals = {**self._totals, account: {"value": value, "observed_at": frame.timestamp}}
        save_json(self.path, totals)
        self._totals = totals

    def _refresh_rank(self):
        roster_path = self.directory / "data/validation_roster.json"
        prestige_path = self.directory / "data/prestige.json"
        version = (self._version(roster_path), self._version(prestige_path), self._version(self.history), self._account)
        if version == self._cache_key:
            return
        roster = self._read(roster_path)
        account = self._account
        prestige = self._read(prestige_path).get("accounts", {}).get(account, {})
        owned = set(prestige.get("order", ()))
        if roster.get("player") == account and account:
            owned.update(roster.get("brawlers", ()))
        owned = {normalize_brawler_name(name) for name in owned if isinstance(name, str)}
        raw = self._records()
        scoped = [row for row in raw if account and (row.get("prestige_account") or row.get("trophy_account")) == account]
        ids = {row.get("attempt_id") for row in scoped if row.get("attempt_id")}
        scoped.extend(row for row in raw if row.get("trophy_adjusts") in ids and not row.get("prestige_account")
                      and not row.get("trophy_account"))
        rows = reconciled_matches(scoped)
        latest, activity = {}, defaultdict(list)
        for row in rows:
            name = normalize_brawler_name(row["brawler"])
            delta = row.get("observed_delta")
            if not row["confirmed"] or type(delta) is not int or not -100 <= delta <= 100:
                continue
            activity[name].append((row["completed_at"], delta))
            total = row.get("prestige_trophies_seen") if row.get("profile") == "prestige" else row.get("trophies")
            if type(total) is int and total >= 0:
                latest[name] = total, row["completed_at"]

        rank = []
        catalog = load_catalog()
        for name in owned:
            profile = catalog.get(name)
            progress = prestige.get("brawlers", {}).get(name, {})
            value = progress.get("trophies")
            stamp = progress.get("last_match_at")
            recent = latest.get(name)
            if recent and (type(value) is not int or recent[1] > (stamp or 0)):
                value, stamp = recent
            rank.append({"id": name, "name": profile.name if profile else name,
                         "trophies": value if type(value) is int and value >= 0 else None,
                         "prestige": progress.get("level"), "observed_at": stamp})
        rank.sort(key=lambda row: (row["trophies"] is None, -(row["trophies"] or 0), row["name"].casefold()))
        self._rank, self._activity = rank, activity
        self._cache_key = version

    def snapshot(self, period="7d", selected=None, *, now=None):
        if period not in PERIODS:
            raise ValueError("Escolha 24 h, 7 dias ou 30 dias.")
        choose_default = selected is None
        selected = tuple(dict.fromkeys(name for name in (selected or ()) if name))
        if len(selected) > 4:
            raise ValueError("Compare até quatro brawlers.")
        now = time.time() if now is None else now
        seconds, step = PERIODS[period]
        start = now - seconds
        with self._lock:
            self._refresh_rank()
            catalog = {row["id"]: row["name"] for row in self._rank}
            if any(name not in catalog for name in selected):
                raise ValueError("Escolha brawlers do elenco da conta.")
            if choose_default:
                selected = tuple(name for name in catalog if any(
                    start <= stamp <= now for stamp, _ in self._activity.get(name, ())))[:2]
            series = []
            for name in selected:
                buckets = [0] * (seconds // step)
                matches = 0
                for stamp, delta in self._activity.get(name, ()):
                    if start <= stamp <= now:
                        buckets[min(len(buckets) - 1, int((stamp - start) // step))] += delta
                        matches += 1
                points = [0] if matches else []
                if matches:
                    for amount in buckets:
                        points.append(points[-1] + amount)
                series.append({"id": name, "name": catalog[name], "matches": matches, "points": points})
            return {"period": period, "start": start, "step": step, "brawlers": self._rank, "series": series}
