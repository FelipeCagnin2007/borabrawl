"""Persistent Prestige 1 progression and trophy-event ranking."""

from collections import defaultdict
import time

from circuit_policy import read_json, save_json
from circuit_rules import EVENTS
from gameplay_review import result_matches, won


PRESTIGE_TROPHIES = 1_000
PRESTIGE_STRATEGY = "personal-v2"


def _match_seconds(row):
    start, end, battle = (row.get(key) for key in ("started_at", "completed_at", "seconds"))
    if type(start) in (float, int) and type(end) in (float, int) and 10 <= end - start <= 600:
        return end - start
    if type(battle) in (float, int) and 5 <= battle <= 350:
        return battle + 20
    return None


def underperforming_trophy_events(history, brawler, *, now=None):
    """Flag recent losing runs even if the trophy receipt was unreadable."""
    now = time.time() if now is None else now
    recent = defaultdict(list)
    seen = set()
    for row in reversed(history):
        mode, result, attempt, stamp = (row.get(k) for k in ("mode", "result", "attempt_id", "completed_at"))
        if (row.get("brawler") != brawler or row.get("source") != "device" or row.get("profile") == "collab"
                or row.get("confirmed") is not True or row.get("started") is False
                or not attempt or attempt in seen or not result_matches(mode, result)
                or type(stamp) not in (int, float) or not 0 <= now - stamp <= 3600
                or len(recent[mode]) >= 24):
            continue
        seen.add(attempt)
        recent[mode].append(result in {"defeat", "3rd", "4th"})
    return {mode for mode, losses in recent.items()
            if (len(losses) >= 4 and all(losses[:4])) or sum(losses[:6]) >= 5
            or (len(losses) >= 12 and sum(losses) * 4 >= len(losses) * 3)}


def trophy_events(history, brawler, trophies, modes, *, deprioritized=None):
    """Rank available events by net trophies per hour, with a prior for sparse brawlers."""
    modes = tuple(modes)
    own, pool = defaultdict(list), defaultdict(list)
    known = set()
    for row in reversed(history):
        mode, attempt, delta = (row.get(key) for key in ("mode", "attempt_id", "trophy_delta"))
        if (mode not in modes or not attempt or attempt in known or row.get("confirmed") is not True
                or row.get("trophies_observed") is not True or type(delta) is not int
                or row.get("source") != "device" or row.get("started") is False or row.get("profile") == "collab"
                or not -30 <= delta <= 100 or (seconds := _match_seconds(row)) is None):
            continue
        known.add(attempt)
        if row.get("brawler") == brawler:
            if len(own[mode]) >= 24:
                continue
            start = row.get("verified_start")
            if type(start) is not int:
                start = row.get("started_trophies")
            weight = 1. if type(start) is not int or abs(start - trophies) <= 250 else .35
            own[mode].append((delta, seconds, weight))
        elif len(pool[mode]) < 36:
            pool[mode].append((delta, seconds))

    def rate(mode):
        other = pool[mode]
        prior = 3 / len(other) if other else 0
        balance = prior * sum(delta for delta, _ in other)
        elapsed = prior * sum(seconds for _, seconds in other)
        for delta, seconds, weight in own[mode]:
            balance += delta * weight
            elapsed += seconds * weight
        return 3600 * balance / elapsed if elapsed else 0.

    rates = {mode: rate(mode) for mode in modes}
    if deprioritized is None:
        deprioritized = underperforming_trophy_events(history, brawler)
    ranked = sorted(modes, key=lambda mode: (mode not in deprioritized, rates[mode], brawler in EVENTS[mode].brawlers),
                    reverse=True)
    return ranked, {mode: round(value, 1) for mode, value in rates.items()}


class PrestigeCampaign:
    def __init__(self, path):
        self.path = path
        self.saved = read_json(path, {})
        self.player = None
        self.state = {}

    def bind(self, player, roster, history):
        self.player = player.casefold().strip()
        if not self.player:
            raise ValueError("Confirme a conta do Samsung para iniciar o Prestígio.")
        accounts = self.saved.setdefault("accounts", {})
        self.state = accounts.setdefault(self.player, {"order": [], "brawlers": {}})
        previous = [name for name in self.state["order"] if name in roster]
        samples = {}
        for row in reversed(history):
            name, value = row.get("brawler"), row.get("trophies")
            if (name in roster and name not in samples and row.get("confirmed") is True
                    and row.get("trophies_observed") is True and type(value) is int and value >= 0):
                samples[name] = value
        self.state["order"] = previous + sorted(set(roster) - set(previous), key=lambda name: (-samples.get(name, 0), name))
        for row in history:
            if row.get("profile") == "prestige" and row.get("prestige_account") == self.player:
                self.result(row, row.get("prestige_trophies_seen"))
        self._save()

    def _save(self):
        save_json(self.path, self.saved)

    def progress(self, name):
        return self.state.get("brawlers", {}).get(name, {})

    def next_brawler(self):
        return next((name for name in self.state.get("order", ()) if self.progress(name).get("level", 0) < 1), None)

    def summary(self):
        order = self.state.get("order", ())
        active = self.next_brawler()
        return {"done": sum(self.progress(name).get("level", 0) >= 1 for name in order), "total": len(order),
                "brawler": active, "trophies": self.progress(active).get("trophies"), "target": PRESTIGE_TROPHIES}

    def observe(self, name, total=None, level=None, *, completed_at=None, promotion=None):
        if not self.state or name not in self.state["order"]:
            return
        brawler = self.state["brawlers"].setdefault(name, {})
        before = dict(brawler)
        if type(completed_at) in (int, float):
            brawler["last_match_at"] = completed_at
        if promotion is not None:
            brawler["promotion"] = promotion
        if type(total) is int and 0 <= total <= 5000:
            brawler["trophies"] = total
            if (pending := brawler.get("promotion")) and total <= 40:
                brawler.update(level=1, proof={"match": pending, "source": "trophy-reset"})
                brawler.pop("promotion", None)
        if type(level) is int and level >= 1:
            brawler.update(level=level, proof={"source": "brawler-card"})
            brawler.pop("promotion", None)
        if brawler != before:
            self._save()

    def result(self, entry, observed_total):
        name, start, finished = (entry.get(key) for key in ("brawler", "verified_start", "completed_at"))
        if (name not in self.state["order"] or self.progress(name).get("level", 0) >= 1
                or entry.get("confirmed") is not True or entry.get("source") != "device"
                or type(finished) not in (int, float) or not finished > self.progress(name).get("last_match_at", 0)):
            return
        promotion = None
        if type(start) is not int:
            start = entry.get("prestige_trophies_before")
        trophy_delta = entry.get("trophy_delta")
        crossed_with_reset = (type(start) is int and start >= PRESTIGE_TROPHIES - 40
                              and entry.get("trophies_observed") is True and type(trophy_delta) is int
                              and start + trophy_delta >= PRESTIGE_TROPHIES
                              and type(observed_total) is int and 0 <= observed_total <= 40)
        if ((type(start) is int and start >= PRESTIGE_TROPHIES or crossed_with_reset)
                and won(entry.get("mode"), entry.get("result"))):
            promotion = entry.get("attempt_id")
        self.observe(name, valid_prestige_total(entry, observed_total), completed_at=finished, promotion=promotion)


class PrestigeRanking:
    """Rank trophy events from one account and one brawler's evidence."""

    def __init__(self, history, account, brawler, trophies, modes, *, maps=None, now=None):
        from circuit_audit import reconciled_matches
        from phone_skins import label_key
        from utils import normalize_brawler_name

        self.brawler = brawler
        self.modes = tuple(modes)
        self.now = time.time() if now is None else now
        self.maps = maps or {}
        self.band = trophies // 250 if type(trophies) is int else None
        own = [r for r in history if (r.get("prestige_account") or r.get("trophy_account")) == account
               and normalize_brawler_name(r.get("brawler") or "") == brawler
               and (r.get("profile") == "prestige" or r.get("trophy_adjusts") or r.get("reconciles_attempt"))
               and not r.get("trial") and (r.get("mode_training") or {}).get("stage") != "trial"]
        self.attempts = reconciled_matches(own)
        self.rows = [r for r in self.attempts if r["confirmed"]]
        changes = sorted(row["prestige_navigation"]["event_seconds"] for row in own[-160:]
                         if (row.get("prestige_navigation") or {}).get("route") == "event_switch"
                         and type(row["prestige_navigation"].get("event_seconds")) in (int, float)
                         and 0 <= row["prestige_navigation"]["event_seconds"] <= 90)
        self.switch_seconds = changes[len(changes) // 2] if changes else 0
        self.queue_cost = defaultdict(float)
        seen_failures = set()
        for row in own:
            mode, attempt, stamp = (row.get(k) for k in ("mode", "attempt_id", "completed_at"))
            seconds = row.get("prestige_cycle_seconds")
            if (row.get("started") is False and attempt and attempt not in seen_failures
                    and type(stamp) in (int, float) and 0 <= self.now - stamp <= 86400
                    and type(seconds) in (int, float) and 0 < seconds <= 90):
                seen_failures.add(attempt)
                self.queue_cost[mode] += seconds * self._weight(row)
        self.details = {}
        self.bad = set()
        for mode in modes:
            rows = [r for r in self.rows if r["mode"] == mode and self._weight(r) > 0][-40:]
            map_hint = self.maps.get(mode, {})
            map_id, map_name = map_hint.get("id"), label_key(map_hint.get("map") or "")
            local = [r for r in rows if self._same_band(r) and (
                r.get("map_id") == map_id if map_id and r.get("map_id") else
                bool(map_name and label_key(r.get("map")) == map_name))]
            map_samples = sum(type(r.get("observed_delta")) is int for r in local)
            if map_samples >= 8:
                rows = local
            recent = [r for r in rows if 0 <= self.now - r["completed_at"] <= 3600][-24:]
            if self._losing(recent):
                self.bad.add(mode)
            self.details[mode] = {**self._rate(rows, self.queue_cost[mode]), "map_samples": map_samples}

    def _same_band(self, row):
        start = row.get("verified_start")
        return self.band is not None and type(start) is int and start // 250 == self.band

    def _weight(self, row):
        age = self.now - row["completed_at"]
        if not 0 <= age <= 7 * 86400:
            return 0
        start = row.get("verified_start")
        if self.band is not None and type(start) is int and abs(start // 250 - self.band) > 1:
            return 0
        return (1 if self._same_band(row) else .35) * 2 ** (-age / (48 * 3600))

    @staticmethod
    def _losing(rows):
        from math import ceil

        def adverse(row):
            delta = row.get("observed_delta")
            return delta < 0 if type(delta) is int else row["result"] in {"defeat", "3rd", "4th"}

        for window, minimum, losses in ((4, 4, 4), (6, 6, 5), (24, 12, None)):
            sample = rows[-window:]
            if len(sample) < minimum:
                continue
            actual = [r["observed_delta"] for r in sample if type(r.get("observed_delta")) is int]
            if len(actual) >= ceil(.8 * len(sample)) and sum(actual) > 0:
                continue
            if sum(map(adverse, sample)) >= (losses if losses is not None else ceil(.75 * len(sample))):
                return True
        return False

    def _rate(self, rows, failed_seconds):
        from statistics import median

        payouts = defaultdict(list)
        for row in rows:
            if self._same_band(row) and type(row.get("observed_delta")) is int:
                payouts[row["result"]].append(row["observed_delta"])
        balance = elapsed = observed_elapsed = observed_balance = 0
        verified = comparable = 0
        sessions = set()
        for row in rows:
            seconds = row.get("prestige_cycle_seconds") or _match_seconds(row)
            if type(seconds) not in (int, float) or not 5 <= seconds <= 600:
                continue
            weight = self._weight(row)
            delta = row.get("observed_delta")
            if type(delta) is int and -100 <= delta <= 100:
                verified += 1
                comparable += self._same_band(row)
                if self._same_band(row):
                    sessions.add(row.get("session") or int(row.get("completed_at", 0)) // 3600)
                observed_elapsed += seconds
                observed_balance += delta
            elif type(delta) is int:
                continue
            elif self._same_band(row) and len(payouts[row["result"]]) >= 3:
                delta = median(payouts[row["result"]])
            else:
                continue
            elapsed += weight * seconds
            balance += weight * delta
        return {
            "rate": round(3600 * balance / (elapsed + failed_seconds), 1) if elapsed else None,
            "observed_balance": observed_balance if verified else None, "verified": verified, "matches": len(rows),
            "observed_rate": round(3600 * observed_balance / observed_elapsed, 1) if observed_elapsed else None,
            "sessions": len(sessions),
            "cycle_seconds": round(observed_elapsed / verified, 1) if verified else None,
            "established": comparable >= 12 and len(sessions) >= 2 and verified >= .6 * len(rows),
        }

    def order(self, current=None, *, explore=False, blocked=()):
        def priority(mode):
            sample = self.details[mode]
            rate = sample["rate"]
            # A bad run lowers a positive projection below other profitable modes.
            # It should never favor a mode with an established negative return.
            if rate is not None and rate > 0:
                tier = 1 if mode in self.bad else 3 if sample["established"] else 2
            else:
                tier = 0
            return (mode not in blocked, tier, mode not in self.bad, rate is not None,
                    rate if rate is not None else 0, self.brawler in EVENTS[mode].brawlers, mode == current)

        modes = sorted(self.modes, key=priority, reverse=True)
        if not modes:
            return modes, None
        leader = modes[0]
        if (current in modes and current not in blocked and leader != current
                and (current not in self.bad) == (leader not in self.bad)):
            best = self.details[leader]
            current_rate = self.details[current]["rate"]
            horizon = 3 * (best.get("cycle_seconds") or 120)
            adjusted = best["rate"] * horizon / (horizon + self.switch_seconds) if best["rate"] is not None else None
            if current_rate is not None and (best["rate"] is None
                    or (current_rate >= 0 and best["verified"] < 8)
                    or adjusted - current_rate < max(10, .15 * abs(current_rate))):
                modes.remove(current)
                modes.insert(0, current)
        available = [mode for mode in modes if mode not in blocked]
        if available and all(mode in self.bad for mode in available):
            return sorted(modes, key=lambda m: (m not in blocked, *priority(m)[3:]), reverse=True), None
        recent = self.attempts[-7:]
        if explore and len(recent) == 7 and all(r["confirmed"] and r.get("prestige_choice") != "test" for r in recent):
            probe = next((m for m in modes if m != modes[0] and m not in self.bad and
                          m not in blocked and (self.details[m]["rate"] is None or self.details[m]["rate"] >= 0)
                          and (not self.details[m]["established"] or
                          m in self.maps and self.details[m]["map_samples"] < 8)), None)
            if probe:
                modes.remove(probe)
                modes.insert(0, probe)
                return modes, probe
        return modes, None


def valid_prestige_total(entry, total):
    if type(total) is not int or not 0 <= total <= 5000:
        return None
    before = entry.get("verified_start")
    if type(before) is not int:
        before = entry.get("prestige_trophies_before")
    if type(before) is not int or abs(before - total) <= 100:
        return total
    delta = entry.get("trophy_delta")
    promotion = (before >= PRESTIGE_TROPHIES - 40 and total <= 40 and won(entry["mode"], entry["result"])
                 and (before >= PRESTIGE_TROPHIES or entry.get("trophies_observed") is True
                      and type(delta) is int and before + delta >= PRESTIGE_TROPHIES))
    return total if promotion else None


def lobby_trophy_receipt(row, total):
    start = row.get("verified_start")
    if type(total) is not int or type(start) is not int or not row.get("confirmed"):
        return None
    delta = total - start
    result = row["result"]
    if not -30 <= delta <= 100 or (result in {"victory", "1st"} and delta < 0) or (result == "defeat" and delta > 0):
        return None
    return delta


def prestige_api_repairs(history, account, receipts, *, now):
    from phone_skins import label_key

    attempts = {}
    for row in history:
        start, end = row.get("started_at"), row.get("completed_at")
        if (row.get("profile") == "prestige" and row.get("prestige_account") == account and row.get("source") == "device"
                and row.get("started") is True and row.get("attempt_id")
                and type(start) in (int, float) and type(end) in (int, float)
                and 0 <= now - end <= 3600 and 0 < end - start <= 300):
            attempts[row["attempt_id"]] = row

    by_attempt = defaultdict(list)
    for receipt in receipts:
        candidates = []
        for attempt, row in attempts.items():
            if (receipt["mode"], receipt["brawler"]) != (row["mode"], row["brawler"]):
                continue
            if not row["started_at"] - 3 <= receipt["time"] <= row["completed_at"] + 3:
                continue
            if row.get("map_id") and receipt.get("id"):
                if row["map_id"] != receipt["id"]:
                    continue
            elif row.get("map") and receipt.get("map") and label_key(row["map"]) != label_key(receipt["map"]):
                continue
            candidates.append(attempt)
        if len(candidates) == 1 and receipt not in by_attempt[candidates[0]]:
            by_attempt[candidates[0]].append(receipt)

    paired = [(attempts[key], group[0]) for key, group in by_attempt.items() if len(group) == 1]
    anchors = sum(row.get("confirmed") is True and row.get("result") == receipt["result"] for row, receipt in paired)
    if anchors < 2:
        return []
    used = {(r.get("official_key"), r.get("reconciles_attempt") or r.get("trophy_adjusts"))
            for r in history if r.get("official_key")}
    reconciled = {r.get("reconciles_attempt") for r in history if r.get("reconciles_attempt")}
    adjusted = {r.get("trophy_adjusts") for r in history if r.get("trophy_adjusts")}
    repairs = []
    for row, receipt in paired:
        attempt = row["attempt_id"]
        key = f'{receipt["time"]}:{receipt.get("id")}:{receipt["mode"]}:{receipt["brawler"]}'
        if (any(k == key and other != attempt for k, other in used)
                or (row.get("confirmed") is True and row.get("result") != receipt["result"])):
            continue
        common = {"mode": row["mode"], "brawler": row["brawler"], "source": "device",
                  "prestige_account": account, "official_key": key, "completed_at": now}
        if row.get("confirmed") is not True and attempt not in reconciled:
            repairs.append({**common, "reconciles_attempt": attempt, "confirmed": True, "result": receipt["result"]})
        if row.get("trophies_observed") is not True and attempt not in adjusted and type(receipt.get("delta")) is int:
            repairs.append({**common, "trophy_adjusts": attempt, "trophy_delta": receipt["delta"]})
    return repairs
