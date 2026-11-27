"""Schedule verified, consecutive matches and recover interrupted attempts."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

from brawl_ball_catalog import load_catalog
from gameplay_review import (
    BALL, CANDIDATE, QUALITY_CAMPAIGN, TRIO, VALIDATION_WINS, MatchSlot, read_records, validation_results,
)
from phone_secondary_attack import secondary_attack_timing
from utils import normalize_brawler_name, write_state_json


SHARED_RULES = ("brawl_ball_combat.py", "brawl_ball_control.py", "brawl_ball_vision.py", "phone_super.py", "play.py",
                "brawler_tactics.py")
MODE_RULES = {BALL: "brawl_ball.py", TRIO: "showdown_trio.py"}
APP = Path(__file__).parent
QUALITY_RULES = {BALL: ("phone_goals.py",), TRIO: ("stage_manager.py",)}
# These engine revisions add optional rules without changing the existing defaults.
# Each brawler's effective rules are included separately in the strategy version.
_SHARED_VERSION_ALIASES = {
    "a0e82fd62e30bc2e740136f6b6a4e904e3daa949c8ddba09b5c1366658f5ecf4":
        "630d366939c1890a57988ef39a7fd6bdea5cc85bbc20bcabab26aa5ce32d83f4",
    "caa2229e8fc8edc7923d581c1020e108c977bc8f54de8c68b724d4f495b74a7b":
        "630d366939c1890a57988ef39a7fd6bdea5cc85bbc20bcabab26aa5ce32d83f4",
    "f1bfa06ea8a976a0a37e8e6c9fa6f73c89d3e5713b283e8e16b096e9ec3df328":
        "630d366939c1890a57988ef39a7fd6bdea5cc85bbc20bcabab26aa5ce32d83f4",
    "7bfe1660e8a46cf6806855070de369bf27c1494e8e1a00fa4ac71582c50fd7cd":
        "630d366939c1890a57988ef39a7fd6bdea5cc85bbc20bcabab26aa5ce32d83f4",
    "a10a5e89808ceeddf089b86bac034c504fb751a1ef6f4d9f3dacc09c7e4800de":
        "630d366939c1890a57988ef39a7fd6bdea5cc85bbc20bcabab26aa5ce32d83f4",
    "ca6382d9fa1f848e5eb81755cb5332ca05a29d27fb5587d84de9e84608ae3c47":
        "1e52e178c63d6c8616cfd0a545dcb05e444081c1b1bf7d8cd0ee06512d6d73d7",
    "ab1d8cc5840d610a6c5924b7ac33e113e01b97908923b1267c79ee33649bc1b3":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "35e80d93e296a82ce90c287ffbe8ceefb407827335176a16bc989d46d92fd9df":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "676c7866366a02ea79ac2728193ba63eed52d9a311e14073e07cd0672007983c":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "a490640ad64af893b32a162fbf432130c35d910fa731b0cc40b11f7a68ecbc75":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "77354179ffbc92c82fe23c0e9d59dc5a57d5471ff3fa84f29a2bd9b09de1e172":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "bc6f5b26c966721016810f41910718d23190f29ba802df2fed94c039ba70de55":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
    "88e172a58b2e1c05b28cf12a864471023c6c0cbdd2a005e0dc0d7eef18f35b6d":
        "7ee06727b35be5251e5dd2ab35ff9f3c03753ddc925a15d63a80c8a7fae36177",
}
_MODE_VERSION_ALIASES = {
    "34d64d2957794eaca083c0598758d14e0adfadab679bdd426e608058d4a45856":
        "a1e7908ff17d9a31f665d553b9db87a70dbb7313de78d384a2f811dcc7aa8900",
    "7ddaeb71b1d4bd97eccfa6aa6be05fd13e070641c401fd66a140e36be07d8ec2":
        "a1e7908ff17d9a31f665d553b9db87a70dbb7313de78d384a2f811dcc7aa8900",
    "6c209b0e40b451d730a7f97e0ae8765ede9d3606263b6253c183b7b895a3d799":
        "a1e7908ff17d9a31f665d553b9db87a70dbb7313de78d384a2f811dcc7aa8900",
    "51d37852cfba3727ab3a1e5c13927c87886d7283bc18b96af75a4df11b763e34":
        "a1e7908ff17d9a31f665d553b9db87a70dbb7313de78d384a2f811dcc7aa8900",
}


@lru_cache(maxsize=1)
def _code_versions():
    catalog = hashlib.sha256()
    for path in SHARED_RULES:
        catalog.update((APP / path).read_bytes())
    version = catalog.hexdigest()
    modes = {mode: hashlib.sha256((APP / path).read_bytes()).hexdigest() for mode, path in MODE_RULES.items()}
    return (_SHARED_VERSION_ALIASES.get(version, version),
            {mode: _MODE_VERSION_ALIASES.get(digest, digest) for mode, digest in modes.items()})


@lru_cache(maxsize=1)
def _catalog_version():
    catalog = load_catalog()
    payload = {key: [asdict(form) for form in profiles] for key, profiles in catalog.variants.items()}
    # Only the brawler firing a chained attack uses this value in the decision policy.
    for profiles in payload.values():
        for form in profiles:
            if form["id"] == 16000013:
                form["attack"]["heal"] = 0
            for ability in (form["attack"], form["super"], (form["hypercharge"] or {}).get("super")):
                if ability is not None:
                    del ability["chain_reach"]
    return hashlib.sha256(json.dumps((catalog.version, payload), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def _secondary_input_version():
    source = (APP / "phone_secondary_attack.py").read_bytes() + (APP / "borabrawl_web/phone.py").read_bytes()
    return hashlib.sha256(source).hexdigest()


@lru_cache(maxsize=2)
def _quality_input_version(mode):
    files = ("phone_powers.py", "phone_trophies.py", *QUALITY_RULES[mode])
    return hashlib.sha256(b"".join((APP / path).read_bytes() for path in files)).hexdigest()


def strategy_versions(slots, game_build=None, *, quality=False):
    from brawler_tactics import tactics_for

    shared, modes = _code_versions()
    catalog = load_catalog()
    versions = {}
    for slot in slots:
        profile = catalog.get(slot.brawler)
        forms = catalog.forms(profile)
        tactics = [asdict(tactics_for(form, slot.mode)) for form in forms]
        for rules in tactics:
            for option in ("partial_cube_boxes", "light_cube_drops", "jump_from_crossfire", "keep_covered_advance"):
                if not rules[option]:
                    del rules[option]
        parts = (CANDIDATE, shared, _catalog_version(), modes[slot.mode], game_build, slot.brawler, tactics)
        chain_reaches = tuple(form.attack.chain_reach for form in forms)
        if any(chain_reaches):
            parts += ("chained-attack-v1", chain_reaches)
        if profile and profile.id == 16000013:
            parts += ("poco-healing-v2", tuple(form.attack.heal for form in forms))
        if secondary_attack_timing(slot.mode, slot.brawler):
            parts += (_secondary_input_version(),)
        if quality:
            parts += (QUALITY_CAMPAIGN, _quality_input_version(slot.mode))
        versions[slot] = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:20]
    return versions


def _progress(slots, results, active=None):
    pairs = []
    catalog = load_catalog()
    for slot in slots:
        report = results[slot]
        profile = catalog.get(slot.brawler)
        pairs.append({"brawler": slot.brawler, "name": profile.name if profile else slot.brawler, "mode": slot.mode,
                      "current": report["current"] if slot == active else 0, "best": report["best"],
                      "matches": report["matches"], "wins": report["wins"], "unknown": report["unknown"],
                      "confirmed_games": report["confirmed_games"], "confirmed_wins": report["confirmed_wins"],
                      "qualifying": report["qualifying"], "qualification_failures": report["qualification_failures"],
                      "proof": report["proof"],
                      "status": "complete" if report["best"] >= VALIDATION_WINS
                      else "active" if slot == active else "pending"})
    return {"completed": sum(pair["status"] == "complete" for pair in pairs),
            "total": len(pairs), "wins_required": VALIDATION_WINS, "pairs": pairs}


def saved_progress(history_path):
    history_path = Path(history_path)
    try:
        roster = json.loads((history_path.parent.parent / "data/validation_roster.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    slots = tuple(MatchSlot(name, mode) for mode in (BALL, TRIO) for name in roster["brawlers"])
    quality = roster.get("criteria") == QUALITY_CAMPAIGN
    versions = strategy_versions(slots, roster.get("game_build"), quality=quality)
    return _progress(slots, validation_results(read_records(history_path), slots, versions, quality=quality))


class ValidationCampaign:
    def __init__(self, review, names, *, game_build=None, quality=False, resume_charge=False):
        self.review = review
        self.path = review.path.with_name("validation_attempt.json")
        self.charge_path = review.path.with_name("validation_charge_progress.json")
        self.game_build = game_build
        self.quality = quality
        self.session = uuid4().hex
        self.cursor = {BALL: None, TRIO: None}
        self.active = None
        self.pending = None
        self.block_slot = None
        self.block_attempts = 0
        self.review_due = None
        self.loadout = None
        self.set_roster(names)
        self.last_mode = None
        for row in reversed(review.rows):
            if not (row.get("validation") and row.get("attempt_id") and row.get("strategy")):
                continue
            slot = MatchSlot(row["brawler"], row["mode"])
            if slot not in self.versions:
                continue
            if quality and (row.get("criteria") != QUALITY_CAMPAIGN or row.get("game_build") != self.game_build):
                continue
            if not quality and self.versions[slot] != row["strategy"]:
                continue
            if self.last_mode is None:
                self.last_mode = slot.mode
            if self.cursor[slot.mode] is None:
                self.cursor[slot.mode] = slot.brawler
            if all(self.cursor.values()):
                break
        interrupted = self.path.exists()
        self._recover_attempt()
        if quality and resume_charge and not interrupted:
            self._restore_charge_progress()
        self.charge_path.unlink(missing_ok=True)

    def set_roster(self, names):
        self.order = tuple(sorted({normalize_brawler_name(name) for name in names},
                                  key=lambda name: (name != "elprimo", name)))
        self.slots = tuple(MatchSlot(name, mode) for mode in (BALL, TRIO) for name in self.order)
        self.versions = strategy_versions(self.slots, self.game_build, quality=self.quality)
        self._refresh()

    def _refresh(self):
        self.results = validation_results(self.review.rows, self.slots, self.versions, quality=self.quality)
        for slot, report in self.results.items():
            if slot != self.active:
                report["current"] = 0

    def break_streak(self):
        self.active = None
        self.loadout = None
        self.session = uuid4().hex
        self._refresh()

    def choose(self, available_modes, *, excluded_names=()):
        if self.quality:
            pending = tuple(slot for slot in self.slots if self.results[slot]["best"] < VALIDATION_WINS)
            if not pending:
                return None
            mode = pending[0].mode
            if mode not in available_modes:
                return None
            eligible = {slot for slot in pending if slot.mode == mode and slot.brawler not in excluded_names}
            if self.active in eligible:
                return self.active
            if self.block_slot in eligible and self.block_attempts < 5:
                return self.block_slot
            start = self.cursor[mode]
            order = self.order
            if start in order:
                split = order.index(start) + 1
                order = order[split:] + order[:split]
            return next((slot for name in order if (slot := MatchSlot(name, mode)) in eligible), None)
        pending = {slot for slot in self.slots if self.results[slot]["best"] < VALIDATION_WINS
                   and slot.brawler not in excluded_names}
        if self.active in pending and self.active.mode in available_modes:
            return self.active
        # Give Fute-Brawl the first pass. Once its remaining slots have had
        # several attempts, alternate between modes whenever a block ends.
        ball_has_had_a_turn = all(self.results[slot]["best"] >= VALIDATION_WINS
                                 or self.results[slot]["matches"] >= 2 * VALIDATION_WINS
                                 for slot in self.slots if slot.mode == BALL)
        modes = (TRIO, BALL) if ball_has_had_a_turn and self.last_mode == BALL else (BALL, TRIO)
        for mode in modes:
            if mode not in available_modes:
                continue
            names = self.order
            if self.cursor[mode] in names:
                split = names.index(self.cursor[mode]) + 1
                names = names[split:] + names[:split]
            for name in names:
                slot = MatchSlot(name, mode)
                if slot in pending:
                    return slot
        return None

    def progress(self):
        return _progress(self.slots, self.results, self.active)

    def begin(self, slot, event, skin=None, loadout=None):
        if self.pending is not None:
            raise RuntimeError("A validação ainda tem uma partida sem resultado.")
        if self.active is not None and (self.active != slot or self.quality and self.loadout != loadout):
            self.break_streak()
        self.pending = {"attempt_id": uuid4().hex, "started_at": time.time(),
                        "brawler": slot.brawler, "mode": slot.mode, "map": event.map_name,
                        "map_id": event.map_id,
                        "validation_session": self.session, "strategy": self.versions[slot],
                        "revision": CANDIDATE, "policy": "candidate", "validation": True,
                        "game_build": self.game_build, "skin": skin}
        if self.quality:
            self.pending.update(criteria=QUALITY_CAMPAIGN, loadout=loadout)
        write_state_json(self.path, self.pending)

    def cancel(self):
        self.path.unlink(missing_ok=True)
        self.pending = None

    def settle(self, result):
        if self.pending is None:
            return None
        entry = {**result, **self.pending, "completed_at": time.time()}
        slot = MatchSlot(entry["brawler"], entry["mode"])
        if not any(row.get("attempt_id") == entry["attempt_id"] for row in self.review.rows):
            self.review.append(entry)
        self.cancel()
        self.active = slot
        self.loadout = entry.get("loadout")
        self.cursor[slot.mode] = slot.brawler
        self.last_mode = slot.mode
        self._refresh()
        report = self.results.get(slot)
        if not report or not 0 < report["current"] < VALIDATION_WINS:
            self.active = None
        if self.quality:
            self.block_attempts = self.block_attempts + 1 if self.block_slot == slot else 1
            self.block_slot = slot
            if self.active is None and report and report["best"] < VALIDATION_WINS and self.block_attempts >= 5:
                self.review_due = slot
            if report and report["best"] >= VALIDATION_WINS:
                self.block_slot, self.block_attempts = None, 0
        return entry

    def unknown(self, reason):
        return self.settle({"confirmed": False, "result": None, "reason": reason})

    def _recover_attempt(self):
        try:
            self.pending = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        if (not isinstance(self.pending, dict) or not self.pending.get("attempt_id")
                or self.pending.get("mode") not in {BALL, TRIO} or not self.pending.get("brawler")):
            raise ValueError("O registro da última tentativa não pôde ser recuperado.")
        self.unknown("A sessão foi interrompida antes de confirmar o resultado.")
        self.break_streak()

    def save_charge_progress(self):
        if not self.quality or not self.review.rows or self.pending is not None:
            return
        write_state_json(self.charge_path, {
            "game": self.game_build, "last": self.review.rows[-1].get("attempt_id"), "session": self.session,
            "active": asdict(self.active) if self.active else None,
            "block": asdict(self.block_slot) if self.block_slot else None, "attempts": self.block_attempts,
            "review_due": asdict(self.review_due) if self.review_due else None, "loadout": self.loadout,
        })

    def _restore_charge_progress(self):
        try:
            saved = json.loads(self.charge_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not self.review.rows:
            return
        last = self.review.rows[-1]
        slot = MatchSlot(last["brawler"], last["mode"])
        if (saved.get("game") != self.game_build or saved.get("last") != last.get("attempt_id")
                or last.get("strategy") != self.versions.get(slot)):
            return
        self.block_slot = slot if saved.get("block") == asdict(slot) else None
        self.block_attempts = int(saved.get("attempts", 0)) if self.block_slot else 0
        self.review_due = slot if saved.get("review_due") == asdict(slot) else None
        if saved.get("active") == asdict(slot) and saved.get("session") == last.get("validation_session"):
            self.session, self.active, self.loadout = saved["session"], slot, saved.get("loadout")
            self._refresh()
