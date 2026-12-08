"""Resumable Samsung crossover for the shared combat changes."""

from collections import Counter, defaultdict
import fcntl
from statistics import median
import time

from brawl_ball_catalog import load_catalog
from circuit_audit import match_context
from circuit_episodes import episode_motion, episode_wall_lines
from circuit_field import _compare_objective, _metrics, _paired, _paired_change
from circuit_policy import read_json, revision, save_json
from circuit_rules import BALL, EVENTS, HEIST, TRIO, ZONE
from combat_adaptation import BURST_FEATURE, COMBAT_FEATURES, RELEASE_AIM, ROUTE_SURVIVAL
from phone_skins import label_key, skin_cache


STUDY = "combat_study.json"
REPORT = "combat_study_report.json"
ACTIVE = "combat_features.json"
ASSIGNMENTS = ("reference", "candidate")
PAIR_GOAL = 2
MAX_EXTRA_PAIRS = 2
SURVIVAL_PAIR_GOAL = 4
CONTROL_PAIR_GOAL = 4
CONTROL_PAIR_LIMIT = 8
CONTROL_SLOTS = ("brawl-ball/darryl", "showdown-trio/shelly", "knockout/najia", "gem-grab/8bit")


def enabled_features(state, slot):
    values = read_json(state / ACTIVE, {}).get(f"{slot.mode}/{slot.brawler}", ())
    return tuple(feature for feature in COMBAT_FEATURES if feature in values)


def _arm(row):
    return (row.get("trial") or {}).get("group")


def _qualified(row):
    diag = row.get("combat_diagnostics") or {}
    power = (row.get("loadout") or {}).get("power")
    return (row.get("confirmed") is True and row.get("started") is True and row.get("trophies_observed") is True
            and type(row.get("trophy_delta")) is int
            and bool(row.get("map_id") or row.get("map_verified") and row.get("map"))
            and match_context(row, field=True) is not None
            and type(power) is int and 1 <= power <= 11
            and diag.get("schema") == 1 and diag.get("active_ms", 0) >= 5_000
            and type(diag.get("capture_fps")) in {float, int})


def _known_deaths(row):
    deaths = (row.get("statistics") or {}).get("deaths")
    return row.get("statistics_confirmed") is True and type(deaths) is int and deaths >= 0


def _arm_metrics(rows, mode, death_rows, movement, *, normal=False):
    diagnostics = [row["combat_diagnostics"] for row in rows]
    shots_key = "normal_shots" if normal else "shots"
    outcomes = Counter()
    for item in diagnostics:
        outcomes.update(item.get(shots_key, {}))
    classified = sum(outcomes[key] for key in ("hit", "miss", "wall"))
    total = sum(outcomes.values())
    lines = Counter()
    if normal:
        for row in rows:
            evidence = row.get("combat_wall_lines")
            if evidence is None:
                lines["unknown"] += sum(row["combat_diagnostics"].get("normal_shots", {}).values())
            else:
                lines.update(evidence)
    checked_lines = lines["clear"] + lines["blocked"]
    all_lines = sum(lines.values())
    active = sum(item["active_ms"] for item in diagnostics)
    deaths = sum(row["statistics"]["deaths"] for row in death_rows)
    death_time = sum(round(row["seconds"] * 1000) if type(row.get("seconds")) in {int, float} and row["seconds"] > 0
                     else row["combat_diagnostics"]["active_ms"] for row in death_rows)
    opportunities = sum(item.get("opportunities", 0) for item in diagnostics)
    command_ms = sum(item["command_ms"] for item in movement)
    stalled_ms = sum(item["stalled_ms"] for item in movement)
    return {**_metrics([{**row, "observed_delta": row["trophy_delta"]} for row in rows], mode),
            "active_ms": active, "deaths_checked": deaths, "death_samples": len(death_rows), "shots": dict(outcomes),
            "classified": classified, "classifiable": classified / total if total else None,
            "accuracy": outcomes["hit"] / classified if classified else None,
            "wall_rate": outcomes["wall"] / total if total else None,
            "wall_lines": dict(lines), "wall_line_samples": checked_lines,
            "wall_line_coverage": checked_lines / all_lines if all_lines else None,
            "wall_line_rate": lines["blocked"] / checked_lines if checked_lines else None,
            "wall_repeats": sum(item.get("repeated_normal_walls" if normal else "repeated_walls", 0) for item in diagnostics),
            "matches_without_offensive_shots": sum(not any(item.get(shots_key, {}).values()) for item in diagnostics),
            "stalled_share": stalled_ms / command_ms if command_ms else None,
            "stalled_ms": stalled_ms, "commanded_ms": command_ms,
            "deaths_per_minute": deaths * 60_000 / death_time if death_time else None,
            "reversals": sum(item["reversals"] for item in movement),
            "attacks_per_chance": total / opportunities if opportunities else None,
            "fps": median(item["capture_fps"] for item in diagnostics) if diagnostics else None}


def _lower(before, after, scale):
    return before is not None and after is not None and after <= before * scale


def _comparable(left, right, samples, coverage):
    return (left[samples] >= 30 and right[samples] >= 30 and min(left[coverage], right[coverage]) >= .5
            and abs(left[coverage] - right[coverage]) <= .10)


def _wall_line_reduction(left, right):
    sampled = all(arm["wall_line_samples"] >= 30 and arm["wall_line_coverage"] >= .5 for arm in (left, right))
    if not sampled:
        return False, False
    baseline, candidate = left["wall_lines"], right["wall_lines"]
    # Even the most favorable reading for the reference and the least favorable for the candidate must show a gain.
    before = baseline.get("blocked", 0) / sum(baseline.values())
    after = (candidate.get("blocked", 0) + candidate.get("unknown", 0)) / sum(candidate.values())
    return True, _lower(before, after, .5) and _lower(left["wall_rate"], right["wall_rate"], 1)


def _observed_motion(row):
    motion = row.get("combat_movement") or {}
    return (motion.get("schema") == 1 and motion["command_ms"] >= 2_000
            and motion["observed_ms"] >= .60 * row["combat_diagnostics"]["active_ms"])


def _assessment(pairs, mode, *, normal=False):
    before, after = zip(*pairs) if pairs else ((), ())
    complete = [pair for pair in pairs if all(_known_deaths(row) for row in pair)]
    deaths_before, deaths_after = zip(*complete) if complete else ((), ())
    observed_motion = [tuple(row["combat_movement"] for row in pair) for pair in pairs if all(map(_observed_motion, pair))]
    motion_before, motion_after = zip(*observed_motion) if observed_motion else ((), ())
    left = _arm_metrics(before, mode, deaths_before, motion_before, normal=normal)
    right = _arm_metrics(after, mode, deaths_after, motion_after, normal=normal)
    receipt = [(dict(a, observed_delta=a["trophy_delta"]), dict(b, observed_delta=b["trophy_delta"])) for a, b in pairs]
    observed_objective = _compare_objective(pairs, mode, len(pairs)) if pairs else None
    comparable = _comparable(left, right, "classified", "classifiable")
    wall_comparable, fewer_blocked_lines = _wall_line_reduction(left, right) if normal else (False, False)
    gates = {
        "aim": comparable and right["accuracy"] >= min(1, left["accuracy"] + .05),
        "walls": not right["wall_repeats"] and (fewer_blocked_lines or
                  comparable and _lower(left["wall_rate"], right["wall_rate"], .5)),
        "survival": _lower(left["deaths_per_minute"], right["deaths_per_minute"], .8),
        "movement": len(observed_motion) == len(pairs) and _lower(left["stalled_share"], right["stalled_share"], .7),
        "game": bool(pairs) and all(right[key] >= left[key] for key in ("wins", "qualified", "objective", "trophy_delta"))
                and (mode not in {ZONE, HEIST} or observed_objective is not None and observed_objective["coverage"] >= .9
                     and not observed_objective["regressed"]),
        "actions": (left["attacks_per_chance"] is not None and right["attacks_per_chance"] is not None
                    and right["attacks_per_chance"] >= left["attacks_per_chance"] * .9),
        "usb": bool(pairs) and right["fps"] >= .95 * left["fps"]
               and all(item["gesture_p95"] is not None for item in (left, right))
               and right["gesture_p95"] <= left["gesture_p95"] * 1.10
               and (left["gesture_p95"] > 300 or right["gesture_p95"] <= 300),
    }
    return {"baseline": left, "candidate": right, "gates": gates, "shot_sample": comparable, "wall_line_sample": wall_comparable,
            "paired_deaths": len(complete), "paired_movement": len(observed_motion),
            "objective": observed_objective, "delta": _paired_change(receipt, mode) if pairs else {}}


def _aim_timing(rows, kind):
    values = []
    for row in rows:
        entry = (((row.get("combat_timing") or {}).get("gestures") or {}).get(kind) or {}).get("ready_to_release_ms")
        if entry and type(entry.get("p95")) in (int, float) and type(entry.get("samples")) is int:
            values.append(entry)
    return {"samples": sum(row["samples"] for row in values),
            "median_p95_ms": median(row["p95"] for row in values) if values else None}


def _control_assessment(result, pairs, features, reference):
    left, right = result["baseline"], result["candidate"]
    before, after = zip(*pairs) if pairs else ((), ())
    difference = set(features) - set(reference)
    timing = {name: {"reference": _aim_timing(before, name), "candidate": _aim_timing(after, name)}
              for name in ("attack", "attack_distance")}
    comparable = [m for m in timing.values() if min(m[side]["samples"] for side in ASSIGNMENTS) >= 30]
    gates = result["gates"]
    gates["aim_latency"] = bool(comparable) and all(_lower(
        m["reference"]["median_p95_ms"], m["candidate"]["median_p95_ms"], .80) for m in comparable)
    gates["turns"] = bool(left["commanded_ms"] and right["commanded_ms"]
                           and right["reversals"] * left["commanded_ms"] <= left["reversals"] * right["commanded_ms"])
    gates["deaths_non_regression"] = result["paired_deaths"] >= CONTROL_PAIR_GOAL and _lower(
        left["deaths_per_minute"], right["deaths_per_minute"], 1)
    requirements = ["walls", "movement", "turns", "game", "actions", "usb", "deaths_non_regression"]
    if RELEASE_AIM in difference:
        requirements.extend(("aim", "aim_latency"))
    if ROUTE_SURVIVAL in difference:
        requirements.append("survival")
    survived = ROUTE_SURVIVAL not in difference or right["deaths_checked"] < left["deaths_checked"]
    result.update(aim_timing=timing, required_gates=requirements, passed=(len(pairs) >= CONTROL_PAIR_GOAL
                  and survived and all(gates[name] for name in requirements)),
                  regressed=(result["paired_deaths"] >= CONTROL_PAIR_GOAL
                             and right["deaths_checked"] >= left["deaths_checked"] + 3
                             and right["wins"] < left["wins"]))


class CombatStudy:
    def __init__(self, state, data, rows, *, engine, build, venue):
        self.state, self.data = state, data
        self.survival_only = data.get("focus") == "survival"
        self.control_focus = data.get("focus") == "control"
        self.targeted = self.survival_only or self.control_focus
        self.by_slot = defaultdict(list)
        self.previous_variants = defaultdict(list)
        self.smoke = {}
        report = read_json(state / REPORT, {})
        if report.get("id") != data["id"]:
            report = {}
        self.previous_motion = report.get("movement_evidence", {})
        self.previous_trophies = report.get("trophy_evidence", {})
        self.previous_wall_lines = report.get("wall_line_evidence", {})
        self.movement = {}
        self.trophies = {}
        self.wall_lines = {}
        self.wall_sensitive = set()
        if self.control_focus:
            catalog = load_catalog()
            for key in data["arena"]:
                name = key.split("/", 1)[1]
                forms = catalog.forms(catalog.get(name))
                if forms and all(form.attack.aim == "line" and not form.attack.pierces for form in forms):
                    self.wall_sensitive.add(name)
        seen = set()
        active = read_json(state / ACTIVE, {}) if self.control_focus else {}
        for row in rows:
            trial = row.get("trial") or {}
            attempt = row.get("attempt_id")
            if (self.control_focus and data.get("smoke_after") and not trial and attempt and row.get("confirmed") is True
                    and row.get("source") == "device" and row.get("engine") == engine and row.get("game_build") == build
                    and row.get("venue") == venue and row["completed_at"] >= data["smoke_after"]):
                key = f"{row['mode']}/{row['brawler']}"
                if tuple(row.get("combat_features") or ()) == tuple(active.get(key, ())):
                    self.smoke[key] = attempt
            if (attempt and attempt not in seen and row.get("source") == "device"
                    and trial.get("combat_study") == data["id"] and row.get("engine") == engine
                    and row.get("game_build") == build and row.get("venue") == venue):
                seen.add(attempt)
                key = row["mode"], row["brawler"]
                encoded = "/".join(key)
                if self.targeted and encoded not in data["arena"]:
                    continue
                profiles = data.get("reference_features", {}) if _arm(row) == "reference" else data.get("arena", {})
                if tuple(trial.get("features", ())) != tuple(profiles.get(encoded, ())):
                    self.previous_variants[key].append(row)
                else:
                    self.by_slot[key].append(self._complete_context(row))
        self.valid = {key: [row for row in values if _qualified(row)] for key, values in self.by_slot.items()}
        self.comparisons = {key: _paired([row for row in values if _arm(row) == "reference"],
                                        [row for row in values if _arm(row) == "candidate"])
                            for key, values in self.valid.items()}
        self.covered = self.completed = False
        self._last_report = None

    def _complete_context(self, record):
        row = dict(record)
        if row.get("confirmed") and (row.get("combat_diagnostics") or {}).get("schema") == 1:
            attempt = row["attempt_id"]
            movement = row.get("combat_movement") or self.previous_motion.get(attempt)
            lines = self.previous_wall_lines.get(attempt)
            audit_line = row["brawler"] in self.wall_sensitive and lines is None
            if movement is None or audit_line:
                episode = read_json(self.state / "episodes" / f"{attempt}.json", {})
                metadata = episode.get("metadata") or {}
                if metadata.get("attempt_id") == attempt and metadata.get("engine") == self.data["engine"]:
                    if movement is None:
                        movement = episode_motion(episode)
                    if audit_line:
                        lines = episode_wall_lines(episode)
            if movement is not None:
                row["combat_movement"] = self.movement[attempt] = movement
            if lines is not None and sum(lines.values()) == sum(row["combat_diagnostics"].get("normal_shots", {}).values()):
                row["combat_wall_lines"] = self.wall_lines[attempt] = lines
        if not row.get("map_id") and row.get("map"):
            row["map_id"] = skin_cache(self.state.parent / "brawler_skins.json").map_id(row["mode"], row["map"])
            if row.get("map_verified"):
                row["map"] = label_key(row["map"])
        if row.get("confirmed"):
            attempt = row["attempt_id"]
            checked = self.previous_trophies.get(attempt) or self._receipt_trophy_band(row)
            if checked is not None:
                self.trophies[attempt] = checked
                row["combat_trophy_band"] = checked["band"]
                if not row.get("trophies_observed") and type(checked.get("delta")) is int:
                    row.update(trophies_observed=True, trophy_delta=checked["delta"])
        return row

    def _receipt_trophy_band(self, row):
        stamp = str(round(row["completed_at"] * 1000))
        replay = self.state.parent.parent / "logs" / "gameplay_replays" / stamp
        image = replay / "trophy-receipt.jpg"
        if not image.is_file():
            return None
        try:
            saved = read_json(replay / "match.json", {})
            if saved.get("match", {}).get("attempt_id") != row["attempt_id"]:
                return None
            from phone_trophies import receipt_trophy_reading

            reading = receipt_trophy_reading(image, row["result"])
        except (OSError, ValueError):
            return None
        if reading is None or type(reading.total) is not int:
            return None
        delta = row.get("trophy_delta") if row.get("trophies_observed") else reading.delta
        if type(delta) is not int:
            return None
        total = reading.total
        low, high = sorted((max(0, total - delta), total))
        start = row.get("started_trophies")
        if low // 100 == high // 100:
            band = low // 100
        elif type(start) is int and start + delta == total:
            band = start // 100
        else:
            band = None
        return {"band": band, "result_total": total, "delta": delta, "receipt": stamp}

    @classmethod
    def load(cls, state, rows, *, engine, build, venue):
        data = read_json(state / STUDY, {})
        if data.get("enabled") is True and data.get("engine") == engine and data.get("id") and data.get("policy"):
            return cls(state, data, rows, engine=engine, build=build, venue=venue)
        return None

    def slot(self, options):
        now = time.time()
        report = self.report()
        arena_ready = self.data.get("arena", {})
        priority = BALL if self.targeted else TRIO
        choices = []
        for slot in options:
            key = slot.mode, slot.brawler
            encoded = "/".join(key)
            if encoded in self.data.get("skip", ()):
                continue
            values = self.valid.get(key, ())
            count = len(self.comparisons.get(key, ()))
            if self.targeted:
                result = report["slots"].get(encoded)
                limit = CONTROL_PAIR_LIMIT if self.control_focus else SURVIVAL_PAIR_GOAL + MAX_EXTRA_PAIRS
                if result is None or result["passed"] or result["regressed"] or count >= limit:
                    continue
            elif report["events"][slot.mode]["passed"] or count >= PAIR_GOAL + MAX_EXTRA_PAIRS:
                continue
            if not self.targeted and count >= PAIR_GOAL and (not self.covered or any(
                    len(self.comparisons.get((slot.mode, name), ())) < PAIR_GOAL for name in EVENTS[slot.mode].brawlers)):
                continue
            if not arena_ready.get(encoded) and any(_arm(row) == "reference" for row in values):
                continue
            recent = [row for row in self.by_slot.get(key, ()) if now - row["completed_at"] < 600]
            valid_ids = {row["attempt_id"] for row in values}
            if sum(row["attempt_id"] not in valid_ids for row in recent) >= 2:
                continue
            if recent and len(recent) >= 4 + count * 2:
                continue
            incomplete_pair = len(values) > count * 2
            choices.append((count, not incomplete_pair, slot.mode != priority, slot))
        return min(choices, key=lambda entry: entry[:3])[-1] if choices else None

    def smoke_slot(self, options):
        if self.control_focus and self.data.get("smoke_after"):
            return next((slot for slot in options if f"{slot.mode}/{slot.brawler}" not in self.smoke), None)
        return None

    def assignment(self, slot, event, trophies, power):
        key = slot.mode, slot.brawler
        encoded = "/".join(key)
        map_key = event.map_id or (label_key(event.map_name) if event.map_verified else None)
        valid = [row for row in self.valid.get(key, ()) if (row.get("map_id") or row.get("map")) == map_key and
                 row["loadout"]["power"] == power and type(trophies) is int
                 and match_context(row, field=True)[4] == trophies // 100]
        counts = Counter(_arm(row) for row in (valid or self.valid.get(key, ())))
        arena_features = self.data.get("arena", {}).get(encoded, ())
        if not arena_features:
            arm = "reference"
        elif counts["reference"] != counts["candidate"]:
            arm = min(ASSIGNMENTS, key=lambda name: counts[name])
        else:
            index = EVENTS[slot.mode].brawlers.index(slot.brawler)
            arm = ASSIGNMENTS[(index + len(self.comparisons.get(key, ()))) % 2]
        features = arena_features if arm == "candidate" else self.data.get("reference_features", {}).get(encoded, ())
        return {"combat_study": self.data["id"], "slot": encoded, "group": arm, "features": list(features)}

    def report(self):
        if self._last_report is not None:
            return self._last_report
        slots, events, passed_slots, regressed_slots = {}, {}, [], []
        for mode, spec in EVENTS.items():
            event_pairs, length = [], []
            for name in spec.brawlers:
                key = mode, name
                encoded = "/".join(key)
                if self.targeted and encoded not in self.data["arena"]:
                    continue
                pairs = self.comparisons.get(key, ())
                event_pairs.extend(pairs)
                length.append(len(pairs))
                rows = self.valid.get(key, ())
                valid_by_arm = Counter(_arm(row) for row in rows)
                slot_report = slots[encoded] = {
                    "paired": len(pairs), "valid": dict(valid_by_arm),
                    "attempts": len(self.by_slot.get(key, ())),
                    "inconclusive": len(self.by_slot.get(key, ())) - len(rows),
                    "previous_variants": [
                        {"attempt": row["attempt_id"], "features": row["trial"].get("features", []),
                         "result": row.get("result"), "confirmed": row.get("confirmed", False)}
                        for row in self.previous_variants.get(key, ())
                    ],
                    "available_candidate": bool(self.data.get("arena", {}).get(f"{mode}/{name}")),
                    "receipts": [{_arm(row): row["attempt_id"] for row in pair} for pair in pairs],
                    **_assessment(pairs, mode, normal=self.control_focus),
                }
                if self.control_focus:
                    _control_assessment(slot_report, pairs, self.data["arena"][encoded],
                                        self.data["reference_features"].get(encoded, ()))
                    if slot_report["passed"]:
                        passed_slots.append(encoded)
                    if slot_report["regressed"]:
                        regressed_slots.append(encoded)
                elif self.survival_only:
                    before, after = slot_report["baseline"], slot_report["candidate"]
                    intervention = ("burst_retreats" if self.data.get("candidate_feature") == BURST_FEATURE
                                    else "survival_interventions")
                    slot_report["active_candidate_matches"] = sum(
                        (candidate["combat_diagnostics"].get("adaptations") or {}).get(intervention, 0) > 0
                        for _, candidate in pairs)
                    enough_death_evidence = slot_report["paired_deaths"] >= SURVIVAL_PAIR_GOAL
                    slot_report["regressed"] = (enough_death_evidence
                                                and after["deaths_checked"] >= before["deaths_checked"] + 3
                                                and after["deaths_per_minute"] > before["deaths_per_minute"] * 1.15
                                                and after["wins"] < before["wins"])
                    slot_report["passed"] = (enough_death_evidence and slot_report["active_candidate_matches"] > 0
                                             and after["deaths_checked"] < before["deaths_checked"]
                                             and all(slot_report["gates"][gate] for gate in ("survival", "game", "actions", "usb")))
                    if slot_report["passed"]:
                        passed_slots.append(encoded)
                    if slot_report["regressed"]:
                        regressed_slots.append(encoded)
            if self.targeted:
                if length:
                    events[mode] = {"paired": sum(length), "coverage": sum(n >= 1 for n in length),
                                    "passed": False, **_assessment(event_pairs, mode, normal=self.control_focus)}
                continue
            assessment = _assessment(event_pairs, mode)
            no_pair_regressed = all(
                item["candidate"]["deaths_checked"] <= item["baseline"]["deaths_checked"]
                and item["paired_deaths"] >= PAIR_GOAL
                and item["candidate"]["wins"] >= item["baseline"]["wins"] - 1
                and item["candidate"]["wall_repeats"] == 0
                for name in spec.brawlers if (item := slots[f"{mode}/{name}"])["paired"] >= PAIR_GOAL
            )
            events[mode] = {"paired": sum(length), "coverage": sum(n >= 1 for n in length),
                            "passed": min(length) >= PAIR_GOAL and no_pair_regressed
                            and all(assessment["gates"].values()), **assessment}
        covered = sum(value["paired"] >= 1 for value in slots.values())
        self.covered = covered == len(slots)
        self.completed = (len(passed_slots) == len(slots) if self.targeted
                          else all(item["passed"] for item in events.values()))
        self._last_report = {
            "schema": 1, "id": self.data["id"], "engine": self.data["engine"],
            "policy": revision(self.data["policy"]), "covered": covered, "total": len(slots),
            "confirmed_matches": sum(sum(item["valid"].values()) for item in slots.values()),
            "paired": sum(item["paired"] for item in slots.values()), "done": self.completed,
            "paired_deaths": sum(item["paired_deaths"] for item in slots.values()),
            "paired_movement": sum(item["paired_movement"] for item in slots.values()),
            "movement_evidence": self.movement,
            "trophy_evidence": self.trophies,
            "passed_events": [mode for mode, item in events.items() if item["passed"]], "slots": slots, "events": events,
        }
        if self.survival_only:
            self._last_report.update(focus="survival", passed_slots=passed_slots, regressed_slots=regressed_slots,
                                     parent_study=self.data["parent_study"])
        elif self.control_focus:
            closed = all(key in self.data.get("skip", ()) or item["regressed"] or item["passed"]
                         or item["paired"] >= CONTROL_PAIR_LIMIT for key, item in slots.items())
            self._last_report.update(focus="control", passed_slots=passed_slots, regressed_slots=regressed_slots,
                                     pilot_closed=closed, smoke=self.smoke,
                                     wall_line_evidence=self.wall_lines,
                                     smoke_total=sum(len(spec.brawlers) for spec in EVENTS.values()))
        return self._last_report

    def save_report(self):
        report = self.report()
        path = self.state / REPORT
        if read_json(path, {}) != report:
            save_json(path, report)
        return report

    def activate_passed(self):
        report = self.report()
        modes = report["passed_events"]
        accepted = report.get("passed_slots", ()) if self.control_focus else ()
        if not modes and not accepted:
            return
        with (self.state / "combat_study.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = read_json(self.state / STUDY, {})
            if current.get("id") != self.data["id"] or current.get("enabled") is not True:
                return
            path = self.state / ACTIVE
            active = read_json(path, {})
            for key in accepted:
                if (key not in current.get("skip", ()) and current["arena"].get(key) == self.data["arena"].get(key)):
                    active[key] = current["arena"][key]
            for mode in modes:
                slots = tuple(f"{mode}/{name}" for name in EVENTS[mode].brawlers)
                if any(current["arena"].get(key) != self.data["arena"].get(key) for key in slots):
                    continue
                for key in slots:
                    if key in current["arena"] and key not in current.get("skip", ()):
                        active[key] = current["arena"][key]
            if active != read_json(path, {}):
                save_json(path, active)
            if accepted and report["pilot_closed"] and not current.get("smoke_after"):
                current["smoke_after"] = time.time()
                save_json(self.state / STUDY, current)


def rollback_slot(state, slot):
    with (state / "combat_study.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        enabled = read_json(state / ACTIVE, {})
        enabled.pop(slot, None)
        study = read_json(state / STUDY, {})
        if study:
            if study.get("focus") == "control" and (reference := study.get("reference_features", {}).get(slot)):
                enabled[slot] = reference
            study["skip"] = sorted({*study.get("skip", ()), slot})
            save_json(state / STUDY, study)
        save_json(state / ACTIVE, enabled)
