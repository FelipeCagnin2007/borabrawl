"""Start verified Android matches and settle their place in the queue."""

from dataclasses import asdict, replace
import json
import math
import os
import time
from uuid import uuid4

from circuit_combat_study import enabled_features
from circuit_rules import CIRCUIT, EVENTS
from dashboard_queue import GameplaySchedule
from gameplay_review import BALL, CANDIDATE, MatchReview, MatchSlot, Rotation, queue_progress, result_matches, won
from prestige_mode import (
    PRESTIGE_STRATEGY, PRESTIGE_TROPHIES, PrestigeRanking, lobby_trophy_receipt, prestige_api_repairs, trophy_events,
    underperforming_trophy_events, valid_prestige_total,
)
import runtime_log
from trophy_observer import TrophyObserver
from usb_events import EventMenu, lobby_event, lobby_rotation_seconds
from utils import load_pyla_script, normalize_brawler_name, resolve_project_path, write_state_json
from validation_campaign import ValidationCampaign


class UsbRotation:
    mode_program = None
    mode_trial = None
    mode_coach = None
    last_decision = None
    collab = False
    circuit = False
    custom = False
    state = None
    prestige = None
    prestige_roster_refresh_seconds = 1800
    prestige_replays = 0
    max_prestige_replays = 3
    prestige_replay_result = None
    prestige_roster_check_at = 0.0
    prestige_adaptive = False
    prestige_cycle_at = None
    prestige_decision = None
    prestige_choice = None
    prestige_caption = None
    prestige_navigation = None

    def __init__(self, worker, runtime, queue):
        self.worker, self.runtime = worker, runtime
        self.controller = worker.window_controller
        self.stage = worker.Stage_manager
        self.validating = getattr(runtime, "validation", False) is True
        self.circuit = bool(getattr(runtime, "circuit_venue", None))
        self.state = getattr(runtime, "training_state", None)
        if self.state is not None:
            from mode_training import campaign

            self.mode_program = campaign(self.state)
        self.round = getattr(runtime, "training_round", None)
        self.prestige = getattr(runtime, "prestige", None)
        self.prestige_adaptive = self.prestige is not None and os.getenv("BORABRAWL_PRESTIGE_LEGACY") != "1"
        self.prestige_api = None
        self.prestige_api_checked = None
        if self.prestige_adaptive:
            from circuit_api import PrestigeApi

            self.prestige_api = PrestigeApi(self.prestige.path.with_name("prestige_api.json"))
            self.prestige_api.advance()
        self.prestige_roster_check_at = time.monotonic() + self.prestige_roster_refresh_seconds
        self.review = MatchReview(resolve_project_path("logs/gameplay_matches.jsonl"))
        modes = EVENTS if self.circuit or self.prestige is not None or self.collab else None
        plan = getattr(runtime, "gameplay_plan", None)
        self.schedule = (GameplaySchedule(plan, self.review.rows) if plan is not None else
                         Rotation((normalize_brawler_name(row["brawler"]) for row in queue), runtime.preferred_mode,
                                  fixed=not self.validating, modes=modes))
        self.custom = plan is not None
        self.stage.queue_order = {name: index for index, name in enumerate(self.schedule.order)}
        self.stage.queue_persistent = self.prestige is None and not self.collab
        self.stage.post_match_action = "lobby"
        self.stage.managed_result_exit = True
        self.stage.fast_prestige_receipt = self.prestige_adaptive
        self.stage.states["lobby"] = self.launch_next
        for screen in ("star_drop_regular", "star_drop_angelic", "star_drop_demonic", "star_drop_starr_nova"):
            if screen in self.stage.states:
                self.stage.states[screen] = self.stage.handle_star_drop
        self.event_menu = EventMenu(self.controller, self.interrupted, learning=getattr(runtime, "lobby_learning", None))
        self.campaign = (ValidationCampaign(self.review, self.schedule.order, game_build=self.controller.game_build,
                                            quality=True, resume_charge=runtime.resume_charge)
                         if self.validating and not self.circuit else None)
        if self.circuit:
            from circuit_api import CircuitApi
            from circuit_campaign import CircuitCampaign

            self.circuit_api = CircuitApi(runtime.circuit_state / "official_api.json")
            self.campaign = CircuitCampaign(self.review, game_build=self.controller.game_build,
                                            venue=runtime.circuit_venue, policy_path=runtime.circuit_state / "policy.json",
                                            training_round=self.round)
            self.campaign.set_roster(self.schedule.order)
        self.queue_attempt_path = self.review.path.with_name("collab_attempt.json" if self.collab else "queue_attempt.json")
        self.queue_attempt = None
        if not self.campaign and self.queue_attempt_path.exists():
            self.queue_attempt = json.loads(self.queue_attempt_path.read_text(encoding="utf-8"))
            self._record_unconfirmed("A sessão foi interrompida antes do resultado da fila.")
        self.scripts = {mode: load_pyla_script("team_showdown.pyla" if mode == "showdown-trio" else "default.pyla")
                        for mode in self.schedule.modes}
        self.policy = "candidate"
        self.event = None
        self.launch_at = 0
        self.match_started_at = None
        self.inactive_during_match = False
        self.try_after = 0
        self.mode_retry = {}
        self.study_maps = {}
        self.brawler_retry = {}
        self.goal_retry = {}
        self.manual_epoch = 0
        self.unmatched_result = None
        self.result_frame = None
        self.result_image = None
        self.result_recognized_at = None
        self.last_result_at = None
        self.replayed = False
        self.lobby_trophies = None
        self.next_reaction_report = 0.0
        if self.campaign:
            self.publish(validation=self.campaign.progress())

    @property
    def in_flight(self):
        return self.schedule.in_flight

    def interrupted(self):
        return self.runtime.should_pause() or self.runtime.should_stop() or self.runtime.finishing_for_battery

    def publish(self, **fields):
        self.runtime.gameplay = {**self.runtime.gameplay, **fields}

    def observe_combat(self, adaptive, frame):
        if self.in_flight is None or adaptive.last_phone_frame is not frame:
            return
        decision = getattr(adaptive, "tactical_snapshot", None)
        if decision is not None and decision is not self.last_decision:
            self.last_decision = decision
            self.publish(decision=decision)
        if getattr(self.runtime, "game_state", None) == "match" and (shorts := getattr(self.runtime, "shorts_match", None)) is not None:
            shorts.observe(adaptive, frame.timestamp)
        if (self.circuit or self.custom or self.prestige is not None or self.collab) and frame.timestamp >= self.next_reaction_report:
            ages = sorted(adaptive.input_ages[-50:])
            self.next_reaction_report = frame.timestamp + 2
            if len(ages) >= 8:
                self.publish(reaction_live={"p95": ages[math.ceil(len(ages) * .95) - 1], "samples": len(ages)})
        if self.match_started_at is None:
            self.match_started_at = time.monotonic()
            if self.circuit:
                self.campaign.started()
            elif self.queue_attempt and (self.state is not None or self.prestige is not None or self.collab):
                self.queue_attempt["started"] = True
                write_state_json(self.queue_attempt_path, self.queue_attempt)
        if self.validating and adaptive.shot_at >= frame.timestamp:
            adaptive._example("attack", frame)

    def observe_play(self):
        self.runtime.confirm_game_connection()
        if self.in_flight is not None and not self.replayed and self.match_started_at is None:
            self.match_started_at = time.monotonic()
            if self.circuit:
                self.campaign.started()

    def _verify_brawler(self, row, slot):
        self.lobby_trophies = None
        name = slot.brawler
        active = self.worker.active_lobby_brawler
        new_selection = (active != name or self.stage.reward_brawler_check or self.stage.pending_brawler_reselection
                         or self.manual_epoch != self.runtime.manual_epoch)
        if new_selection:
            lobby = self.worker.lobby_automator
            lobby.selecting_brawler = True
            selected = False
            step = "Abrindo a lista de brawlers"

            def report(detail):
                nonlocal step
                step = detail
                self.publish(brawler=name, notice=f"{detail} · {row['brawler']} · tentativa {attempt}/2")

            try:
                lobby.selection_progress = report
                for attempt in (1, 2):
                    started_at = time.monotonic()
                    selected = lobby.select_brawler(row["brawler"])
                    if self.state is not None:
                        self.runtime.lobby_learning.record("brawler", started_at, selected)
                    if selected or self.interrupted() or attempt == 2:
                        break
                    if not lobby.recover_brawler_selection():
                        break
            finally:
                lobby.selecting_brawler = False
                lobby.selection_progress = None
            if not selected or self.interrupted():
                if not self.interrupted():
                    self.publish(notice=f"Seleção de {row['brawler']} pendente · {step.lower()}.")
                    if self.validating or self.custom or self.prestige is not None:
                        self.brawler_retry[name] = time.monotonic() + 90
                    elif not self.collab:
                        self.runtime.pause()
                return False
            verified_power = getattr(lobby, "last_verified_power", None)
            if type(verified_power) is int:
                self.controller.brawler_power_level = verified_power
            elif active != name or self.manual_epoch != self.runtime.manual_epoch:
                self.controller.brawler_power_level = None
            self.worker.active_lobby_brawler = name
            self.stage.reward_brawler_check = self.stage.pending_brawler_reselection = False
            self.manual_epoch = self.runtime.manual_epoch

        rows = self.stage.brawlers_pick_data
        if rows[0] is not row:
            rows.remove(row)
            rows.insert(0, row)
            self.worker.update_trophy_observer()
        trophy = self.stage.Trophy_observer
        lobby_frame = self.controller.screenshot()
        if (self.circuit and self.campaign.combat_study is not None
                and self.controller.brawler_power_level is None and lobby_frame is not None):
            from phone_trophies import read_lobby_power_level

            observed_power = read_lobby_power_level(lobby_frame)
            if observed_power is not None:
                time.sleep(.12)
                fresh = self.controller.screenshot()
                if fresh is not None and read_lobby_power_level(fresh) == observed_power:
                    self.controller.brawler_power_level = observed_power
                    lobby_frame = fresh
        observed = self.controller.read_lobby_trophies(lobby_frame)
        if observed is None and new_selection and self.prestige_adaptive and not self.interrupted():
            # The profile card can return to the lobby before its trophy counter settles.
            time.sleep(.12)
            observed = self.controller.read_lobby_trophies(self.controller.screenshot())
        if observed is not None and (observed != trophy.current_trophies
                                     or row.get("goal_kind") in {"trophies-earned", "trophies-total"}):
            if self.controller.read_lobby_trophies(self.controller.screenshot()) != observed:
                observed = None
            elif not new_selection and abs(observed - trophy.current_trophies) >= 30:
                self.stage.reward_brawler_check = True
                self.publish(notice=f"Confirmando {row['brawler']} após mudança inesperada de troféus.")
                return False
        if observed is not None:
            trophy.last_screen_trophies = (name, observed)
            self.lobby_trophies = trophy.last_screen_trophies
            row["trophies"] = trophy.current_trophies = observed
            self.stage.save_brawler_queue()
        elif self.circuit and not new_selection and trophy.last_screen_trophies and trophy.last_screen_trophies[0] == name:
            self.lobby_trophies = trophy.last_screen_trophies
        if not self.controller.lobby_player:
            from phone_trophies import read_lobby_player

            self.controller.lobby_player = read_lobby_player(self.controller.screenshot())
        return True

    def _verified_event(self, preferred, eligible, *, wait_for_lobby=False, order=None, current=None):
        current_event = self._visible_prestige_event if self.prestige_adaptive else (
            lambda: lobby_event(self.controller.screenshot())
        )
        current = current or current_event()
        if wait_for_lobby:
            # The event caption can finish animating after the lobby HUD is visible.
            for _ in range(2):
                if current is not None or self.interrupted():
                    break
                time.sleep(.10 if self.prestige_adaptive else .24)
                current = current_event()
        now = time.monotonic()
        modes = tuple(mode for mode in dict.fromkeys((preferred, *(order or self.schedule.modes))) if mode in eligible
                      and (current and current.mode == mode or now >= self.mode_retry.get(mode, 0)))
        if not modes or self.interrupted():
            return None
        if current and current.mode == modes[0]:
            return self._canonical_event(current)
        if self.prestige_adaptive and order is not None:
            event = self.event_menu.select_any(modes, current, ranked=True)
            unavailable = self.event_menu.unavailable
        elif order is None:
            event = self.event_menu.select_any(modes, current)
            unavailable = self.event_menu.unavailable
        else:
            event = None
            unavailable = set()
            for mode in modes:
                if current and current.mode == mode:
                    event = current
                    break
                event = self.event_menu.select(mode, current)
                unavailable.update(self.event_menu.unavailable)
                if event is not None or self.interrupted():
                    break
                current = lobby_event(self.controller.screenshot())
                if current is None:
                    break
        if self.state is not None:
            reason = "fora da rotação" if unavailable else "seleção inconclusiva" if not event else None
            self.runtime.lobby_learning.record("event", now, event is not None, outcome=reason)
        if self.interrupted():
            return None
        now = time.monotonic()
        for mode in unavailable:
            self.mode_retry[mode] = now + 180
        if event:
            self.mode_retry.pop(event.mode, None)
            if event.mode != modes[0] and modes[0] not in unavailable:
                self.mode_retry[modes[0]] = now + 50
        else:
            for mode in modes:
                if mode not in unavailable:
                    self.mode_retry[mode] = now + 45
        return self._canonical_event(event)

    def _visible_prestige_event(self):
        import cv2
        from state_finder import is_in_lobby

        frame = self.controller.screenshot()
        if frame is None or not is_in_lobby(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            return None
        height, width = frame.shape[:2]
        label = frame[round(height * .868):round(height * .969), round(width * .539):round(width * .752)]
        signature = cv2.resize(label, (96, 30), interpolation=cv2.INTER_AREA)
        previous = self.prestige_caption
        if previous is not None and cv2.absdiff(previous[0], signature).mean() <= 1.8:
            return previous[1]
        event = lobby_event(frame)
        self.prestige_caption = (signature, event) if event is not None else None
        return event

    def _canonical_event(self, event):
        if event is None or getattr(event, "map_id", None) is not None:
            return event
        from phone_skins import label_key

        if self.circuit:
            options = self.circuit_api.rotation()
        elif self.prestige_adaptive:
            options = self.prestige_api.rotation(time.time()).values()
        else:
            return event
        rotation = [row for row in options if row["mode"] == event.mode and row.get("id")]
        named = [row for row in rotation if event.map_name and label_key(row.get("map")) == label_key(event.map_name)]
        if len(named) == 1:
            return replace(event, map_id=named[0]["id"], map_name=named[0]["map"])
        return event

    def _record_unconfirmed(self, reason, *, no_match=False):
        if not (self.queue_attempt or self.campaign and self.campaign.pending):
            return
        try:
            if self.campaign:
                if self.circuit:
                    self.campaign.unknown(reason, no_match=no_match)
                else:
                    self.campaign.unknown(reason)
                self.publish(validation=self.campaign.progress())
            else:
                started = not no_match and (getattr(self, "match_started_at", None) is not None
                                            or self.queue_attempt.get("started") is True)
                self._settle_queue({"confirmed": False, "started": started, "result": None, "reason": reason})
                if self.custom:
                    self.schedule.missed(started=started)
        except OSError as exc:
            self.publish(notice="Não foi possível guardar o resultado.")
            self.runtime.request_stop()
            runtime_log.log_warn("match", f"Falha ao guardar o resultado não confirmado: {exc}")

    def close_displaced_match(self):
        reason = ("Desconexão por inatividade antes da confirmação do resultado." if self.inactive_during_match
                  else "Uma recompensa cobriu a tela antes de o resultado ser confirmado.")
        self._record_unconfirmed(reason, no_match=self.match_started_at is None)
        self.schedule.in_flight = None
        self.worker.match_launch_pending = False
        runtime_log.finish_combat_count()

    @property
    def result_deadline(self):
        return self.launch_at + 225 if self.in_flight is not None else 0.0

    def may_settle_displaced_after_inactivity(self, reward):
        now = time.monotonic()
        return self.in_flight is not None and self.inactive_during_match and (
            now >= self.result_deadline or reward == "daily_star_drop" and self.runtime.inactive_reward_ready(now))

    def _settle_queue(self, entry):
        entry = {**self.queue_attempt, **entry, "completed_at": time.time()}
        if self.prestige_adaptive:
            setup = entry.get("prestige_setup_seconds", 0)
            if type(entry.get("started_at")) in (int, float):
                cycle = entry["completed_at"] - entry["started_at"] + setup
                if 0 < cycle <= 600:
                    entry["prestige_cycle_seconds"] = round(cycle, 2)
            self.prestige_cycle_at = time.monotonic()
        if not any(row.get("attempt_id") == entry["attempt_id"] for row in self.review.rows):
            self.review.append(entry)
        self.queue_attempt_path.unlink(missing_ok=True)
        self.queue_attempt = None
        return entry

    def finish_run(self):
        self._record_unconfirmed("Sessão encerrada antes de confirmar o resultado.")
        self.schedule.in_flight = None
        runtime_log.finish_combat_count()

    def _rescan_validation_roster(self):
        self.runtime.queue = self.stage.brawlers_pick_data
        rows = self.runtime.scan_validation_roster(self.worker.lobby_automator)
        self.stage.brawlers_pick_data = rows
        self.worker.update_trophy_observer()
        self.campaign.set_roster(row["brawler"] for row in rows)
        self.stage.validation_roster_changed = False
        self.stage.pending_brawler_reselection = True

    def _choose_validation_slot(self, now, mode=None, *, check_lobby=False):
        available = {mode for mode in self.schedule.modes if now >= self.mode_retry.get(mode, 0)}
        delayed = {name for name, retry in self.brawler_retry.items() if now < retry}
        if self.circuit and mode is None:
            self.campaign.unavailable = set(self.schedule.modes) - available
        if mode is not None:
            available.intersection_update((mode,))
        options = {"respect_review": True} if self.circuit else {}
        slot = self.campaign.choose(available, excluded_names=delayed, **options)
        if mode is None and slot is None and self.campaign.choose(self.schedule.modes) is not None:
            current = lobby_event(self.controller.screenshot()) if check_lobby and not self.interrupted() else None
            if current and current.mode in self.schedule.modes:
                self.mode_retry.pop(current.mode, None)
                self.campaign.unavailable.discard(current.mode)
                slot = self.campaign.choose({current.mode}, excluded_names=delayed, **options)
            if slot is None:
                self.publish(notice="Aguardando disponibilidade do modo ou nova leitura do brawler.")
        return slot

    def _tap_play(self, slot, event, replay):
        if replay and not self.stage.is_play_again_button_visually_available(self.controller.capture_frame().raw):
            return False
        room = getattr(self.runtime, "circuit_room", None) if self.circuit else None
        if room is not None and not room.verified(self.controller, replay=replay):
            if not replay:
                self.publish(notice="Aguardando confirmar a sala de teste no Samsung.")
            return False
        if self.campaign:
            loadout = {"power": self.controller.brawler_power_level, "game": self.controller.game_build}
            if self.circuit:
                observed = self.lobby_trophies
                self.campaign.begin(slot, event, self.worker.lobby_automator.last_verified_skin, loadout=loadout,
                                    tuning=self.circuit_tuning,
                                    trophies=observed[1] if observed and observed[0] == slot.brawler else None)
                self.campaign.sent()
            else:
                self.campaign.begin(slot, event, self.worker.lobby_automator.last_verified_skin, loadout=loadout)
        else:
            row = self.schedule.rows[slot] if self.custom else self.stage.brawlers_pick_data[0]
            observed = self.stage.Trophy_observer.last_screen_trophies
            if replay and self.prestige is not None:
                total = self.prestige.progress(slot.brawler).get("trophies")
                observed = (slot.brawler, total) if type(total) is int else None
            self.queue_attempt = {"attempt_id": uuid4().hex, "started_at": time.time(), "brawler": slot.brawler,
                                  "mode": slot.mode, "map": event.map_name, "goal_id": row.get("goal_id"),
                                  "verified_start": observed[1] if observed and observed[0] == slot.brawler else None}
            if self.prestige is not None:
                self.queue_attempt.update(profile="prestige", prestige_account=self.prestige.player,
                                          source="device", started=False, map_id=event.map_id,
                                          prestige_trophies_before=self.prestige.progress(slot.brawler).get("trophies"))
                if self.prestige_adaptive:
                    if not replay:
                        self.queue_attempt["verified_start"] = (self.lobby_trophies[1] if self.lobby_trophies
                                                                and self.lobby_trophies[0] == slot.brawler else None)
                    setup = time.monotonic() - self.prestige_cycle_at if self.prestige_cycle_at is not None else 0
                    self.queue_attempt.update(prestige_setup_seconds=setup if setup <= 90 else 0,
                                              prestige_choice="replay" if replay else self.prestige_choice,
                                              prestige_strategy=PRESTIGE_STRATEGY)
                    self.queue_attempt["prestige_navigation"] = ({"route": "replay"} if replay else
                                                                 self.prestige_navigation or {"route": "lobby"})
                if self.mode_program:
                    self.queue_attempt["mode_training"] = (dict(self.mode_trial[0]) if self.mode_trial else
                        {"generation": self.mode_program["id"], "stage": "farm", "arm": "reference"})
                    if self.mode_coach and not self.mode_trial:
                        self.queue_attempt["mode_training"]["active_version"] = self.mode_coach["version"]
            if self.state is not None:
                from circuit_campaign import engine_revision
                from circuit_policy import revision

                engine = engine_revision()
                strategy = [engine, asdict(self.circuit_tuning)]
                if self.match_features:
                    strategy.append(self.match_features)
                self.queue_attempt.update(source="device", training_round=self.round,
                                          game_build=self.controller.game_build, engine=engine,
                                          venue="samsung-usb-matchmaking",
                                          strategy=revision(strategy), combat_features=self.match_features,
                                          tuning=asdict(self.circuit_tuning),
                                          loadout={"power": self.controller.brawler_power_level,
                                                   "game": self.controller.game_build},
                                          session=self.runtime.training_session, started=False)
            write_state_json(self.queue_attempt_path, self.queue_attempt)
        return self.stage.click_play_again_button() if replay else self.controller.press("proceed")

    def _queue_slot(self, rows):
        mode = self.schedule.modes[0]
        for name in self.schedule.order:
            if (row := rows.get(name)) is None:
                continue
            value, unchecked = queue_progress(row, self.review.rows, mode)
            if value < row["push_until"] or unchecked:
                return MatchSlot(name, mode)
        return None

    def _next_custom_slot(self, rows, now, mode=None):
        pending = list(self.schedule.available(self.review.rows))
        for slot in pending:
            if ((mode is None or slot.mode == mode) and slot.brawler in rows and now >= self.mode_retry.get(slot.mode, 0)
                    and now >= self.brawler_retry.get(slot.brawler, 0) and now >= self.goal_retry.get(slot, 0)):
                return slot, True
        return None, bool(pending)

    def _launch_prestige(self, now):
        if self.prestige_adaptive and (self.prestige_cycle_at is None or now - self.prestige_cycle_at > 90
                                       or self.manual_epoch != self.runtime.manual_epoch):
            self.prestige_cycle_at = now
        if self.stage.validation_roster_changed or now >= self.prestige_roster_check_at:
            try:
                self.stage.brawlers_pick_data = self.runtime.scan_prestige_roster(self.worker.lobby_automator)
            except RuntimeError as error:
                self.publish(notice=str(error))
                self.try_after = time.monotonic() + 12
                return False
            self.worker.update_trophy_observer()
            self.stage.validation_roster_changed = False
            self.stage.pending_brawler_reselection = True
            self.prestige_roster_check_at = time.monotonic() + self.prestige_roster_refresh_seconds
            # The inventory scan may have taken long enough to invalidate lobby evidence.
            return False
        self.mode_trial = None
        if self.mode_program and self._launch_mode_probe(now):
            return True
        name = self.prestige.next_brawler()
        if name is None:
            if self.mode_program:
                self.try_after = now + 8
                self.publish(prestige=self.prestige.summary(),
                             notice="Prestígio 1 concluído. Aguardando uma partida de validação na rotação.")
                return False
            self.publish(prestige=self.prestige.summary(), notice="Prestígio 1 confirmado em todo o elenco.")
            self.runtime.request_stop()
            return False
        if now < self.brawler_retry.get(name, 0):
            return False
        row = next((item for item in self.stage.brawlers_pick_data if normalize_brawler_name(item["brawler"]) == name), None)
        if row is None:
            self.stage.validation_roster_changed = True
            self.try_after = now + 5
            return False
        selection_at = time.monotonic()
        changed_brawler = (self.worker.active_lobby_brawler != name or self.stage.reward_brawler_check
                           or self.stage.pending_brawler_reselection or self.manual_epoch != self.runtime.manual_epoch)
        if not self._verify_brawler(row, MatchSlot(name, self.schedule.modes[0])):
            self.try_after = time.monotonic() + 8
            return False
        brawler_seconds = time.monotonic() - selection_at
        total = self.lobby_trophies[1] if self.lobby_trophies else None
        level = getattr(self.worker.lobby_automator, "last_verified_prestige", None)
        if self.prestige_adaptive:
            self._repair_prestige_receipts(name, total)
            before = self.prestige.progress(name).get("trophies")
            if (type(total) is int and type(before) is int and abs(total - before) > 100
                    and not level and not self.prestige.progress(name).get("promotion")):
                self.lobby_trophies = total = None
        self.prestige.observe(name, total, level)
        if self.prestige.next_brawler() != name:
            self.publish(prestige=self.prestige.summary(), notice=f"Prestígio 1 confirmado para {name}.")
            return False
        if self.prestige.progress(name).get("promotion") and total is None:
            self.stage.pending_brawler_reselection = True
            self.try_after = time.monotonic() + 5
            self.publish(prestige=self.prestige.summary(), notice="Conferindo o emblema após a vitória de promoção.")
            return False
        visible = None
        current = self.event.mode if self.event else None
        if self.prestige_adaptive:
            visible = self._visible_prestige_event()
            current = visible.mode if visible else None
        probe = None
        if self.prestige_adaptive:
            ranking = self._prestige_ranking(name)
            blocked = {mode for mode in ranking.modes if now < self.mode_retry.get(mode, 0)}
            balance = self.prestige.progress(name).get("trophies")
            ranked, probe = ranking.order(current, explore=type(balance) is not int or balance < PRESTIGE_TROPHIES - 40,
                                          blocked=blocked)
            rates = {mode: detail["rate"] for mode, detail in ranking.details.items()}
            deprioritized = ranking.bad
        else:
            deprioritized = underperforming_trophy_events(self.review.rows, name)
            ranked, rates = trophy_events(self.review.rows, name, self.prestige.progress(name).get("trophies", 0),
                                          self.schedule.modes, deprioritized=deprioritized)
        self.publish(prestige={**self.prestige.summary(), "estimated_trophies_per_hour": rates,
                               "events_deprioritized": sorted(deprioritized)})
        event_at = time.monotonic()
        event = self._verified_event(ranked[0], ranked, wait_for_lobby=True, order=ranked, current=visible)
        if event is None or self.interrupted():
            self.publish(notice="Aguardando um modo de troféus na rotação.")
            return False
        if self.prestige_adaptive:
            self.prestige_navigation = {"route": "event_switch" if event.mode != current else "lobby",
                                        "brawler_selected": bool(changed_brawler),
                                        "brawler_seconds": round(brawler_seconds, 3),
                                        "event_seconds": round(time.monotonic() - event_at, 3)}
            self.prestige_choice = ("test" if event.mode == probe else "fallback" if event.mode != ranked[0]
                                    else "keep" if event.mode == current else "return")
            self.prestige_decision = {
                **ranking.details[event.mode], "mode": event.mode, "map": event.map_name,
                "reason": self.prestige_choice, "api": self.prestige_api.status,
            }
            self._publish_prestige_decision()
            runtime_log.log_info("prestige", f"Lobby · brawler {self.prestige_navigation['brawler_seconds']:.2f}s · "
                                            f"evento {self.prestige_navigation['event_seconds']:.2f}s")
        return self._launch(MatchSlot(name, event.mode), event, replay=False)

    def _launch_mode_probe(self, now):
        from mode_training import next_probe

        visible = self._visible_prestige_event()
        if visible is None:
            return False
        rows = {normalize_brawler_name(row["brawler"]): row for row in self.stage.brawlers_pick_data}
        names = tuple(name for name in getattr(self.prestige, "roster", ()) or rows
                      if name in rows and now >= self.brawler_retry.get(name, 0))
        if not names:
            return False
        farm = self.prestige.next_brawler()
        balance = self.prestige.progress(farm).get("trophies") if farm else None
        if type(balance) is int and balance >= PRESTIGE_TROPHIES - 40:
            return False
        allowed = {mode for mode in self.schedule.modes if mode == visible.mode or now >= self.mode_retry.get(mode, 0)}
        probe = next_probe(self.state, self.review.rows, names, allowed, visible.mode,
                           build=self.controller.game_build, farming=farm is not None)
        if probe is None:
            return False
        allowed_now = getattr(self.runtime, "field_trials_allowed", None)
        if not callable(allowed_now) or not allowed_now() or self.runtime.stopping_at_lobby or self.interrupted():
            return False
        slot, info, option = probe
        event_at = time.monotonic()
        event = self._verified_event(slot.mode, (slot.mode,), order=(slot.mode,), current=visible)
        if event is None or self.interrupted():
            return False
        selection_at = time.monotonic()
        changed = self.worker.active_lobby_brawler != slot.brawler
        if not self._verify_brawler(rows[slot.brawler], slot) or not allowed_now():
            return False
        observed = self.lobby_trophies
        if observed and observed[0] == slot.brawler:
            self.prestige.observe(slot.brawler, observed[1], self.worker.lobby_automator.last_verified_prestige)
        if option and option.get("model"):
            from mode_training import directory
            from tactical_policy import load_model

            model = load_model(directory(self.state) / "models" / f"{option['model']}.npz")
            if model is None or model.version != option["model"]:
                return False
        self.prestige_choice = "test"
        self.prestige_navigation = {"route": "mode_validation", "brawler_selected": changed,
                                    "brawler_seconds": round(time.monotonic() - selection_at, 3),
                                    "event_seconds": round(selection_at - event_at, 3)}
        self.mode_trial = info, option
        self.publish(notice=f"Validação dos modos · {slot.brawler} · {slot.mode}.")
        return self._launch(slot, event, replay=False)

    def _prestige_ranking(self, name):
        now = time.time()
        maps = self.prestige_api.rotation(now)
        if self.event and self.event.mode not in maps and self.event.map_name:
            maps[self.event.mode] = {"id": self.event.map_id, "map": self.event.map_name}
        return PrestigeRanking(self.review.rows, self.prestige.player, name,
                               self.prestige.progress(name).get("trophies"), self.schedule.modes, maps=maps, now=now)

    def _publish_prestige_decision(self):
        previous = self.runtime.gameplay.get("prestige") or {}
        self.publish(prestige={**previous, **self.prestige.summary(), "mode_decision": self.prestige_decision})

    def _repair_prestige_receipts(self, name, total):
        now = time.time()
        self.prestige_api.advance()
        snapshot = self.prestige_api.snapshot.get("matches_at")
        revision = (self.prestige.player, self.prestige_api.snapshot.get("account_tag"), snapshot)
        if snapshot and revision != self.prestige_api_checked:
            self.prestige_api_checked = revision
            receipts = self.prestige_api.receipts(now)
            for evidence in prestige_api_repairs(self.review.rows, self.prestige.player, receipts, now=now):
                self.review.append(evidence)
        latest = next((row for row in reversed(self.review.rows) if row.get("profile") == "prestige"
                       and row.get("prestige_account") == self.prestige.player and row.get("brawler") == name
                       and row.get("started") is True), None)
        if (latest and latest.get("trophies_observed") is not True and now - latest["completed_at"] <= 300
                and type(total) is int and not any(row.get("trophy_adjusts") == latest["attempt_id"]
                                                 for row in self.review.rows)):
            delta = lobby_trophy_receipt(latest, total)
            if delta is not None:
                self.review.append({"source": "device", "prestige_account": self.prestige.player,
                                    "brawler": name, "mode": latest["mode"], "trophy_delta": delta,
                                    "trophy_adjusts": latest["attempt_id"], "completed_at": now})

    def _review_held(self):
        if not self.campaign or not self.campaign.review_due:
            return False
        if self.circuit:
            slot = self.campaign.review_due
            self.runtime.circuit_training.request(slot)
            self.campaign.defer_review(slot)
            self.campaign.review_due = None
            self.publish(review_required=None)
            return False
        if self.runtime.review_continue.is_set():
            self.runtime.review_continue.clear()
            self.campaign.review_due, self.campaign.block_slot, self.campaign.block_attempts = None, None, 0
            self.publish(review_required=None)
            return False
        slot = self.campaign.review_due
        self.publish(review_required={"brawler": slot.brawler, "mode": slot.mode},
                     notice=f"Revisão das últimas partidas de {slot.brawler} no lobby.")
        return True

    def _refresh_circuit_evidence(self):
        self.circuit_api.advance()
        roster = self.circuit_api.snapshot.get("roster", {})
        self.publish(official_api={"status": self.circuit_api.status, "rotation": self.circuit_api.rotation(),
                                   "roster_count": len(roster)})
        reconciled = {row.get("reconciles_attempt") for row in self.review.rows if row.get("reconciles_attempt")}
        used = {row.get("official_match_time") for row in self.review.rows if row.get("official_match_time")}
        for attempt in self.review.rows[-30:]:
            if (attempt.get("circuit") != CIRCUIT or attempt.get("confirmed") is True
                    or attempt.get("launch") != "match" or attempt.get("attempt_id") in reconciled):
                continue
            receipt = self.circuit_api.result_for(attempt)
            if receipt is None or receipt["time"] in used:
                continue
            self.review.append({"mode": attempt["mode"], "brawler": attempt["brawler"], "circuit": CIRCUIT,
                                "reconciles_attempt": attempt["attempt_id"], "official_match_time": receipt["time"],
                                "confirmed": True, "result": receipt["result"], "evidence": ["official-result"]})
            used.add(receipt["time"])
            self.campaign._refresh()

    def _reconcile_trophies(self, row, slot):
        if row.get("goal_kind") not in {"trophies-earned", "trophies-total"}:
            return True
        _, unchecked = queue_progress(row, self.review.rows, slot.mode)
        if not unchecked:
            return True
        observed = self.lobby_trophies
        last = next((item for item in reversed(self.review.rows)
                     if (item.get("brawler") == slot.brawler or
                         not item.get("brawler") and item.get("goal_id") == row["goal_id"])
                     and not item.get("trophy_adjusts") and not item.get("reconciles_attempt")
                     and item.get("started") is not False), None)
        if (unchecked == 1 and last and last.get("verified_start") is not None
                and last.get("goal_id") == row["goal_id"]
                and observed and observed[0] == slot.brawler):
            delta = observed[1] - last["verified_start"]
            consistent = -30 <= delta <= 45 and not (won(slot.mode, last.get("result")) and delta < 0)
            if delta == 0 or (last.get("confirmed") and consistent):
                self.review.append({"mode": slot.mode, "brawler": slot.brawler, "goal_id": row["goal_id"],
                                    "trophy_adjusts": last["attempt_id"], "trophy_delta": delta,
                                    "attempt_id": uuid4().hex, "completed_at": time.time()})
                return True
        self.publish(notice="Aguardando confirmar o saldo da última partida no lobby.")
        return False

    def reserve_battery(self, reason):
        if not self.runtime.battery_lobby:
            self.runtime.battery_result_confirmed = self.in_flight is None
            self._record_unconfirmed(reason)
            self.schedule.in_flight = None
            if self.campaign:
                self.campaign.save_charge_progress()
            self.runtime.battery_lobby = True

    def launch_next(self):
        now = time.monotonic()
        if self.runtime.finishing_for_battery:
            if self.in_flight is None or now - self.launch_at >= max(self.worker.lobby_start_retry_interval, 12):
                self.reserve_battery("Reserva de bateria. O último resultado não foi confirmado.")
            if self.campaign:
                self.publish(notice="Validação em pausa para recarregar o Samsung.")
            return False
        if self.interrupted() or now < self.try_after:
            return False
        self.try_after = now + (.35 if self.prestige_adaptive else .65 if self.state is not None else 1.5)
        self.worker.lobby_automator.refresh_phone_skins()
        if self.circuit:
            self._refresh_circuit_evidence()
        if self.in_flight is not None:
            no_match = self.match_started_at is None
            if no_match and now - self.launch_at < self.worker.lobby_start_retry_interval:
                return True
            reason = ("Jogar não abriu uma partida confirmada." if no_match else
                      "O lobby voltou antes de confirmar o resultado.")
            if not no_match and getattr(self, "inactive_during_match", False):
                reason = "Desconexão por inatividade antes da confirmação do resultado."
            self._record_unconfirmed(reason, no_match=no_match)
            self.schedule.in_flight = None
        room = getattr(self.runtime, "circuit_room", None) if self.circuit else None
        if room is not None and not room.verified(self.controller):
            self.try_after = now + 8
            self.publish(notice="Aguardando confirmar a sala de teste no Samsung.")
            return False
        if self.runtime.stopping_at_lobby:
            if self.runtime.finish_at_lobby():
                self.publish(notice="Sessão encerrada no lobby.")
            return False
        if self.prestige is not None:
            return self._launch_prestige(now)
        if self._review_held():
            return False
        if self.campaign and self.manual_epoch != self.runtime.manual_epoch:
            self.campaign.break_streak()
        if self.campaign and self.stage.validation_roster_changed:
            self._rescan_validation_roster()
        if self.circuit:
            available = {mode for mode in self.schedule.modes if now >= self.mode_retry.get(mode, 0)}
            trials_allowed = getattr(self.runtime, "field_trials_allowed", None)
            study = self.campaign.refresh_trial(available, allowed=trials_allowed is None or trials_allowed())
            if study:
                self.publish(field_check=study)
        rows = {normalize_brawler_name(row["brawler"]): row for row in self.stage.brawlers_pick_data}
        if self.campaign:
            slot = self._choose_validation_slot(now, check_lobby=self.circuit)
            self.publish(validation=self.campaign.progress())
            if slot is None and self.campaign.choose(self.schedule.modes) is not None:
                if self.circuit:
                    self.try_after = time.monotonic() + 2
                return False
        elif self.custom:
            slot, has_pending = self._next_custom_slot(rows, now)
            if slot is None and has_pending:
                self.publish(notice="Aguardando um modo da fila ou a confirmação do brawler.")
                return False
        else:
            slot = self._queue_slot(rows)
        if slot is None:
            if self.circuit and self.campaign.trial:
                self.publish(notice="Amostra do ensaio controlado concluída.")
            elif self.circuit and self.campaign.progress()["done"] < len(self.campaign.results):
                self.publish(notice="Conferindo os brawlers que ainda faltam no circuito.")
                self._rescan_validation_roster()
                self.try_after = time.monotonic() + 30
                return False
            elif self.circuit and self.state is not None:
                self.publish(notice="Circuito certificado. Aguardando a próxima candidata para o Samsung.")
                self.try_after = time.monotonic() + 15
                return False
            else:
                self.publish(notice="Sequências concluídas." if self.validating else "Metas da fila concluídas.")
            self.runtime.request_stop()
            return False
        if self.circuit or self.custom:
            pending = {slot.mode: slot}
            for mode in self.schedule.modes:
                if mode == slot.mode:
                    continue
                alternate = (self._choose_validation_slot(now, mode) if self.circuit
                             else self._next_custom_slot(rows, now, mode)[0])
                if alternate is not None:
                    pending[mode] = alternate
            study = self.circuit and self.campaign.combat_study is not None
            event = self._verified_event(slot.mode, {slot.mode}) if study else None
            if event is None and not self.interrupted():
                event = self._verified_event(slot.mode, pending)
            if event is None or self.interrupted():
                self.publish(notice=f"Aguardando {EVENTS[slot.mode].title} na rotação.")
                return False
            slot = pending[event.mode]
            if self.circuit and self.campaign.combat_study is not None:
                self._remember_study_map(event)
        row = rows.get(slot.brawler)
        if row is None:
            self.publish(notice=f"Aguardando confirmar {slot.brawler} no elenco do Samsung.")
            return False
        if not self._verify_brawler(row, slot):
            self.try_after = time.monotonic() + 8
            return False
        if not self.validating:
            goal = self.schedule.rows[slot] if self.custom else row
            if not self._reconcile_trophies(goal, slot):
                if self.custom:
                    self.goal_retry[slot] = time.monotonic() + 8
                self.try_after = time.monotonic() + 8
                return False
            if queue_progress(goal, self.review.rows, slot.mode)[0] >= goal["push_until"]:
                return False
        eligible_modes = {slot.mode} if self.campaign or self.custom else set(self.schedule.modes)
        event = self._verified_event(slot.mode, eligible_modes, wait_for_lobby=True)
        if event is None or self.interrupted():
            self.publish(notice="Aguardando um evento compatível no lobby.")
            return False
        if self.circuit and self.campaign.combat_study is not None and event.map_id is None:
            event = self._verify_study_map(event)
            if self.interrupted():
                return False
            if not event.map_id and not event.map_verified:
                remembered = self.study_maps.get(event.mode)
                if remembered and time.monotonic() < remembered[1]:
                    event = remembered[0]
                elif self.campaign.combat_study.slot((slot,)) is not None and self.campaign.results[slot]["current"] != 1:
                    self.mode_retry[event.mode] = time.monotonic() + 35
                    self.publish(notice="Aguardando identificar o mapa para comparar as versões.")
                    return False
        if self.circuit and self.campaign.combat_study is not None:
            self._remember_study_map(event)
        slot = MatchSlot(slot.brawler, event.mode)
        return self._launch(slot, event, replay=False)

    def _verify_study_map(self, event):
        from collections import Counter
        from phone_skins import label_key

        first = label_key(event.map_name)
        names = Counter((first,)) if len(first) >= 7 else Counter()
        for _ in range(2):
            if self.interrupted():
                break
            time.sleep(.19)
            fresh = self._canonical_event(lobby_event(self.controller.screenshot()))
            if fresh is None or fresh.mode != event.mode:
                continue
            if fresh.map_id is not None:
                return fresh
            key = label_key(fresh.map_name)
            if len(key) >= 7:
                names[key] += 1
                if names[key] >= 2:
                    return replace(fresh, map_verified=True)
                if not event.map_name:
                    event = fresh
        return event

    def _remember_study_map(self, event):
        if not (event.map_id or event.map_verified):
            return
        now = time.monotonic()
        previous = self.study_maps.get(event.mode)
        if previous and previous[0] == event and previous[1] - now > 12:
            return
        seconds = lobby_rotation_seconds(self.controller.screenshot())
        if seconds >= 60:
            self.study_maps[event.mode] = event, now + min(90, seconds - 20)

    def _prepare_match(self, slot, event, *, replay):
        policy = "candidate"
        info, script = self.scripts[slot.mode]
        self.stage.playstyle_info = {**info, "gamemodes": [slot.mode]}
        if self.circuit:
            from circuit_field import active_policy
            from circuit_policy import revision

            if not replay:
                observed = self.lobby_trophies
                trophies = observed[1] if observed and observed[0] == slot.brawler else None
                self.campaign.prepare_combat_study(slot, event, trophies, self.controller.brawler_power_level)
            actual_policy = self.campaign.trial_policy or active_policy(self.campaign.policy_path.parent)
            self.policy_revision = revision(actual_policy)
            self.circuit_tuning = self.campaign.tuning(slot)
            self.match_features = self.campaign.combat_features(slot)
            self.worker.Play.configure_usb_match(slot.mode, policy, script, brawler=slot.brawler,
                                                 tuning=self.circuit_tuning,
                                                 combat_features=self.match_features)
        elif self.state is not None:
            from circuit_field import active_policy
            from circuit_policy import Tuning, effective, read_json, revision

            current = active_policy(self.state)
            self.policy_revision = revision(current)
            self.circuit_tuning = effective(current, slot.mode, slot.brawler)
            self.mode_coach = None
            model = None
            if self.mode_program:
                from mode_training import champion, directory
                from tactical_policy import load_model

                observed = self.lobby_trophies
                total = observed[1] if observed and observed[0] == slot.brawler else None
                if total is None and replay and self.prestige:
                    total = self.prestige.progress(slot.brawler).get("trophies")
                self.mode_coach = (self.mode_trial[1] if self.mode_trial and self.mode_trial[0]["arm"] == "candidate" else
                                   champion(self.state, slot.mode, slot.brawler, self.controller.game_build, event,
                                            total, self.controller.brawler_power_level) if not self.mode_trial else None)
                if self.mode_trial and self.mode_trial[1] and self.mode_trial[0]["arm"] == "reference":
                    self.circuit_tuning = Tuning(**self.mode_trial[1]["reference_tuning"])
                models = directory(self.state) / "models"
                if self.mode_coach:
                    version = self.mode_coach.get("model")
                    if version:
                        model = load_model(models / f"{version}.npz")
                        if model is None or model.version != version:
                            self.mode_coach = None
                    if self.mode_coach:
                        self.circuit_tuning = Tuning(**self.mode_coach["tuning"])
                        self.policy_revision = self.mode_coach["version"]
                if self.mode_coach is None:
                    report = read_json(directory(self.state) / "simulation.json", {}) or {}
                    version = (report.get("model") or {}).get("version")
                    model = load_model(models / f"{version}.npz") if version else None
            self.match_features = enabled_features(self.state, slot)
            self.worker.Play.configure_usb_match(slot.mode, policy, script, brawler=slot.brawler,
                                                 tuning=self.circuit_tuning, combat_features=self.match_features)
            if self.mode_program:
                self.worker.Play.adaptive_ball.configure_coaching(
                    model, enabled=self.mode_coach is not None,
                    version=self.mode_coach["version"] if self.mode_coach else None,
                )
        else:
            self.worker.Play.configure_usb_match(slot.mode, policy, script, brawler=slot.brawler)
        self.controller.configure_match_attack(slot.mode, slot.brawler, policy)
        self.controller.release_movement()
        return policy

    def _launch(self, slot, event, *, replay):
        policy = self._prepare_match(slot, event, replay=replay)
        if not self.runtime.launch_if_allowed(lambda: self._tap_play(slot, event, replay)):
            self._record_unconfirmed("O comando de início não foi confirmado.", no_match=True)
            if self.campaign and not self.interrupted():
                self.publish(notice="Aguardando a confirmação do comando Jogar.")
            return False
        self._mark_launched(slot, event, policy, replay=replay)
        return True

    def _mark_launched(self, slot, event, policy, *, replay):
        self.schedule.launch(slot)
        if self.state is not None and self.last_result_at is not None:
            self.runtime.lobby_learning.record("result_to_play", self.last_result_at, True)
            self.last_result_at = None
        runtime_log.start_combat_count()
        self.stage.active_match_brawler = self.worker.active_match_brawler = slot.brawler
        self.event, self.policy = event, policy
        if (shorts := getattr(self.runtime, "shorts_match", None)) is not None:
            shorts.start(slot.mode, slot.brawler, event.map_name)
        self.launch_at, self.match_started_at = time.monotonic(), None
        self.inactive_during_match = False
        self.unmatched_result = None
        self.result_frame = None
        self.result_image = None
        self.result_recognized_at = None
        self.replayed = replay
        self.last_decision = None
        if self.prestige is not None:
            self.prestige_replays = self.prestige_replays + 1 if replay else 0
            self.prestige_replay_result = None
        self.worker.match_launch_pending = True
        next_match = self.campaign.results[slot]["current"] if self.campaign else self.schedule.completed[slot]
        self.publish(mode=slot.mode, brawler=slot.brawler, map=event.map_name, policy=policy, notice="", reaction_live=None,
                     decision=None,
                     block=next_match + 1, review=self.review.summary(slot.mode))
        command = "Jogar de novo" if replay else "Pronto" if self.collab else "Jogar"
        runtime_log.log_info("queue", f"{slot.brawler} · {slot.mode} · {command}")

    def may_record(self, state, evidence_frame=None):
        if self.in_flight and self.manual_epoch != self.runtime.manual_epoch:
            self._record_unconfirmed("O controle manual interrompeu a partida automática.")
            self.schedule.in_flight = None
        if getattr(self, "replayed", False) and self.in_flight and self.match_started_at is None:
            if time.monotonic() - self.launch_at >= self.worker.lobby_start_retry_interval:
                self._record_unconfirmed("Jogar de novo ficou na tela do resultado anterior.", no_match=True)
                self.schedule.in_flight = None
                self.worker.match_launch_pending = False
                self.replayed = False
                runtime_log.finish_combat_count()
                self.stage.dismiss_end_screen(use_play_again=False)
            return False
        raw = state.removeprefix("end_")
        if self.in_flight and result_matches(self.in_flight.mode, TrophyObserver._display_result(raw)):
            frame = self.controller.get_latest_frame_id()
            previous, self.result_frame = self.result_frame, (state, frame)
            if not frame or not previous or previous[0] != state or previous[1] == frame:
                return False
            self.result_image = self.controller.capture_frame().raw
            self.result_recognized_at = time.monotonic()
            if evidence_frame is not None:
                self.stage.phone_result_evidence = (state, evidence_frame)
            return True
        self.result_frame = None
        if self.unmatched_result == state:
            self.stage.dismiss_end_screen(use_play_again=False)
            self._record_unconfirmed(f"Resultado inesperado para o modo · {state}")
            self.schedule.in_flight = None
        else:
            self.unmatched_result = state
        return False

    def result(self, record, adaptive):
        slot = self.schedule.accept(record)
        if slot is None:
            self._record_unconfirmed("O resultado não corresponde ao brawler e ao evento reservados.")
            self.stage.dismiss_end_screen(use_play_again=False)
            return
        if self.state is not None:
            self.last_result_at = self.result_recognized_at or time.monotonic()
        if getattr(adaptive, "late_aim", None) is not None:
            adaptive.cancel_aim(self.worker.Play)
            adaptive.flush_aim(self.worker.Play)
        power = self.controller.brawler_power_level
        counts = runtime_log.finish_combat_count()
        review = adaptive.review()
        goal_statistics = getattr(self.stage, "match_goal_statistics", None)
        if slot.mode == BALL and isinstance(goal_statistics, tuple):
            score, _ = goal_statistics
            review.update(own_goals=score.goals, last_visible_score=score.score, goal_source="result_statistics")
        if self.match_started_at is not None:
            ended = self.result_recognized_at or time.monotonic()
            review["seconds"] = round(ended - self.match_started_at, 1)
        if attacks := counts[f"combat:attack:{slot.brawler}"]:
            review["combat"]["attacks"] = max(attacks, review["combat"].get("attacks", 0))
        if follows := counts[f"combat:ataque secundário:{slot.brawler}"]:
            review["combat"]["secondary_attacks"] = follows
        if super_gestures := counts[f"combat:super enviado:{slot.brawler}"]:
            review["supers"]["gestures"] = max(super_gestures, review["supers"].get("gestures", 0))
        consumed = review["supers"].get("consumed", 0)
        if (confirmed_supers := counts[f"combat:super confirmado:{slot.brawler}"]) > consumed:
            review["supers"]["consumed"] = confirmed_supers
            review["useful_actions"] += confirmed_supers - consumed
        entry = {**record, "mode": slot.mode, "map": self.event.map_name, "power": power,
                 "map_id": self.event.map_id,
                 "game_build": self.controller.game_build,
                 "policy": self.policy, "combat_mode": adaptive.mode, "revision": CANDIDATE,
                 "completed_at": time.time(), "confirmed": True,
                 "statistics": self.stage.match_statistics,
                 "statistics_confirmed": self.stage.match_statistics_confirmed, **review}
        if isinstance(account := getattr(self.controller, "lobby_player", None), str) and account:
            entry["trophy_account"] = account
        if self.state is not None and not self.collab:
            entry.update(training_round=self.round, started=True, source="device", policy_version=self.policy_revision)
        if self.collab:
            entry.update(source="device", profile="collab", started=True,
                         policy_version=getattr(self, "policy_revision", None))
        if (self.circuit and self.campaign.trial and self.campaign.trial.get("combat_study")
                and adaptive.circuit_episode is not None):
            entry["combat_movement"] = adaptive.circuit_episode.movement_evidence()
        if (shorts := getattr(self.runtime, "shorts_match", None)) is not None:
            shorts.finish(entry, won(slot.mode, entry["result"]))
        if self.circuit:
            evidence = [label for label in adaptive.examples if label.startswith("goal-") or label == "gem-pickup"]
            evidence.extend(label for label, present in (("result", self.result_image is not None),
                            ("statistics", self.stage.match_statistics_frame is not None),
                            ("goal-statistics", isinstance(goal_statistics, tuple))) if present)
            entry["evidence"] = evidence
            if self.campaign.pending:
                power_set = {"gadget": review.get("equipped_gadget")}
                self.campaign.pending["loadout"] = {**self.campaign.pending["loadout"], **power_set}
                trophy = getattr(self.stage, "match_trophy_reading", None)
                if self.circuit and self.campaign.pending.get("started_trophies") is None and (
                        trophy is not None and type(trophy.total) is int and type(trophy.delta) is int
                        and trophy.total == entry.get("trophies") and trophy.delta == entry.get("trophy_delta")
                        and 0 <= trophy.total - trophy.delta):
                    self.campaign.pending["started_trophies"] = trophy.total - trophy.delta
                if self.campaign.pending.get("map_id") is None:
                    official = self.circuit_api.result_for(self.campaign.pending, require_map=False)
                    if official is not None and official["result"] == entry["result"] and official.get("id"):
                        self.campaign.pending.update(map_id=official["id"], map=official["map"])
        proof_times = ()
        saved = False
        try:
            if self.campaign:
                entry = self.campaign.settle(entry)
                if entry is None:
                    raise RuntimeError("O jogo terminou sem um registro da tentativa.")
                self.publish(validation=self.campaign.progress())
                summary = self.review.summary(slot.mode)
                proof_times = [item["completed_at"] for report in self.campaign.results.values()
                               for item in report["proof"] if item.get("completed_at") is not None]
                if self.circuit:
                    proof_times.extend(item["row"]["completed_at"] for report in self.campaign.results.values()
                                       for item in report["streak"] if item["row"].get("completed_at") is not None)
                    proof_times.extend(item["completed_at"] for item in self.review.rows[-175:]
                                       if (item.get("trial") or {}).get("combat_study") and item.get("confirmed"))
            else:
                trophy = getattr(self.stage, "match_trophy_reading", None)
                if self.prestige is not None:
                    total = trophy.total if trophy is not None else None
                    evidence = {**self.queue_attempt, **entry}
                    entry["prestige_trophies_seen"] = valid_prestige_total(evidence, total)
                entry = self._settle_queue(entry)
                summary = self.review.summary(slot.mode)
                if self.prestige is not None:
                    self.prestige.result(entry, entry["prestige_trophies_seen"])
                    if self.prestige_adaptive:
                        self.prestige_api.advance()
                        self._publish_prestige_decision()
                    else:
                        self.publish(prestige=self.prestige.summary())
                elif not self.collab:
                    row = self.schedule.rows[slot] if self.custom else self.stage.brawlers_pick_data[0]
                    progress, unchecked = queue_progress(row, self.review.rows, slot.mode)
                    self.publish(goal={"brawler": slot.brawler, "progress": progress, "unchecked": unchecked,
                                       "target": row["push_until"]})
            saved = True
            examples = {**adaptive.examples}
            if self.result_image is not None:
                examples["result"] = self.result_image, {"reason": "Resultado confirmado no Samsung"}
            if self.stage.match_statistics_frame is not None:
                examples["statistics"] = self.stage.match_statistics_frame, self.stage.match_statistics
            if slot.mode == BALL and isinstance(goal_statistics, tuple):
                examples["goal-statistics"] = goal_statistics[1], {
                    "own_goals": score.goals, "score": score.score,
                }
            trophy = getattr(self.stage, "match_trophy_reading", None)
            if trophy is not None and trophy.frame is not None:
                examples["trophy-receipt"] = trophy.frame, {"total_read": trophy.total, "delta_read": trophy.delta}
            self.review.save_replay(entry, examples, proof_times=proof_times)
            state = self.state or (self.runtime.circuit_state if self.circuit else None)
            if not self.collab and state is not None and adaptive.circuit_episode is not None:
                metadata = {key: entry.get(key) for key in ("mode", "brawler", "map", "map_id", "strategy", "game_build",
                            "loadout", "catalog", "statistics_confirmed", "session", "training_round", "result",
                            "trophies_observed", "trophy_delta", "objective_metrics", "attempt_id", "trial",
                            "engine", "policy_version", "combat_features")}
                episode_file = state / "episodes" / f"{entry['attempt_id']}.json"
                adaptive.circuit_episode.save(episode_file, {"source": "device", **metadata},
                                              won=won(slot.mode, entry["result"]), confirmed=True,
                                              combat_trace=adaptive.combat_trace.payload() if adaptive.combat_trace else None,
                                              tactical_samples=getattr(adaptive, "tactical_samples", ()))
            self.publish(last_result=entry["result"], last_trophies=entry["trophy_delta"],
                         last_attempt=entry["attempt_id"], review=summary)
            delta = entry.get("trophy_delta")
            balance = f"{delta:+d} troféus" if type(delta) is int else "saldo pendente"
            runtime_log.log_info("match", f"{slot.brawler} · {slot.mode} · {entry['result']} · {balance}")
        except OSError as exc:
            self.publish(notice="Não foi possível guardar o resultado da partida.")
            self.runtime.request_stop()
            runtime_log.log_warn("match", f"Falha ao guardar a avaliação: {exc}")
        if not self.collab:
            adaptive.record_result(record, power)
        adaptive.finish_match(self.worker.Play)
        if not saved or self.runtime.should_stop() or self.runtime.should_pause():
            return
        if self.circuit and self.campaign.review_due is not None:
            self._review_held()
        if self.prestige is not None:
            self.prestige_replay_result = (slot, entry)
        if not self._play_again(slot, entry):
            self.stage.dismiss_end_screen(use_play_again=False)

    def handle_battle_highlight(self):
        import cv2
        from state_finder import is_in_phone_battle_highlight

        if self.runtime.should_pause() or self.runtime.should_stop():
            return
        frame = self.controller.screenshot()
        if frame is None or not is_in_phone_battle_highlight(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            return
        if self.in_flight is None and self.prestige_replay_result:
            slot, entry = self.prestige_replay_result
            self.prestige_replay_result = None
            if self._play_again_prestige(slot, entry):
                return
        height, width = frame.shape[:2]
        self.controller.click(round(width * .90), round(height * .925))

    def _play_again(self, slot, entry):
        if self.prestige is not None:
            return self._play_again_prestige(slot, entry)
        if self.circuit and getattr(self.campaign, "trial", None):
            return False
        if (not self.circuit and not won(slot.mode, entry["result"]) or self.interrupted() or self.runtime.stopping_at_lobby
                or self.stage.validation_roster_changed or self.stage.last_match_crossed_1000
                or self.stage.requires_brawler_reselection(slot.brawler)):
            return False
        if self.campaign:
            if self.campaign.review_due or self._choose_validation_slot(time.monotonic()) != slot:
                return False
        else:
            if self.custom:
                rows = {brawler.brawler: True for brawler in self.schedule.slots}
                next_slot, _ = self._next_custom_slot(rows, time.monotonic())
                if next_slot != slot:
                    return False
            row = self.schedule.rows[slot] if self.custom else self.stage.brawlers_pick_data[0]
            value, unchecked = queue_progress(row, self.review.rows, slot.mode)
            if unchecked or value >= row["push_until"]:
                return False
        return self._launch(slot, self.event, replay=True)

    def _play_again_prestige(self, slot, entry):
        if (self.mode_trial or self.interrupted() or self.runtime.stopping_at_lobby
                or self.stage.validation_roster_changed or self.stage.last_match_crossed_1000
                or self.stage.requires_brawler_reselection(slot.brawler)
                or self.manual_epoch != self.runtime.manual_epoch
                or self.prestige.next_brawler() != slot.brawler
                or self.event is None or self.event.mode != slot.mode
                or self.prestige_replays >= (6 if self.prestige_adaptive else self.max_prestige_replays)
                or time.monotonic() >= self.prestige_roster_check_at):
            return False
        progress = self.prestige.progress(slot.brawler)
        total = entry.get("prestige_trophies_seen")
        # Use a fresh total from the result screen for the next match's starting evidence.
        if (entry.get("confirmed") is not True or progress.get("promotion")
                or type(total) is not int or total != progress.get("trophies")
                or total >= PRESTIGE_TROPHIES - 40):
            return False
        if self.prestige_adaptive:
            now = time.time()
            available = self.prestige_api.rotation(now)
            timed = available.get(slot.mode)
            if timed and (timed["end"] - now < 30 or (self.event.map_id and timed.get("id")
                          and self.event.map_id != timed["id"])):
                return False
            ranking = self._prestige_ranking(slot.brawler)
            blocked = {mode for mode in ranking.modes if time.monotonic() < self.mode_retry.get(mode, 0)}
            ranked, _ = ranking.order(slot.mode, blocked=blocked)
            if entry.get("prestige_choice") == "test" or ranked[0] != slot.mode:
                return False
        elif slot.mode in underperforming_trophy_events(self.review.rows, slot.brawler):
            return False
        return self._launch(slot, self.event, replay=True)
