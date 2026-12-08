from __future__ import annotations

from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

from adbutils import AdbError

from core.integration import format_state_label, normalize_queue, read_queue_data, save_queue_data
from brawl_ball_catalog import load_catalog
from circuit_rules import EVENTS
from circuit_policy import read_json, save_json
from collab_control import CollabControl
from dashboard_queue import GOAL_KINDS as DASHBOARD_GOALS, active_plan, legacy_plan, validate_plan, with_progress
from gameplay_review import QUALITY_CAMPAIGN, queue_progress, read_records
from gui.hub_state import apply_bot_mode
from phone_collab import player_tag, team_code
from prestige_mode import PRESTIGE_TROPHIES, PrestigeCampaign
from runtime_metrics import delete_metrics, metrics_path_for_pid, read_metrics
from utils import (
    get_brawler_list, load_toml_as_dict, normalize_brawler_name,
    resolve_project_path, save_dict_as_toml, write_state_json,
)

from .battery import BATTERY_INTERVAL, LOW_BATTERY_PERCENT, RESUME_BATTERY_PERCENT, BatteryShutdown, LiveService
from .battery import read_ubuntu_battery
from .shorts_match import ShortsMatch
from .trophies import TrophyPanel


LOG = logging.getLogger(__name__)
MODES = {"showdown-trio": "Combate Triplo", "brawl-ball": "Fute-Brawl"}
GOAL_KINDS = {"trophies-earned": "Saldo de troféus", "wins": "Vitórias confirmadas"}
CONFIG = "cfg/bot_config.toml"


def current_stream_health():
    live_state = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "borabrawl"
    paths = (live_state / "logs/live_health.json", Path(resolve_project_path("logs/live_health.json")))
    for path in dict.fromkeys(paths):
        try:
            health = json.loads(path.read_text(encoding="utf-8"))
            if 0 <= time.time() - health["updated_at"] <= 16:
                return health
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return {}


class Conflict(RuntimeError):
    pass


class GameRun:
    """The existing match loop uses this control in place of the Tk window."""

    def __init__(self, controller, queue, available, preferred_mode="brawl-ball", *, validation=False,
                 resume_charge=False, circuit_room=None, circuit_venue=None, circuit_training=None,
                 battery_allows_launch=None, gameplay_plan=None, training_state=None, training_round=None,
                 field_trials_allowed=None, prestige=None, collab_tag=None):
        self.controller = controller
        self.queue = queue
        self.available = available
        self._lock = threading.Lock()
        self._phase = "starting"
        self._stop = threading.Event()
        self._stop_at_lobby = threading.Event()
        self.lobby_stop_confirmed = False
        self._finish_for_battery = threading.Event()
        self.review_continue = threading.Event()
        self.battery_lobby = False
        self.battery_result_confirmed = True
        self.error = ""
        self.game_state = None
        self.preferred_mode = preferred_mode
        self.validation = validation
        self.resume_charge = resume_charge
        self.circuit_room = circuit_room
        self.circuit_venue = circuit_venue
        self.circuit_training = circuit_training
        self.circuit_state = circuit_training.path if circuit_training else None
        self.battery_allows_launch = battery_allows_launch
        self.gameplay_plan = gameplay_plan
        self.prestige = prestige
        self.collab_control = CollabControl(collab_tag) if collab_tag else None
        self.training_state = training_state
        self.training_round = training_round
        self.training_session = uuid4().hex
        self.field_trials_allowed = field_trials_allowed
        self.lobby_learning = None
        self.lobby_recovery = None
        if training_state is not None:
            from lobby_learning import LobbyLearning
            from lobby_recovery import LobbyRecovery

            self.lobby_learning = LobbyLearning(training_state)
            self.lobby_recovery = LobbyRecovery(training_state)
        self.manual_epoch = 0
        self._verified_roster = ()
        self._roster_epoch = None
        self.gameplay = {}
        self.shorts_match = ShortsMatch()
        self._connection_since = None
        self._connection_retry_at = 0.0
        self._connection_backoff = 15.0
        self._inactive_reload_at = None
        self._relaunch_capture_until = 0.0
        self._missing_game_checks = 0
        self._claw_retry_at = 0.0
        self.resume_after_reward = False
        self._reward_lobby_frame = None
        self.thread = threading.Thread(target=self._play, name="borabrawl-engine", daemon=True)

    @property
    def phase(self):
        with self._lock:
            return self._phase

    def start(self):
        self.controller.set_input_mode("blocked")
        self.thread.start()

    def should_stop(self):
        return self._stop.is_set()

    @property
    def stopping_at_lobby(self):
        return self._stop_at_lobby.is_set()

    def request_stop_at_lobby(self):
        with self._lock:
            if self._phase not in {"starting", "running"}:
                raise Conflict("A parada no lobby precisa de uma sessão em andamento.")
            self._stop_at_lobby.set()
            if self.collab_control:
                self.collab_control.clear()

    def cancel_stop_at_lobby(self):
        with self._lock:
            if not self.lobby_stop_confirmed:
                self._stop_at_lobby.clear()

    def finish_at_lobby(self):
        with self._lock:
            if not self.stopping_at_lobby or self.should_stop():
                return False
            self.lobby_stop_confirmed = True
            self._stop.set()
            self.controller.set_input_mode("blocked")
            self._phase = "stopping"
            return True

    @property
    def finishing_for_battery(self):
        return self._finish_for_battery.is_set()

    def arm_battery_finish(self):
        with self._lock:
            self._finish_for_battery.set()
            if self.collab_control:
                self.collab_control.clear()

    def cancel_battery_finish(self):
        with self._lock:
            self._finish_for_battery.clear()
            self.battery_lobby = False
            self.battery_result_confirmed = True

    def launch_if_allowed(self, launch):
        with self._lock:
            if self._phase != "running" or self._stop.is_set() or self.stopping_at_lobby or self.finishing_for_battery:
                return False
            if self.battery_allows_launch is not None and not self.battery_allows_launch():
                return False
            return launch()

    def should_pause(self):
        return self.phase in {"pausing", "paused"}

    def mark_running(self):
        with self._lock:
            if self._phase == "starting" and self.available.is_set():
                self.controller.set_input_mode("bot")
                self._phase = "running"

    def mark_paused(self):
        with self._lock:
            if self._phase == "pausing" and self.available.is_set():
                self.controller.set_input_mode("manual")
                self.manual_epoch += 1
                self._phase = "paused"

    def pause(self):
        with self._lock:
            if self._phase != "running":
                raise Conflict("A automação precisa estar em execução para pausar.")
            self.controller.set_input_mode("blocked")
            self._phase = "pausing"
            if self.collab_control:
                self.collab_control.clear()

    def resume(self):
        with self._lock:
            if self._phase != "paused" or not self.available.is_set():
                raise Conflict("Aguarde a confirmação da pausa e a conexão com o Samsung.")
            self.controller.set_input_mode("bot")
            self._phase = "running"

    def request_stop(self):
        with self._lock:
            if self._phase != "stopped":
                self._stop.set()
                self.controller.set_input_mode("blocked")
                self._phase = "stopping"
                if self.collab_control:
                    self.collab_control.clear()

    def confirm_game_connection(self):
        if self._connection_since is None:
            return
        self._connection_since = None
        self._connection_retry_at = 0.0
        self._connection_backoff = 15.0
        self._inactive_reload_at = None
        self._relaunch_capture_until = 0.0
        self.gameplay = {**self.gameplay, "notice": ""}

    def inactive_reward_ready(self, now):
        return self._inactive_reload_at is not None and now - self._inactive_reload_at >= 12

    @property
    def waiting_for_relaunch_video(self):
        return bool(self.lobby_recovery and self.lobby_recovery.cover) or time.monotonic() < self._relaunch_capture_until

    def lobby_action(self, state, *, pending=False):
        recovery = self.lobby_recovery
        if recovery is None:
            return "pass"
        now = time.monotonic()
        can_observe_lobby = state == "lobby" and (recovery.cover or recovery.blocked)
        can_touch = self.available.is_set() and not self.should_pause() and not self.should_stop()
        can_recover = can_touch and not self.stopping_at_lobby and not self.finishing_for_battery
        frame = self.controller.latest()
        fresh = frame is not None and 0 <= time.time() - frame.timestamp <= .85
        action = recovery.tick(state, frame_id=frame.number if frame else None, image=frame.game if frame else None,
                               fresh=fresh, safe=can_recover and (not pending or can_observe_lobby), now=now)
        if action == "restart":
            try:
                if not self.controller.is_game_visible() or not self.controller.restart_brawl_stars():
                    recovery.relaunch_failed(now)
            except (AdbError, OSError, RuntimeError):
                recovery.relaunch_failed(now)
            self.controller.release_movement()
            return "hold"
        if action == "back":
            self.controller.android_back()
            return "hold"
        if state == "claw_reward":
            if fresh and can_touch and action in {"handle", "pass"}:
                self._complete_claw_reward(now)
            return "hold"
        return action

    def _complete_claw_reward(self, now):
        if now < self._claw_retry_at:
            return
        self._claw_retry_at = now + 6
        import cv2
        from state_finder import get_phone_claw_release_button, is_in_phone_claw_reward

        self.controller.release_movement()
        deadline = now + 2.8
        previous = None
        taps = 0
        while time.monotonic() < deadline and not self.should_pause() and not self.should_stop():
            frame = self.controller.latest()
            if frame is None or frame.game is None or not 0 <= time.time() - frame.timestamp <= .85:
                return
            if frame.number != previous:
                previous = frame.number
                screen = cv2.cvtColor(frame.game, cv2.COLOR_RGB2BGR)
                if not is_in_phone_claw_reward(screen):
                    return
                button = get_phone_claw_release_button(screen)
                if button is not None and not self.should_pause() and not self.should_stop():
                    if not self.controller.click(*button, delay=.11):
                        return
                    if taps == 0:
                        LOG.info("Toque enviado ao botão de soltar a garra.")
                        deadline = time.monotonic() + 18
                    # On some phones the claw advances only when another touch arrives.
                    taps += 1
                    if taps >= 24:
                        return
                    self._stop.wait(.65)
                    continue
            self._stop.wait(.12)

    def has_returned_to_reward_lobby(self):
        if not self.resume_after_reward or self.phase != "stopped":
            return False
        frame = self.controller.latest()
        if frame is None or frame.game is None or not 0 <= time.time() - frame.timestamp <= .85:
            self._reward_lobby_frame = None
            return False
        previous = self._reward_lobby_frame
        if frame.number == previous:
            return False
        from state_finder import get_state

        if get_state(frame.game) != "lobby":
            self._reward_lobby_frame = None
            return False
        self._reward_lobby_frame = frame.number
        return previous is not None and self.controller.is_game_visible()

    def note_missing_game(self):
        recovery = self.lobby_recovery
        if (recovery is None or recovery.cover or recovery.blocked
                or self.should_pause() or self.should_stop() or self.stopping_at_lobby
                or self.finishing_for_battery or not self.available.is_set()):
            return
        try:
            if self.controller.is_locked() or self.controller.game_process_exists():
                self._missing_game_checks = 0
                return
            self._missing_game_checks += 1
            if self._missing_game_checks < 2:
                return
            self._missing_game_checks = 0
            now = time.monotonic()
            if recovery.prepare_open_after_exit(now):
                if not self.controller.start_brawl_stars_app():
                    recovery.relaunch_failed(now)
        except (AdbError, OSError, RuntimeError):
            if recovery.cover and not recovery.blocked:
                recovery.relaunch_failed(time.monotonic())

    def recover_game_connection(self, state, *, pending_until=0.0, local_retry=False):
        from state_finder import PHONE_CONNECTION_STATES

        if state not in PHONE_CONNECTION_STATES:
            if state == "lobby" or state.startswith("end_"):
                self.confirm_game_connection()
            return False

        if state == "phone_session_conflict":
            self.game_state = state
            if self._connection_since is None:
                self._connection_since = time.monotonic()
            self.gameplay = {**self.gameplay, "notice": (
                "Outro dispositivo está conectado à partida. Feche o jogo nele e toque em Recarregar no Samsung.")}
            return True

        login_error = state == "phone_login_error"
        inactive = state == "phone_inactive"
        self.game_state = state
        self.gameplay = {**self.gameplay, "notice": (
            "O Brawl Stars informou falha no login. A rodada aguarda reconexão." if login_error
            else "O Brawl Stars informou desconexão por inatividade." if inactive
            else "Aguardando o Brawl Stars reconectar.")}
        now = time.monotonic()
        if self._connection_since is None:
            self._connection_since = now
        if inactive and now < pending_until and self._inactive_reload_at is not None:
            return True
        if self.lobby_recovery is not None and not (inactive or login_error and local_retry and not pending_until):
            if pending_until and now >= pending_until and now - self._connection_since >= 45:
                self.lobby_recovery.unresolved_connection(state, now, now - self._connection_since)
            return True
        deadline = (self._connection_since + 5 if inactive else now if self.lobby_recovery is not None
                    else self._connection_since + (10 if login_error else 90))
        if (now < max(self._connection_retry_at, deadline, 0 if login_error or inactive else pending_until)
                or self.should_stop() or self.should_pause() or self.finishing_for_battery):
            return True

        self._connection_retry_at = now + self._connection_backoff
        self._connection_backoff = min(240.0, self._connection_backoff * 2)
        try:
            if login_error or inactive:
                import cv2
                from state_finder import get_phone_inactivity_reload_button, get_phone_login_retry_button

                frame = self.controller.screenshot()
                finder = get_phone_inactivity_reload_button if inactive else get_phone_login_retry_button
                button = finder(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) if frame is not None else None
                if button is not None and self.controller.click(*button):
                    if inactive:
                        self._inactive_reload_at = now
                    LOG.info("Botão de reconexão do Brawl Stars acionado.")
            elif self.lobby_recovery is None:
                self._relaunch_capture_until = now + 30.0
                if self.controller.restart_brawl_stars():
                    LOG.info("Brawl Stars reaberto após a tela de reconexão ficar parada.")
        except (AdbError, OSError, RuntimeError) as exc:
            LOG.warning("Não foi possível tentar reconectar o Brawl Stars: %s", exc)
        return True

    def scan_validation_roster(self, lobby=None):
        from circuit_rules import CIRCUIT, SELECTED
        from lobby_automation import LobbyAutomation, RosterReadError

        lobby = lobby or LobbyAutomation(self.controller, self)
        previous_reporter = lobby.selection_progress
        lobby.selection_progress = lambda notice: setattr(self, "gameplay", {**self.gameplay, "notice": notice})
        lobby.selecting_brawler = True
        previous = self._verified_roster if self._roster_epoch == self.manual_epoch else ()
        options = {"required": SELECTED} if self.circuit_venue else {}
        try:
            try:
                roster = lobby.scan_owned_brawlers(previous=previous, **options)
            except RosterReadError as error:
                if self.should_stop() or self.should_pause() or self.finishing_for_battery:
                    raise
                LOG.warning("Repetindo a conferência do elenco: %s", error)
                roster = lobby.scan_owned_brawlers(previous=previous, **options)
        finally:
            lobby.selecting_brawler = False
            lobby.selection_progress = previous_reporter
        player = getattr(lobby, "inventory_player", "")
        if getattr(self, "training_state", None) is not None and isinstance(player, str) and player:
            # Owned brawlers survive a reset of learning and an OCR pass can miss a card.
            # Match the visible account and exact game build before reusing roster metadata.
            root = self.training_state.parent.parent.parent
            previous_inventory = sorted((root / "archives").glob("circuit-top3-*/data/validation_roster.json"), reverse=True)
            for path in previous_inventory[:4]:
                saved_roster = read_json(path, {})
                if saved_roster.get("player") == player and saved_roster.get("game_build") == self.controller.game_build:
                    roster = tuple(sorted(set(roster) | set(saved_roster.get("brawlers", ()))))
                    break
        verified_roster = roster
        saved = {normalize_brawler_name(row["brawler"]): row for row in self.queue}
        if self.circuit_venue:
            roster = tuple(name for name in SELECTED if name in roster)
            criteria = CIRCUIT
        else:
            criteria = QUALITY_CAMPAIGN
        queue = normalize_queue([{**saved.get(name, {}), "brawler": name, "push_until": 100_000,
                                  "type": "trophies", "automatically_pick": True} for name in roster])
        save_queue_data(queue)
        write_state_json(resolve_project_path("data/validation_roster.json"),
                         {"brawlers": list(verified_roster), "game_build": self.controller.game_build, "criteria": criteria,
                          "player": player if isinstance(player, str) else ""})
        self.queue = queue
        self._verified_roster, self._roster_epoch = verified_roster, self.manual_epoch
        self.gameplay = {**self.gameplay, "notice": f"{len(queue)} brawlers desbloqueados confirmados."}
        return queue

    def scan_prestige_roster(self, lobby=None):
        from lobby_automation import LobbyAutomation, RosterReadError

        lobby = lobby or LobbyAutomation(self.controller, self)
        reporter = lobby.selection_progress
        lobby.selection_progress = lambda notice: setattr(self, "gameplay", {**self.gameplay, "notice": notice})
        lobby.selecting_brawler = True
        try:
            try:
                roster = lobby.scan_owned_brawlers()
            except RosterReadError as error:
                if self.should_stop() or self.should_pause() or self.finishing_for_battery:
                    raise
                LOG.warning("Repetindo a conferência do elenco do Prestígio: %s", error)
                roster = lobby.scan_owned_brawlers()
        finally:
            lobby.selecting_brawler = False
            lobby.selection_progress = reporter
        if not roster or not lobby.inventory_player:
            raise RosterReadError("Não foi possível confirmar a conta e o elenco do Prestígio no Samsung.")
        self.prestige.bind(lobby.inventory_player, roster, read_records(resolve_project_path("logs/gameplay_matches.jsonl")))
        roster_path = resolve_project_path("data/validation_roster.json")
        previous = read_json(roster_path, {})
        inventory = {"brawlers": sorted(roster), "game_build": self.controller.game_build,
                     "player": lobby.inventory_player}
        if previous.get("player") == inventory["player"] and previous.get("game_build") == inventory["game_build"]:
            inventory = {**previous, **inventory}
        if inventory != previous:
            write_state_json(roster_path, inventory)
        for name in lobby.inventory_prestige.intersection(roster):
            self.prestige.observe(name, level=1)
        self.queue = normalize_queue([{"brawler": name, "trophies": self.prestige.progress(name).get("trophies", 0),
                                       "push_until": PRESTIGE_TROPHIES, "type": "trophies", "automatically_pick": True}
                                      for name in roster])
        self.gameplay = {**self.gameplay, "prestige": self.prestige.summary(),
                         "notice": f"{len(roster)} brawlers desbloqueados confirmados."}
        return self.queue

    def _play(self):
        from lobby_automation import InventoryLobbyUnavailable

        try:
            from main import pyla_main

            with self._lock:
                if self.should_stop():
                    return
                self.controller.ensure_silent()
                if not self.controller.is_brawl_stars_running() and not self.controller.open_game():
                    raise RuntimeError("Desbloqueie o Samsung para abrir o Brawl Stars.")
            self.controller.game_build = self.controller.read_game_build()
            if self.lobby_learning is not None:
                self.lobby_learning.bind(self.controller.game_build, self.controller.width, self.controller.height)
            if self.circuit_room is not None and self.controller.game_build != self.circuit_room.build:
                raise RuntimeError("A versão do jogo não corresponde à sala de teste configurada.")
            for _ in range(60):
                if self.should_stop():
                    return
                frame, _ = self.controller.get_latest_frame()
                if frame is not None:
                    break
                self._stop.wait(0.15)
            else:
                raise RuntimeError("Aguarde o jogo aparecer em paisagem no Samsung.")
            if self.validation:
                self.mark_running()
                self.scan_validation_roster()
            elif self.prestige is not None:
                self.mark_running()
                self.scan_prestige_roster()
            pyla_main(self.queue, managed=self)
        except InventoryLobbyUnavailable as exc:
            self.error = str(exc)
            recovery = self.lobby_recovery
            self.resume_after_reward = bool(recovery and recovery.screen == "claw_reward" and not self.should_stop()
                                            and not self.should_pause() and not self.stopping_at_lobby
                                            and not self.finishing_for_battery)
            if self.resume_after_reward:
                if recovery.cover and not recovery.blocked:
                    recovery.relaunch_failed(time.monotonic())
                self.error = "O Brawl Stars não concluiu a recompensa da máquina de garra."
                self.gameplay = {**self.gameplay, "notice": "Aguardando a saída da máquina de garra para retomar o circuito."}
            LOG.warning("Conferência do elenco interrompida: %s", exc)
        except Exception as exc:
            LOG.exception("Falha na automação")
            self.error = str(exc) or "A automação parou. Consulte o journal do serviço."
        finally:
            with self._lock:
                if self.collab_control:
                    self.collab_control.clear()
                self.controller.set_input_mode("manual" if self.available.is_set() else "blocked")
                self._phase = "stopped"


class Session:
    def __init__(self, controller, *, live_service=None, validation=False, circuit=False, circuit_room=None,
                 circuit_matchmaking=False, dashboard=False):
        self.controller = controller
        self.available = threading.Event()
        self.closing = threading.Event()
        self._lock = threading.RLock()
        self._phone_lifecycle = threading.Lock()
        self._control_revision = uuid4().hex
        self._selection_pending = False
        self._phone = "connecting"
        self._detail = "Procurando o Samsung pela USB."
        self._game_opened = False
        self._silenced = False
        self.circuit_venue = circuit_room.name if circuit_room else "samsung-usb-matchmaking" if circuit_matchmaking else None
        self._standby = bool(circuit and not self.circuit_venue)
        self._battery = None
        self._battery_read_at = None
        self._next_battery_at = 0.0
        self._capture_sample = None
        self._capture_fps = None
        self._shutdown = None
        self._shutdown_state = ""
        self._live_service = live_service if live_service is not None else LiveService()
        self.circuit, self.circuit_room = circuit, circuit_room
        self.dashboard = dashboard
        self._profile = "circuit" if circuit else "queue"
        self.validation = validation or circuit
        self._circuit_start = bool(circuit and self.circuit_venue)
        self.circuit_training = None
        self._charge_path = Path(resolve_project_path("data/validation_charge.json"))
        self._charge_wait = (self.validation or dashboard) and self._charge_path.is_file()
        self._plan_path = Path(resolve_project_path("data/gameplay_plan.json"))
        self._prestige_path = Path(resolve_project_path("data/prestige.json"))
        self._collab_path = self._prestige_path.with_name("collab.json")
        self._collab_tag = None
        try:
            stored_collab = read_json(self._collab_path, {})
            if isinstance(stored_collab, dict) and stored_collab.get("tag"):
                self._collab_tag = player_tag(stored_collab["tag"])
        except (ValueError, OSError):
            LOG.warning("Não foi possível ler a configuração do Player Tag do Collab.")
        self.trophy_panel = TrophyPanel(self._prestige_path.parent.parent)
        self._live_checked_at = 0.0
        self._encoder_status = "inactive"
        self._charge_resume = False
        self._charge_ready = False
        self._charge_exit_frame = None
        if self._charge_wait:
            try:
                charge = json.loads(self._charge_path.read_text(encoding="utf-8"))
                self._charge_resume = charge.get("resume") is True
                if dashboard:
                    self._profile = charge.get("profile", self._profile)
            except (OSError, ValueError, AttributeError):
                LOG.warning("Não foi possível ler a retomada da reserva de bateria.")
            self._standby = True
        self._saved_validation = None
        if dashboard or circuit:
            from circuit_campaign import saved_circuit_progress
            from .circuit_training import CircuitTraining

            history = resolve_project_path("logs/gameplay_matches.jsonl")
            store = Path(resolve_project_path("data/circuit"))
            if dashboard:
                from .trainer import TrainingClient

                self.circuit_training = TrainingClient(store)
            else:
                root = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "borabrawl"
                self.circuit_training = CircuitTraining(store, history, live_root=root)
            self._saved_validation = saved_circuit_progress(history, self.circuit_venue,
                                                            self.circuit_training.path)
            if circuit and not dashboard and self._saved_validation["done"] == self._saved_validation["total"]:
                self._standby, self._circuit_start = True, False
                self._detail = "Todas as séries do circuito foram confirmadas."
            elif circuit and not self.circuit_venue:
                self._detail = "Circuito em modo de treino offline."
        elif validation:
            from validation_campaign import saved_progress

            self._saved_validation = saved_progress(resolve_project_path("logs/gameplay_matches.jsonl"))
        self.run = None
        self.metrics = metrics_path_for_pid(os.getpid())
        legacy = get_brawler_list()
        combat = load_catalog()
        configured = {profile.id for name in legacy if (profile := combat.get(name))}
        self.catalog = sorted([*legacy, *(profile.name for profile in combat.roster() if profile.id not in configured)],
                              key=str.casefold)
        self._brawlers = {normalize_brawler_name(name): name for name in self.catalog}

    def _unavailable(self, state, detail):
        self.available.clear()
        with self._lock:
            self._phone, self._detail = state, detail
            if state in {"offline", "unauthorized", "missing"}:
                self._battery = None
            if self.run and not (state == "connecting" and self.run.waiting_for_relaunch_video):
                if ((self.circuit_venue and (not self.dashboard or self._profile == "circuit")
                     or self._profile == "collab" and self._collab_tag)
                        and self.run.phase in {"starting", "running"}
                        and not self.run.should_stop() and not self.run.stopping_at_lobby
                        and state in {"offline", "unauthorized", "missing", "locked", "connecting", "error"}
                        and not self.closing.is_set() and not self._charge_wait):
                    self._circuit_start = True
                self.run.request_stop()
            self.controller.set_input_mode("blocked")

    def refresh_phone(self):
        with self._phone_lifecycle:
            self._refresh_phone()

    def _refresh_phone(self):
        if self.closing.is_set():
            return
        usb = self.controller.usb_state()
        if usb != "device":
            messages = {
                "unauthorized": "Autorize a depuração USB na tela do Samsung.",
                "offline": "Conecte o Samsung por USB ao Dell.",
            }
            self._unavailable(usb, messages.get(usb, "Aguardando o ADB reconhecer o Samsung."))
            self._game_opened = False
            self._silenced = False
            if self.controller.capturing or self.controller.latest():
                self.controller.close()
            return
        with self._lock:
            if self._standby:
                self._phone = "standby"
                if self.circuit and not self.circuit_venue and not self._silenced:
                    try:
                        self.controller.ensure_silent()
                        self._silenced = True
                    except (AdbError, OSError, RuntimeError):
                        LOG.warning("Não foi possível verificar o silêncio do Samsung em espera.")
                return
        try:
            try:
                self.controller.ensure_silent()
            except Exception:
                self._silenced = False
                raise
            self._silenced = True
            if not self._game_opened:
                self.controller.remember_display()
                self.controller.wake()
                self._game_opened = self.controller.open_game()
            elif (self._profile == "collab" and self._circuit_start and not self._charge_wait
                  and not self.controller.game_process_exists()):
                # Android can kill the game while USB capture stays connected.
                self._game_opened = self.controller.open_game()
            if not self._game_opened or self.controller.is_locked():
                self._unavailable("locked", "Desbloqueie o Samsung para continuar.")
                if self.controller.capturing:
                    self.controller.close()
                return
            if not self.controller.capture_ready():
                self._unavailable("connecting", "Conectando o vídeo do Samsung.")
                self.controller.start_capture()
            if not self.controller.ensure_display_dark():
                self._unavailable("connecting", "Aguardando vídeo ativo com a tela física apagada ou no brilho mínimo.")
                return
            with self._lock:
                if self.closing.is_set():
                    return
                returning_from_relaunch = self._phone == "connecting" and self.run and self.run.phase == "running"
                self.available.set()
                self._phone, self._detail = "ready", "Samsung conectado. Silêncio total ativo."
                if self._shutdown_state != "stopping":
                    if returning_from_relaunch:
                        self.controller.set_input_mode("bot")
                    elif not self.run or self.run.phase == "stopped":
                        self.controller.set_input_mode("manual")
                if (self._charge_wait and self._charge_ready and self._charge_resume and self._shutdown is None
                        and (not self.run or self.run.phase == "stopped")):
                    self._start_run(resume_charge=True)
                    self._clear_charge_wait()
                    self._circuit_start = False
                elif (self._circuit_start and not self._charge_wait and self._circuit_can_queue()
                      and (not self.run or self.run.phase == "stopped")):
                    self._start_run()
                    self._circuit_start = False
                elif (self.run and getattr(self.run, "resume_after_reward", False) and not self._charge_wait
                      and self._shutdown is None and self._circuit_can_queue()
                      and self.run.has_returned_to_reward_lobby()):
                    self._start_run()
        except Exception as exc:
            message = str(exc) or "Falha ao preparar o Samsung."
            if message != self._detail:
                LOG.warning("Samsung: %s", message)
            self._unavailable("error", message)

    def refresh_battery(self):
        if self.closing.is_set():
            return
        now = time.monotonic()
        self._refresh_live_state(now)
        if now >= self._next_battery_at:
            self._next_battery_at = now + BATTERY_INTERVAL
            sample = self.controller.read_battery()
            with self._lock:
                self._battery = sample
                self._battery_read_at = now if sample else None
                if ((self.validation or self.dashboard) and sample is not None
                        and self.run and self.run.phase != "stopped"):
                    if sample.percent < LOW_BATTERY_PERCENT:
                        if not self._charge_wait:
                            self._hold_for_charge(resume=True)
                        self.run.arm_battery_finish()
                elif self._circuit_start and sample is not None and sample.percent < LOW_BATTERY_PERCENT:
                    if not self._charge_wait:
                        self._hold_for_charge(resume=True)
            if sample is not None and sample.percent < LOW_BATTERY_PERCENT and self._shutdown is None:
                current = self._live_service.inspect()
                if current and current[0] == "active" and current[1]:
                    with self._lock:
                        self._shutdown = BatteryShutdown(current[1], now)
                        self._shutdown_state = "finishing"
                        if self.run:
                            self.run.arm_battery_finish()
                    LOG.warning("Bateria em %d%%. Encerramento da live solicitado.", sample.percent)
        if self._shutdown is not None:
            self._advance_battery_shutdown(now)
        if (self.validation or self.dashboard) and self._charge_wait:
            self._advance_validation_charge(now)
        if self.circuit_training is not None:
            run = self.run
            playing = bool(run and run.phase == "running" and run.game_state == "match")
            sample = (run.gameplay.get("reaction_live") or {}) if playing else {}
            fresh_capture = self._sample_capture_rate(now)
            validation = (run.gameplay.get("validation") if run else None) or self._saved_validation
            completed = validation["done"] == validation["total"] and (
                not run or run.phase == "stopped" or self.dashboard and run.game_state == "lobby")
            connection = self.available.is_set() and fresh_capture
            if self.dashboard:
                processed_fps = (read_metrics(self.metrics) or {}).get("feed_fps") if playing else None
                self.circuit_training.tick(playing=playing, fps=self._capture_fps, processed_fps=processed_fps,
                                           p95=sample.get("p95"), connected=connection,
                                           live=self._encoder_status in {"active", "activating"},
                                           phone_busy=bool(run and run.phase in {"starting", "running", "pausing"}))
            else:
                self.circuit_training.tick(playing=playing, fps=self._capture_fps, p95=sample.get("p95"),
                                           connected=connection, complete=completed)
            self.circuit_training.checkpoint(phone=self._phone, battery=self._battery.percent if self._battery else None,
                                             phase="complete" if completed else run.phase if run else "standby",
                                             validation=validation, venue=bool(self.circuit_venue),
                                             last_match=run.gameplay.get("last_attempt") if run else None,
                                             note=run.gameplay.get("notice") or self._detail if run else self._detail)

    def _sample_capture_rate(self, now):
        frame = self.controller.latest()
        if not frame or frame.game is None:
            self._capture_sample = self._capture_fps = None
            return False
        sample = self._capture_sample
        if sample is None or sample[0] != frame.geometry:
            self._capture_sample = (frame.geometry, frame.number, now)
            self._capture_fps = None
        elif now - sample[2] >= .8:
            self._capture_fps = (frame.number - sample[1]) / (now - sample[2])
            self._capture_sample = (frame.geometry, frame.number, now)
        return time.time() - frame.timestamp <= 1.0

    def _circuit_can_queue(self):
        sample, read_at = self._battery, self._battery_read_at
        return (self.available.is_set() and sample is not None and read_at is not None
                and time.monotonic() - read_at < 2 * BATTERY_INTERVAL and sample.percent >= LOW_BATTERY_PERCENT)

    def _hold_for_charge(self, *, resume):
        write_state_json(self._charge_path, {"resume": resume, "profile": self._profile})
        self._charge_wait, self._charge_resume, self._charge_ready = True, resume, False

    def _clear_charge_wait(self):
        self._charge_path.unlink(missing_ok=True)
        self._charge_wait = self._charge_resume = self._charge_ready = False
        self._charge_exit_frame = None
        if self._shutdown_state == "ended":
            self._shutdown_state = ""

    def _battery_sample_is_fresh(self, now):
        return (self._battery is not None and self._battery_read_at is not None
                and now - self._battery_read_at < 2 * BATTERY_INTERVAL)

    def _advance_validation_charge(self, now):
        with self._lock:
            run = self.run
            at_lobby = run is None or run.phase == "stopped" or run.battery_lobby
            self._charge_ready = (self._battery_sample_is_fresh(now)
                                  and self._battery.percent >= RESUME_BATTERY_PERCENT)
            finish_run = bool(run and run.battery_lobby and run.phase not in {"stopped", "stopping"})
            live_ending = self._shutdown is not None
            park = not live_ending and not self._standby and at_lobby and (finish_run or not self._charge_ready)
            if not live_ending and self._standby and self._charge_ready and self._charge_resume:
                self._standby = False
        if park:
            self._park_phone_after_battery()
        elif (run and run.phase == "paused" and self.available.is_set()
              and (not live_ending or self._shutdown_state != "stopping")):
            self._resume_paused_result_for_charge(run)

    def _resume_paused_result_for_charge(self, run):
        from state_finder import get_state

        frame = self.controller.latest()
        if not frame or frame.game is None or not 0 <= time.time() - frame.timestamp <= 3:
            return
        previous = self._charge_exit_frame
        if previous and previous[1] == frame.number:
            return
        state = get_state(frame.game)
        self._charge_exit_frame = (state, frame.number)
        if previous and previous[0] == state and state and (state == "lobby" or state.startswith("end_")):
            try:
                run.resume()
            except Conflict:
                pass

    def _advance_battery_shutdown(self, now):
        pending = self._shutdown
        state = self._live_service.inspect()
        if state is None:
            return
        if state[1] and state[1] != pending.pid:
            with self._lock:
                if self._charge_wait and state[0] in {"active", "activating", "deactivating"}:
                    self._shutdown = BatteryShutdown(state[1], now)
                    self._shutdown_state = "finishing"
                    return
                if self.run:
                    self.run.cancel_battery_finish()
                    if self.available.is_set() and self.run.phase == "paused":
                        self.controller.set_input_mode("manual")
                self._shutdown = None
                self._shutdown_state = ""
                self._next_battery_at = 0
            return
        encoder_ended = not state[1] and state[0] in {"inactive", "failed"}
        if pending.stopping:
            if encoder_ended:
                self._park_phone_after_battery(live_ended=True)
            return
        if now - pending.requested_at < 5:
            return
        frame = self.controller.latest()
        fresh = frame and frame.game is not None and 0 <= time.time() - frame.timestamp < 4
        if fresh:
            pending.last_video_at = now
        run = self.run
        parked = bool(run and run.battery_lobby and fresh)
        if fresh and not parked and (not run or run.phase in {"stopped", "paused"}):
            from state_finder import get_state

            if pending.last_frame != frame.number:
                pending.last_frame = frame.number
                visible = get_state(frame.game)
                pending.lobby_frames = pending.lobby_frames + 1 if visible == "lobby" else 0
            parked = pending.lobby_frames >= 2
        lost_video = now - pending.last_video_at >= 30
        if not (parked or lost_video):
            return
        if encoder_ended:
            self._park_phone_after_battery(live_ended=True)
            return
        pending.requested_at = now
        if state[0] == "deactivating" or self._live_service.stop():
            pending.stopping = True
            with self._lock:
                self._shutdown_state = "stopping"
                self.controller.set_input_mode("blocked")
            confirmed = parked and (not run or run.battery_result_confirmed)
            LOG.warning("Bateria baixa · parando o encoder · %s.",
                        "lobby confirmado" if confirmed else "último resultado sem confirmação")
        else:
            LOG.error("Não foi possível solicitar a parada do encoder por bateria baixa.")

    def _park_phone_after_battery(self, *, live_ended=False):
        with self._phone_lifecycle:
            with self._lock:
                charging = self.validation and self._charge_wait
                self.available.clear()
                self._standby = True
                self._game_opened = False
                self._phone = "standby"
                self.controller.set_input_mode("blocked")
                if self.run:
                    if charging:
                        self._saved_validation = self.run.gameplay.get("validation", self._saved_validation)
                    self.run.request_stop()
            detail = ("Campanha em espera até 80% de bateria." if charging
                      else "Brawl Stars fechado após encerrar a live por bateria baixa.")
            try:
                self.controller.close_game()
            except (AdbError, OSError, RuntimeError):
                detail = "Não foi possível confirmar o fechamento do Brawl Stars."
                LOG.warning(detail)
            finally:
                try:
                    self.controller.close()
                finally:
                    with self._lock:
                        self._detail = detail
                        if live_ended:
                            self._shutdown_state = "ended"
                            self._shutdown = None

    def _refresh_live_state(self, now):
        if self.dashboard and now - self._live_checked_at >= 3:
            self._live_checked_at = now
            encoder = self._live_service.inspect()
            self._encoder_status = encoder[0] if encoder else "unavailable"

    def _operations_status(self):
        if not self.dashboard:
            return None
        state = self.circuit_training.path.parent.parent.parent
        config = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "borabrawl"
        backup = read_json(state / "backup-status.json", {})
        alerts = read_json(state / "alert-status.json", {})
        codex = read_json(self.circuit_training.path / "lobby-codex.json", {})
        recovery = getattr(self.run, "lobby_recovery", None)
        learning = getattr(self.run, "lobby_learning", None)
        health = recovery.status() if recovery else {"recent": read_json(self.circuit_training.path / "lobby_incidents.json", [])[-8:]}
        return {**health, "last_action": learning.last_confirmed if learning else None,
                "telegram": alerts.get("state", "ready") if (config / "telegram.json").is_file() else "unpaired",
                "codex": {key: codex.get(key) for key in ("phase", "summary", "at")},
                "backup": {key: backup.get(key) for key in ("state", "commit", "confirmed_at")}}

    def status(self, *, compact=False):
        self._refresh_live_state(time.monotonic())
        with self._lock:
            phase = self.run.phase if self.run else "stopped"
            metrics = (read_metrics(self.metrics) or {}) if phase in {"running", "paused"} else {}
            battery = self._battery if (self._battery_read_at is not None
                                        and time.monotonic() - self._battery_read_at < 2 * BATTERY_INTERVAL) else None
            gameplay = dict(self.run.gameplay) if self.run else {}
            if compact:
                gameplay = {key: gameplay[key] for key in (
                    "brawler", "mode", "map", "notice", "last_result", "prestige", "goal",
                ) if key in gameplay}
            elif self._saved_validation:
                gameplay.setdefault("validation", self._saved_validation)
            if self.run and getattr(self.run, "collab_control", None):
                gameplay["collab"] = self.run.collab_control.status()
            circuit = None
            if not compact and self.circuit_training is not None:
                circuit = {"venue_ready": bool(self.circuit_venue), "training": self.circuit_training.status()}
            display = getattr(self.controller, "display_state", "pending")
            live = current_stream_health()
            if self.dashboard:
                live = {"state": self._encoder_status, **live}
            health = self._operations_status()
            return {
                "phone": self._phone,
                "detail": self._detail,
                "phase": phase,
                "control_revision": self.control_revision(),
                "selection_pending": self._selection_pending,
                "control": (self.available.is_set() and phase in {"stopped", "paused"}
                            and self._shutdown_state != "stopping" and not self._charge_wait),
                "silenced": self._silenced,
                "error": self.run.error if self.run else "",
                "ips": metrics.get("ips"),
                "game_state": format_state_label(self.run.game_state) if self.run and self.run.game_state else None,
                "feed_fps": metrics.get("feed_fps"),
                "capture_fps": self._capture_fps,
                "match_intent": (metrics.get("session") or {}).get("match_intent", ""),
                "ball_strategy": (metrics.get("session") or {}).get("ball_strategy", ""),
                "gameplay": gameplay,
                "lobby_health": health,
                "account_trophies": self.trophy_panel.total(),
                "circuit": circuit,
                "live": live,
                "profile": self._profile,
                "collab_configured": self._collab_tag is not None,
                "battery": asdict(battery) if battery else None,
                "ubuntu_battery": read_ubuntu_battery(),
                "battery_shutdown": self._shutdown_state,
                "battery_wait": {"target": RESUME_BATTERY_PERCENT, "ready": self._charge_ready,
                                 "resume": self._charge_resume} if self._charge_wait else None,
                "display": display if isinstance(display, str) else "pending",
            }

    def setup(self):
        cfg = load_toml_as_dict(CONFIG)
        mode = "brawl-ball" if self.validation or cfg.get("gamemode") == "brawlball" else "showdown-trio"
        queue = read_queue_data()
        if self.dashboard:
            plan = self._dashboard_plan(mode)
            plan = with_progress(plan, self.trophy_panel.records())
            roster = read_json(self.circuit_training.path / "official_api.json", {})
            verified = self._known_roster(roster)
            catalog = load_catalog()
            unlocked = (name for name in self.catalog if not verified or normalize_brawler_name(name) in verified)
            display_names = sorted([profile.name if (profile := catalog.get(name)) else name for name in unlocked],
                                   key=str.casefold)
            return {**plan, "modes": {key: spec.title for key, spec in EVENTS.items()}, "brawlers": display_names,
                    "roster_verified": bool(verified), "rotation": roster.get("rotation", []),
                    "training_brawlers": self._training_roster(verified),
                    "profile": self._profile, "circuit": self.circuit, "goal_kinds": DASHBOARD_GOALS}
        if not self.validation and any(row.get("goal_id") for row in queue):
            records = read_records(resolve_project_path("logs/gameplay_matches.jsonl"))
            for row in queue:
                row["progress"], row["unchecked"] = queue_progress(row, records, mode)
        modes = MODES
        if self.circuit:
            modes = {mode: spec.title for mode, spec in EVENTS.items()}
        return {
            "mode": mode,
            "modes": modes,
            "brawlers": self.catalog,
            "queue": queue,
            "rotation": self.validation,
            "validation": self.validation,
            "circuit": self.circuit,
            "goal_kinds": GOAL_KINDS,
        }

    def _dashboard_plan(self, preferred=None):
        saved = read_json(self._plan_path)
        if saved is not None:
            return saved
        if preferred is None:
            cfg = load_toml_as_dict(CONFIG)
            preferred = "brawl-ball" if cfg.get("gamemode") == "brawlball" else "showdown-trio"
        legacy_root = Path(resolve_project_path("data/circuit")).parent.parent.parent
        old = read_queue_data(legacy_root / "data/latest_brawler_data.json")
        if not old:
            return legacy_plan(preferred, read_queue_data())
        old_cfg = legacy_root / CONFIG
        if old_cfg.is_file():
            preferred = "brawl-ball" if load_toml_as_dict(str(old_cfg)).get("gamemode") == "brawlball" else "showdown-trio"
        plan = legacy_plan(preferred, old)
        history = read_records(legacy_root / "logs/gameplay_matches.jsonl")
        for row in plan["queue"]:
            if row["goal_kind"] == "wins" and not row["goal_id"].startswith("legacy-"):
                row["legacy_progress"] = queue_progress(row, history, preferred)[0]
        return plan

    def _known_roster(self, roster):
        names = roster.get("roster", {})
        if names and time.time() - roster.get("updated_at", 0) <= 420:
            return set(names)
        saved = read_json(resolve_project_path("data/validation_roster.json"), {})
        names = saved.get("brawlers", [])
        return {normalize_brawler_name(name) for name in names if isinstance(name, str)}

    @staticmethod
    def _training_roster(verified):
        catalog = load_catalog()
        return {name: profile.name for name in verified if (profile := catalog.get(name)) is not None}

    def _require_stopped(self):
        if self.closing.is_set() or (self.run and self.run.phase != "stopped"):
            raise Conflict("Pare a automação para editar o plano de partidas.")

    def show_game(self, _):
        with self._lock:
            if self._shutdown is not None:
                raise Conflict("Aguarde o encerramento da live por bateria baixa.")
            if self._charge_wait:
                if not self._charge_ready:
                    raise Conflict("Aguarde o Samsung carregar até 80%.")
                self._clear_charge_wait()
            if self._standby and not self.closing.is_set():
                self._standby = False
                self._shutdown_state = ""
                return {"opened": True}
            if self.closing.is_set() or not self.available.is_set():
                raise Conflict("Aguarde a conexão do Samsung antes de abrir o jogo.")
            if self.controller.is_game_visible():
                self.controller.ensure_silent()
            elif not self.controller.open_game():
                raise Conflict("Desbloqueie o Samsung para abrir o Brawl Stars.")
            self._game_opened = True
            self._silenced = True
        return {"opened": True}

    def save_setup(self, payload):
        with self._lock:
            self._require_stopped()
            if self.dashboard:
                plan = validate_plan(payload, self._dashboard_plan(), self._brawlers)
                save_json(self._plan_path, plan)
                self._control_revision = uuid4().hex
                return self.setup()
            if self.circuit:
                raise Conflict("O circuito usa a matriz fixa de três brawlers por evento.")
            mode = payload.get("mode")
            if mode not in MODES:
                raise ValueError("Escolha um modo inicial disponível.")
            queue = payload.get("queue")
            if not isinstance(queue, list) or len(queue) > 200 or any(not isinstance(row, dict) for row in queue):
                raise ValueError("A fila de brawlers é inválida.")
            previous = self.setup()
            known = {normalize_brawler_name(row["brawler"]): row for row in previous["queue"]}
            prepared = []
            seen = set()
            for row in queue:
                name = normalize_brawler_name(str(row.get("brawler", "")))
                if name not in self._brawlers or not 1 <= int(row.get("push_until", 0)) <= 100_000:
                    raise ValueError("Escolha um brawler e uma meta positiva para cada item.")
                if name in seen:
                    raise ValueError("Use uma meta por brawler na fila.")
                seen.add(name)
                if int(row.get("trophies", 0)) < 0 or int(row.get("wins", 0)) < 0:
                    raise ValueError("Troféus e vitórias precisam ser positivos ou zero.")
                old = known.get(name, {})
                kind = row.get("goal_kind")
                if kind is not None and kind not in GOAL_KINDS:
                    raise ValueError("Escolha saldo de troféus ou vitórias confirmadas.")
                if kind is None and (not old or old.get("goal_kind")):
                    kind = "wins" if row.get("type") == "wins" else "trophies-earned"
                saved = {"brawler": name, "push_until": int(row["push_until"]), "automatically_pick": True,
                         "trophies": old.get("trophies", row.get("trophies", 0)),
                         "wins": old.get("wins", row.get("wins", 0)), "win_streak": old.get("win_streak", 0),
                         "type": "wins" if kind == "wins" else "trophies" if kind else old["type"]}
                if kind:
                    goal = old.get("goal_id") if kind == old.get("goal_kind") and mode == previous["mode"] else None
                    saved.update(goal_kind=kind, goal_id=goal or uuid4().hex)
                prepared.append(saved)
            cfg = dict(load_toml_as_dict(CONFIG))
            apply_bot_mode(cfg, mode)
            if mode == "showdown-trio":
                cfg["current_playstyle"] = "team_showdown.pyla"
            cfg["showdown_playstyle_mode"] = "follow"
            save_dict_as_toml(cfg, CONFIG)
            save_queue_data(normalize_queue(prepared))
            return self.setup()

    def _start_run(self, *, resume_charge=False):
        self._control_revision = uuid4().hex
        setup = self.setup()
        queue = setup["queue"]
        if not queue and not self.validation and self._profile == "queue":
            raise ValueError("Adicione pelo menos um brawler à fila.")
        if self.dashboard:
            is_circuit = self._profile == "circuit"
            is_collab = self._profile == "collab"
            prestige = PrestigeCampaign(self._prestige_path) if self._profile == "prestige" else None
            plan = None if is_circuit or is_collab or prestige is not None else active_plan(self._dashboard_plan())
            rows = list({row["brawler"]: row for row in plan["queue"]}.values()) if plan else read_queue_data()
            if is_collab:
                if not self._collab_tag:
                    raise Conflict("Vincule o BOT 1 no Telegram com /collab configurar #TAG.")
                last = self.run.gameplay.get("brawler") if self.run else None
                name = last if last in self._brawlers else rows[0]["brawler"] if rows else "shelly"
                rows = [{"brawler": name, "type": "trophies", "push_until": 1000, "automatically_pick": True}]
            self.circuit = self.validation = is_circuit
            self.run = GameRun(
                self.controller, normalize_queue(rows), self.available, setup["mode"], validation=is_circuit,
                resume_charge=resume_charge, circuit_room=self.circuit_room if is_circuit else None,
                circuit_venue=self.circuit_venue if is_circuit else None,
                circuit_training=self.circuit_training if is_circuit else None, battery_allows_launch=self._circuit_can_queue,
                gameplay_plan=plan, training_state=self.circuit_training.path,
                training_round=self.circuit_training.round["id"], field_trials_allowed=self._field_trials_allowed,
                prestige=prestige, collab_tag=self._collab_tag if is_collab else None)
            self.run.start()
            return
        if self.validation and self.run:
            self._saved_validation = self.run.gameplay.get("validation", self._saved_validation)
        delete_metrics(self.metrics)
        circuit = (dict(circuit_room=self.circuit_room, circuit_venue=self.circuit_venue, circuit_training=self.circuit_training,
                        battery_allows_launch=self._circuit_can_queue) if self.circuit else {})
        self.run = GameRun(self.controller, queue, self.available, setup["mode"],
                           validation=self.validation, resume_charge=resume_charge, **circuit)
        self.run.start()

    def _field_trials_allowed(self):
        state = self._live_service.inspect()
        return state is not None and state[0] == "inactive" and not self._charge_wait and not self.closing.is_set()

    def control_revision(self):
        phase = self.run.phase if self.run else "stopped"
        return f"{self._control_revision}:{phase}:{self._charge_wait}"

    def configure_collab(self, payload):
        tag = player_tag(payload.get("tag"))
        with self._lock:
            if not self.dashboard or self.closing.is_set() or self._selection_pending:
                raise Conflict("Aguarde a operação atual do painel.")
            if payload.get("revision") != self.control_revision():
                raise Conflict("A sessão mudou. Envie o comando novamente.")
            if (self._profile == "collab" and (self._circuit_start or self._charge_resume
                    or self.run and self.run.phase != "stopped")):
                raise Conflict("Encerre o Collab antes de trocar a conta vinculada.")
            write_state_json(self._collab_path, {"tag": tag})
            self._collab_tag = tag
            self._control_revision = uuid4().hex
            return {"configured": True}

    def pending_collab(self):
        with self._lock:
            run = self.run
            if (self._profile != "collab" or not run or not run.collab_control or run.phase != "running"
                    or run.stopping_at_lobby or run.finishing_for_battery or not self.available.is_set()):
                return {}
            current = run.collab_control.status(private=True)
            return {key: current[key] for key in ("pending", "notification", "in_team") if key in current} | {
                "revision": self.control_revision()}

    def authorize_collab_room(self, payload):
        code = team_code(payload.get("code"))
        with self._lock:
            run = self.run
            if (self._profile != "collab" or not run or not run.collab_control or run.phase not in {"running", "paused"}
                    or run.stopping_at_lobby or run.finishing_for_battery or not self.available.is_set()):
                raise Conflict("Inicie o Collab para autorizar uma equipe.")
            if payload.get("revision") != self.control_revision():
                raise Conflict("A sessão mudou. Confira o código e envie novamente.")
            run.collab_control.expect_room(code)
            return {"received": True}

    def confirm_collab(self, payload):
        with self._lock:
            pending = self.pending_collab()
            if (not pending.get("pending") or payload.get("revision") != pending["revision"] or
                    not self.run.collab_control.decide(payload.get("id"), payload.get("decision"))):
                raise Conflict("Este pedido expirou, já foi respondido ou saiu da tela.")
            return {"received": True}

    def select_gameplay(self, payload):
        profile, choice = payload.get("profile"), payload.get("selection")
        actions = {"queue": "start", "prestige": "start-prestige", "circuit": "start-circuit", "collab": "start-collab"}
        if profile not in actions or (profile == "queue" and choice not in {*EVENTS, "rotation", "saved"}):
            raise ValueError("Escolha um perfil e um evento válidos.")
        with self._lock:
            if not self.dashboard or self.closing.is_set() or self._selection_pending:
                raise Conflict("Aguarde a operação atual do painel.")
            if payload.get("revision") != self.control_revision():
                raise Conflict("A sessão mudou. Abra o menu e confirme novamente.")
            if profile == "collab" and not self._collab_tag:
                raise Conflict("Vincule o BOT 1 no Telegram com /collab configurar #TAG.")
            previous = self._dashboard_plan() if profile == "queue" else None
            selected = previous
            if profile == "queue" and choice != "saved":
                selected = {**previous, "strategy": "rotation" if choice == "rotation" else "single",
                            "mode": previous["mode"] if choice == "rotation" else choice}
            if selected:
                rows = with_progress(active_plan(selected), self.trophy_panel.records())["queue"]
                if not rows:
                    raise Conflict("Adicione uma meta para esse evento no painel.")
                if not any(row["progress"] < row["push_until"] or row["unchecked"] for row in rows):
                    raise Conflict("A fila escolhida já concluiu todas as metas.")
            if profile == "circuit" and not self.circuit_venue:
                raise Conflict("O circuito está em modo de treino offline.")
            run = self.run
            if not run or run.phase == "stopped":
                return self._start_selection(actions[profile], previous, selected)
            if run.stopping_at_lobby:
                raise Conflict("Já existe uma parada solicitada para o lobby.")
            run.request_stop_at_lobby()
            self._selection_pending = True
            revision = self._control_revision

        deadline = time.monotonic() + 300
        try:
            while not self.closing.wait(.5) and time.monotonic() < deadline:
                with self._lock:
                    if self.run is not run or self._control_revision != revision:
                        raise Conflict("Outro comando alterou a sessão. Confirme a troca novamente.")
                    if run.phase == "stopped":
                        if not run.lobby_stop_confirmed:
                            raise Conflict(run.error or "A sessão parou antes de confirmar o lobby.")
                        return self._start_selection(actions[profile], previous, selected)
            raise Conflict("O lobby não foi confirmado em cinco minutos. A troca expirou.")
        finally:
            with self._lock:
                run.cancel_stop_at_lobby()
                self._selection_pending = False

    def _start_selection(self, action, previous, selected):
        changed = previous != selected
        if changed:
            save_json(self._plan_path, selected)
        previous_profile = self._profile
        try:
            return self.command(action)
        except (ValueError, RuntimeError):
            self._profile = previous_profile
            if changed:
                save_json(self._plan_path, previous)
            raise

    def command(self, action):
        with self._lock:
            if action == "stop-at-lobby" and self._selection_pending:
                raise Conflict("Já existe uma troca solicitada para o lobby.")
            self._control_revision = uuid4().hex
            if self.closing.is_set():
                raise Conflict("O serviço está encerrando.")
            if action in {"start", "start-circuit", "start-prestige", "start-collab"}:
                self._require_stopped()
                if action == "start-prestige" and not self.dashboard:
                    raise Conflict("Abra o painel BoraBrawl para iniciar o Prestígio.")
                if action == "start-collab" and (not self.dashboard or not self._collab_tag):
                    raise Conflict("Vincule o BOT 1 no Telegram com /collab configurar #TAG.")
                if self.dashboard:
                    profile = {"start": "queue", "start-circuit": "circuit", "start-prestige": "prestige",
                               "start-collab": "collab"}[action]
                    if profile == "queue" and not active_plan(self._dashboard_plan())["queue"]:
                        raise ValueError("Adicione pelo menos um brawler à fila.")
                    self._profile = profile
                if (self._profile == "circuit" or self.circuit and not self.dashboard) and not self.circuit_venue:
                    raise Conflict("O circuito está em modo de treino offline.")
                if self._shutdown is not None:
                    raise Conflict("Aguarde o encerramento da live por bateria baixa.")
                if self.validation or self.dashboard:
                    if self._charge_wait:
                        self._hold_for_charge(resume=True)
                        return self.status()
                    if not self._battery_sample_is_fresh(time.monotonic()):
                        raise Conflict("Aguarde a leitura da bateria do Samsung.")
                    if self._battery.percent < LOW_BATTERY_PERCENT:
                        self._hold_for_charge(resume=True)
                        return self.status()
                if not self.available.is_set():
                    if self.dashboard and action in {"start-circuit", "start-prestige", "start-collab"}:
                        self._circuit_start = True
                        return self.status()
                    raise Conflict("Aguarde o Samsung ficar pronto antes de iniciar.")
                self._start_run()
            elif action == "stop" and self._charge_wait:
                self._circuit_start = False
                self._hold_for_charge(resume=False)
                if self.run:
                    self.run.resume_after_reward = False
                    self.run.request_stop()
            elif not self.run:
                raise Conflict("Inicie a automação pelo painel.")
            elif action == "stop":
                self._circuit_start = False
                self.run.resume_after_reward = False
                self.run.request_stop()
            elif action == "stop-at-lobby":
                self.run.request_stop_at_lobby()
            elif action == "review-continue":
                if not self.validation or not self.run.gameplay.get("review_required") or self.run.phase != "running":
                    raise Conflict("Nenhum bloco de partidas está aguardando revisão.")
                self.run.review_continue.set()
            elif action == "pause":
                if self._shutdown is not None:
                    raise Conflict("Aguarde a partida terminar para poupar a bateria.")
                self.run.pause()
            elif action == "resume":
                if self._shutdown_state == "stopping":
                    raise Conflict("O encoder já está encerrando por bateria baixa.")
                self.run.resume()
            return self.status()

    def command_live(self, action):
        with self._lock:
            if action == "start":
                if self.closing.is_set() or self._charge_wait or self._shutdown is not None:
                    raise Conflict("Aguarde o Samsung sair da reserva de bateria.")
                if not self._circuit_can_queue():
                    raise Conflict("Aguarde a conexão, o vídeo e a leitura da bateria do Samsung.")
                self._live_service.start()
                self._encoder_status = "activating"
            elif not self._live_service.stop():
                raise Conflict("O encoder não aceitou o pedido para encerrar.")
            else:
                self._encoder_status = "deactivating"
            self._live_checked_at = time.monotonic()
            return {"state": self._encoder_status}

    def save_training_plan(self, payload):
        from circuit_training_plan import load_plan, validate_plan

        with self._lock:
            if not self.dashboard or self.closing.is_set():
                raise Conflict("O treinador independente precisa do painel em execução.")
            plan = validate_plan(payload)
            state = self.circuit_training.path
            if plan["events"] and (plan["kind"] == "custom" or plan["events"] != load_plan(state)["events"]):
                roster = self._training_roster(self._known_roster(read_json(state / "official_api.json", {})))
                if not roster:
                    raise Conflict("Aguarde o BoraBrawl confirmar o elenco da conta no Samsung.")
                if any(name not in roster for event in plan["events"] for name in event["brawlers"]):
                    raise ValueError("Use apenas brawlers confirmados na sua conta e disponíveis na arena.")
            save_json(state / "custom/plan.json", plan)
            return self.circuit_training.status()

    def command_training(self, action):
        if not self.dashboard:
            raise Conflict("O treinador independente precisa do painel atualizado.")
        if action.startswith("rollback/"):
            with self._lock:
                from circuit_field import rollback

                self._require_stopped()
                rollback(self.circuit_training.path, action.split("/", 1)[1])
                return self.circuit_training.status()
        return self.circuit_training.command(action)

    def begin_shutdown(self):
        self.closing.set()
        self._unavailable("stopping", "Encerrando o BoraBrawl.")

    def close(self):
        self.begin_shutdown()
        if self.circuit_training is not None:
            self.circuit_training.close()
        if self.run:
            self.run.thread.join(timeout=5)
        try:
            if not self.circuit or self._game_opened or self.circuit_venue:
                self.controller.close_game()
        finally:
            try:
                self.controller.restore_display()
            finally:
                self.controller.close()
