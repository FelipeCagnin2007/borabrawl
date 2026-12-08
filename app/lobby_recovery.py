"""Recover stalled mobile screens without touching an unresolved match."""

import logging
import time
from uuid import uuid4

import cv2

from circuit_policy import read_json, save_json
from lobby_learning import REWARDS
from state_finder import PHONE_REWARD_CONFIRMATIONS, POST_DISCONNECT_REWARDS, PRESTIGE_REWARD_STATES, has_phone_prestige_emblem


LOG = logging.getLogger(__name__)
MENUS = {"brawler_selection", "event_selection"}
CONNECTION = {"phone_connecting", "phone_login_error", "phone_inactive"}
SCREENS = REWARDS | MENUS | CONNECTION | PRESTIGE_REWARD_STATES | {
    "phone_dialog", "phone_event_gift", "star_drop", "daily_star_drop", "nova_star_drop", "star_drop_regular",
    "star_drop_angelic", "star_drop_demonic", "star_drop_starr_nova",
}


class LobbyRecovery:
    def __init__(self, path):
        self.path = path / "lobby_incidents.json"
        self.history = read_json(self.path, [])
        self.screen = None
        self.last_frame = None
        self.since = 0.
        self.retries = 0
        self.thumb = self.changed = None
        self.incident = None
        self.reopening_at = None
        self.return_screen = None
        self.return_frames = 0
        self.confirming_reward = False
        self.last_event_gift_at = None

    @property
    def cover(self):
        return self.reopening_at is not None

    @property
    def blocked(self):
        return self.incident is not None and self.incident["phase"] == "blocked"

    def status(self):
        return {"screen": self.screen, "seconds": round(max(0, time.monotonic() - self.since), 1) if self.screen else 0,
                "retries": self.retries, "incident": dict(self.incident) if self.incident else None,
                "recent": self.history[-8:]}

    def _record(self, phase, detail, now):
        if self.incident is None:
            self.incident = {"id": uuid4().hex[:12], "screen": self.screen, "retries": self.retries,
                             "seconds": round(now - self.since, 1)}
        self.incident = {**self.incident, "phase": phase, "detail": detail, "at": time.time()}
        self.history = (self.history + [self.incident])[-80:]
        try:
            save_json(self.path, self.history)
        except OSError:
            LOG.exception("Falha ao guardar o incidente do lobby.")
        LOG.info("Lobby %s · %s · %s", self.incident["id"], phase, detail)

    def relaunch_failed(self, now):
        self._record("blocked", "O lobby ainda não voltou. Aguardando o Samsung ou intervenção.", now)

    def _may_open(self):
        return sum(row["phase"] == "reopening" and time.time() - row["at"] < 1800 for row in self.history) < 2

    def prepare_open_after_exit(self, now):
        self._reset_screen("app_closed", now)
        if not self._may_open():
            self._record("blocked", "O jogo fechou repetidamente. Aguardando intervenção.", now)
            return False
        self._record("reopening", "Processo do jogo encerrado. Abrindo o jogo.", now)
        self.reopening_at = now
        return True

    def unresolved_connection(self, state, now, age):
        if not self.incident:
            self._reset_screen(state, now - age)
            self._record("blocked", "Reconexão prolongada com resultado pendente. Aguardando o lobby.", now)

    def _reset_screen(self, state, now, thumbnail=None):
        self.screen, self.since, self.retries = state, now, 0
        self.thumb, self.changed = thumbnail, None
        self.confirming_reward = state in PHONE_REWARD_CONFIRMATIONS

    @staticmethod
    def _thumbnail(frame):
        height, width = frame.shape[:2]
        # Focus on the controls or reward content. Clocks, margins and moving
        # particles outside this area do not mark navigation progress.
        return cv2.resize(frame[round(height * .20):round(height * .80),
                                round(width * .16):round(width * .84)], (24, 12))

    def tick(self, state, *, frame_id, image, fresh, safe, now):
        if self.cover and now - self.reopening_at >= 45 and not self.blocked:
            self.relaunch_failed(now)
        if not safe and not self.cover and not self.blocked:
            self._reset_screen(None, now)
            return "pass"
        if not safe or not fresh or frame_id == self.last_frame:
            return "hold" if self.cover or self.blocked or safe and state in SCREENS else "pass"
        self.last_frame = frame_id
        if self.cover or self.blocked:
            reward_return = (self.blocked and not self.cover and image is not None and (
                self.incident["screen"] in CONNECTION and state in POST_DISCONNECT_REWARDS
                or self.incident["screen"] == "phone_event_gift" and state in REWARDS))
            lobby_return = state == "lobby" and (not self.cover or now - self.reopening_at >= 2)
            if reward_return or lobby_return:
                if state != self.return_screen:
                    self.return_screen, self.return_frames = state, 0
                self.return_frames += 1
                if self.return_frames < 2:
                    return "hold"
                detail = ("A tela passou para uma recompensa confirmada." if reward_return
                          else "Lobby confirmado. A fila pode continuar.")
                self._record("recovered", detail, now)
                self.incident = self.reopening_at = self.return_screen = None
                self.return_frames = 0
                if reward_return:
                    self._reset_screen(state, now, self._thumbnail(image))
                    return "handle"
                self._reset_screen(None, now)
                return "pass"
            self.return_screen, self.return_frames = None, 0
            if (state == self.screen == "claw_reward" and self.cover and not self.blocked
                    and now - self.reopening_at >= 2 and self.retries == 2):
                self.retries += 1
                return "handle"
            return "hold"
        if state not in SCREENS or image is None:
            if (state in {None, "match"} and self.screen == "phone_event_gift" and self.last_event_gift_at is not None
                    and now - self.last_event_gift_at <= 4):
                return "hold"
            self._reset_screen(None, now)
            return "pass"
        if state == "phone_event_gift":
            self.last_event_gift_at = now
        thumbnail = self._thumbnail(image)
        if state != self.screen:
            self._reset_screen(state, now, thumbnail)
            if self.confirming_reward:
                return "hold"
            return "back" if state == "event_selection" else "handle"
        if self.confirming_reward:
            self.confirming_reward = False
            return "handle"
        # The prestige animation loops indefinitely while waiting for dismissal.
        animated_reward = state in PRESTIGE_REWARD_STATES or state == "phone_event_gift" or (
            state == "resource_reward" and has_phone_prestige_emblem(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)))
        difference = 0 if animated_reward else cv2.absdiff(thumbnail, self.thumb).mean()
        if difference >= 19 and self.changed is not None and cv2.absdiff(thumbnail, self.changed).mean() <= 5:
            self._reset_screen(state, now, thumbnail)
            if self.confirming_reward:
                return "hold"
            return "back" if state == "event_selection" else "handle"
        self.changed = thumbnail if difference >= 19 else None
        age = now - self.since
        if self.retries < 2 and age >= (12, 32)[self.retries]:
            self.retries += 1
            return "back" if state == "event_selection" or self.retries == 2 and state in MENUS else "handle"
        if age < 60 or self.retries < 2:
            return "hold"
        if state == "phone_event_gift":
            self._record("blocked", "O presente continuou na tela após toque longo, toques curtos e gestos na fita.", now)
            return "hold"
        if state in {"phone_login_error", "phone_inactive"} or not self._may_open():
            self._record("blocked", "Tentativas locais esgotadas. O painel aguarda o lobby voltar.", now)
            return "hold"
        self._record("reopening", "Tela sem avanço após duas tentativas. Reabrindo o jogo.", now)
        self.reopening_at = now
        return "restart"
