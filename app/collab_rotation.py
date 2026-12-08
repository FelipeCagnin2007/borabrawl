"""Run matches under the verified team host's control."""

from dataclasses import dataclass, replace
import time
from uuid import uuid4

import cv2

from brawl_ball import has_brawl_ball_scoreboard
from brawl_ball_catalog import load_catalog
from circuit_policy import read_json
from circuit_rules import EVENTS
from gameplay_review import BALL, TRIO, MatchSlot
from phone_collab import (CHAT_BUTTON_AREA, CHAT_CLOSE_AREA, CHAT_HISTORY_AREA, HOST_NAME, SUGGESTION_ACCEPT_AREA,
                          SUGGESTION_CLOSE_AREA, SUGGESTION_QUESTION_AREA, SUGGESTION_TITLE_AREA,
                          TeamLobby, TeamRequest, TeamVision)
from phone_dialog import dismiss_phone_dialog
from phone_super import UNKNOWN, read_super_button
from phone_trophies import TrophyReading, read_trophy_result
from runtime_log import finish_combat_count, log_info
from state_finder import crop_scaled_region, get_phone_rating_later_button, get_state
from usb_events import lobby_event
from usb_rotation import UsbRotation
from utils import normalize_brawler_name, resolve_project_path, write_state_json


SUGGESTION_FIELDS = SUGGESTION_TITLE_AREA, SUGGESTION_QUESTION_AREA, SUGGESTION_ACCEPT_AREA
HOST_REPLAY_WINDOW = 2.0
REPLAY_WAIT_LIMIT = 13.0  # The game's visible vote can run for 11 seconds.


@dataclass
class PostMatch:
    geometry: object
    party: str | None
    seen_at: float
    slot: MatchSlot | None = None
    host_seat: int | None = None
    receipt_at: float | None = None
    last_touch: float = 0.0
    replay_at: float | None = None


@dataclass
class ChatVisit:
    party: str
    geometry: object
    opened_at: float
    previous_brawler: tuple
    two_players: bool
    card_tapped: bool = False
    native_opened: bool = False
    brawler: str | None = None


class CollabRotation(UsbRotation):
    collab = True

    def __init__(self, worker, runtime, queue):
        super().__init__(worker, runtime, queue)
        self.control = runtime.collab_control
        self.brawler_names = {normalize_brawler_name(profile.name): profile.name for profile in load_catalog().roster()}
        self.vision = TeamVision(self.brawler_names)
        self.worker.lobby_automator.collab_lobby = self._lobby_image
        self.party = None
        self.team_code = None
        self.join_until = 0
        self.host_seen_at = 0
        self.selected = None
        self.preferred_brawler = self.stage.brawlers_pick_data[0]["brawler"]
        self.match_visible = False
        self.lobby_visible = False
        self._proofs = {}
        self._handled = None
        self._retry_dialog_at = self._leave_at = self._selection_retry = 0
        self._leaving = False
        self._event_read = None
        self._host_ready_at = None
        self._team_seen = None
        self._host_side = None
        self._host_label = None
        self._unknown_party_at = None
        self._checked_room = None
        self._suggestion_context = None
        self._opened_suggestion = None
        self._suggestion_open_at = 0.
        self._chat = None
        self._chat_choice = None
        self._chat_retry_at = self._chat_due_until = 0.
        self._native_selection = None
        self._native_name_pending = False
        self._room_ticket = None
        self._room_next_touch = self._room_submitted_at = 0
        self._lobby_cache = None
        self._post_match = None
        self._first_result_frame = None
        self._last_full_state = 0.0
        self.stage.collab_read_result = self._collect_result

    @property
    def ending(self):
        return self.runtime.stopping_at_lobby or self.runtime.finishing_for_battery

    def _fresh(self):
        frame = self.controller.latest()
        return frame if frame is not None and frame.game is not None and 0 <= time.time() - frame.timestamp <= .85 else None

    @staticmethod
    def _image(frame):
        return cv2.cvtColor(frame.game, cv2.COLOR_RGB2BGR)

    def _lobby(self, frame, *, read_seats=True):
        key = frame.geometry, frame.number, read_seats, self.party
        if self._lobby_cache and self._lobby_cache[0] == key:
            return self._lobby_cache[1]
        image = self._image(frame)
        lobby = None
        if (self.party and self._checked_room and self._checked_room[0] == frame.geometry
                and self._confirmed_host_seat(image, self._host_side)):
            lobby = self.vision.confirmed_lobby(image, self._host_side, self.team_code, self._checked_room[1])
        if lobby is None:
            lobby = self.vision.lobby(image, self.control.tag, read_seats=read_seats)
        self._lobby_cache = key, lobby
        return lobby

    def _host_matches(self, image, side):
        if not side or self._host_label is None:
            return False
        label = TeamVision.host_signature(image, side)
        if label is None:
            return False
        difference = cv2.absdiff(self._host_label, label)
        return difference.mean() <= 3 and all(part.mean() <= 9 for part in (difference[:, :12], difference[:, 12:24],
                                                                            difference[:, 24:]))

    def _confirmed_host_seat(self, image, side):
        # A verified room with only our seat and the same crowned neighboring seat
        # remains usable when the host's animated brawler briefly covers the nameplate.
        return bool(side and (self._host_matches(image, side) or self.vision.empty_teammate_seat(image, side)))

    def _stable(self, subject, frame, value):
        previous = self._proofs.get(subject)
        self._proofs[subject] = (frame.geometry, frame.number, value)
        return (value is not None and previous is not None and previous[0] == frame.geometry
                and previous[1] != frame.number and previous[2] == value)

    def _publish(self, phase, notice, frame=None, **fields):
        self.control.publish(phase, notice, observed_at=frame.timestamp if frame is not None else None)
        self.publish(notice=notice, **fields)

    def _clear_party(self):
        self.team_code = self.party = self._team_seen = None
        self._host_side = None
        self._host_label = None
        self._unknown_party_at = None
        self._checked_room = None
        self.join_until = self.host_seen_at = 0
        self.control.set_team_active(False)
        self._proofs.clear()
        self._event_read = None
        self._host_ready_at = None
        self._suggestion_context = None
        self._opened_suggestion = self._native_selection = None
        self._chat = None
        self._chat_choice = None
        self._suggestion_open_at = self._chat_retry_at = self._chat_due_until = 0.
        self._native_name_pending = False

    def _sync_manual(self):
        if self.manual_epoch == self.runtime.manual_epoch:
            return
        self._clear_party()
        self._handled = self.selected = None
        self._post_match = None
        self._leaving = False
        self.manual_epoch = self.runtime.manual_epoch

    def _touch(self, frame, point, *, leaving=False, delay=.07):
        current = self._fresh()
        if (point is None or current is None or frame.geometry != current.geometry
                or not 0 <= time.time() - frame.timestamp <= .85):
            return False
        if leaving:
            return not self.runtime.should_stop() and not self.runtime.should_pause() and self.controller.click(*point, delay=delay)
        return self.runtime.launch_if_allowed(lambda: self.controller.click(*point, delay=delay))

    def _recent_view(self, frame, *regions):
        current = self._fresh()
        if current is None or current.geometry != frame.geometry:
            return None
        for region in regions:
            old = cv2.resize(crop_scaled_region(frame.game, region), (48, 18), interpolation=cv2.INTER_AREA)
            new = cv2.resize(crop_scaled_region(current.game, region), (48, 18), interpolation=cv2.INTER_AREA)
            if cv2.absdiff(old, new).mean() > 10:
                return None
        return current

    def state_interval(self, state):
        return .22 if state != "lobby" or self.party or self.join_until > time.monotonic() else .34

    def detect_state(self, image):
        now = time.monotonic()
        if (self.match_visible and self.in_flight is not None and now - self._last_full_state < 1.35
                and read_super_button(image) != UNKNOWN):
            return "match"
        if (self.party and self.in_flight is None and self._checked_room and self._chat is None
                and self._opened_suggestion is None and self._native_selection is None):
            team_view = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if (self._confirmed_host_seat(team_view, self._host_side) and
                    self.vision.confirmed_lobby(team_view, self._host_side, self.team_code, self._checked_room[1])):
                self.lobby_visible = True
                return "lobby"
        self._last_full_state = now
        return self.classify(get_state(image, distinguish_daily_series=True), image)

    def classify(self, state, image):
        """Distinguish the team lobby from gameplay with its own visual anchors."""
        self.lobby_visible = False
        native_suggestion = (self.in_flight is None
                             and (self._opened_suggestion is not None or self._native_selection is not None))
        if (native_suggestion
                and self.vision.suggestion_dialog_visible(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))):
            return "phone_dialog"
        if self._chat is not None and self.vision.chat_close(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            return "phone_dialog"
        if (self._room_ticket is not None and self.in_flight is None and state in {None, "match", "lobby"}
                and self.vision.team_join(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), self.control.expected_room())):
            self.lobby_visible = True
            return "lobby"
        if self.in_flight is not None and state in {None, "match", "lobby", "shop", "brawler_selection"}:
            controls_visible = (state == "match" or self.match_visible and state != "lobby") and read_super_button(image) != UNKNOWN
            visible = controls_visible or self.in_flight.mode == BALL and has_brawl_ball_scoreboard(image)
            if visible:
                self._match_on_pitch()
                return "match"
        if state not in {None, "match", "lobby", "shop"}:
            return state
        if state == "lobby":
            self.lobby_visible = True
            return state
        if state == "match" and self.match_visible:
            return state
        if self.vision.lobby(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), read_seats=False):
            self.lobby_visible = True
            return "lobby"
        if state == "match" and self.in_flight is None:
            # The generic classifier defaults to match when a menu is unrecognized.
            return None
        return state

    def _match_on_pitch(self):
        if self.match_visible:
            return
        self.match_visible = True
        self._post_match = None
        self.replayed = False
        self._publish("playing", f"Em partida com o {HOST_NAME}.")
        if self.queue_attempt is not None:
            self.queue_attempt["started"] = True
            write_state_json(self.queue_attempt_path, self.queue_attempt)

    def _lobby_image(self, image):
        return self.vision.lobby(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), self.control.tag, read_seats=False)

    def _same_party(self, lobby, frame=None):
        if not lobby.party:
            return False
        if frame is not None and self._checked_room is not None:
            original = self._checked_room[1]
            seen = self.vision.room_signature(self._image(frame))
            if TeamVision.same_room(original, seen):
                return True
            return bool(self.team_code and self.team_code == lobby.code)
        return not self.team_code or not lobby.code or self.team_code == lobby.code

    def _authorize_party(self, lobby, frame):
        self.party = uuid4().hex
        self.control.set_team_active(True)
        self.team_code = lobby.code or self.vision.room_code(self._image(frame))
        self._host_side = lobby.host_side or self.vision.crowned_neighbor(self._image(frame))
        self._host_label = TeamVision.host_signature(self._image(frame), self._host_side) if self._host_side else None
        self._unknown_party_at = None
        self.join_until = 0
        self.host_seen_at = time.monotonic()
        self._team_seen = self.party, frame.geometry, frame.timestamp
        self._room_ticket = None
        self._room_submitted_at = 0

    def _accept_expected_team(self, frame, lobby=None):
        ticket = self.control.room_request()
        if (self.party or self.ending or not ticket
                or lobby is not None and lobby.host_tag not in {None, self.control.tag}):
            return
        code = ticket[0]
        image = self._image(frame)
        if lobby and lobby.party and lobby.code == code:
            side = lobby.host_side or self.vision.crowned_neighbor(image)
        elif self._room_submitted_at and self._room_ticket == ticket:
            # The exact code was checked in the form before we sent Join.
            side = self.vision.invited_team_side(image)
        else:
            return
        if side and self._stable("expected-room", frame, (ticket, side)) and self.control.consume_room(ticket):
            self._checked_room = frame.geometry, self.vision.room_signature(image), None
            self._authorize_party(replace(lobby or TeamLobby(True), code=code, host_side=side), frame)
            self._publish("team", f"Equipe do {HOST_NAME} confirmada pelo código autorizado.", frame)

    def _accept_invited_team(self, frame, lobby=None):
        if self.party or self.ending or time.monotonic() >= self.join_until:
            return
        image = self._image(frame)
        if lobby is not None and lobby.host_tag not in {None, self.control.tag}:
            return
        side = (lobby.host_side if lobby and lobby.party and lobby.host else self.vision.invited_team_side(image))
        if not side or not self._stable("invited-team", frame, side):
            return
        # Brawl opened this lobby after accepting the verified invitation.
        self._checked_room = frame.geometry, self.vision.room_signature(image), None
        self._authorize_party(replace(lobby or TeamLobby(True), host_side=side), frame)
        self._publish("team", f"Equipe do {HOST_NAME} confirmada pelo convite aceito.", frame)

    def _drive_room_entry(self, frame, *, solo=False):
        ticket = self.control.room_request()
        if (self.party or self.in_flight is not None or self.runtime.should_stop() or self.runtime.should_pause()
                or not (ticket or self._room_ticket)):
            return False
        now = time.monotonic()
        view = self.vision.team_join(self._image(frame), ticket[0] if ticket else None)
        if self.ending or not ticket:
            if self._room_ticket is None or view is None:
                self._room_ticket = None
                return False
            current = self._recent_view(frame, *view.evidence)
            if current is not None and now >= self._room_next_touch:
                self._room_next_touch = now + 1
                if view.stage == "type":
                    self.controller.android_back()
                else:
                    self._touch(current, view.close, leaving=True)
            return True
        if self._room_ticket != ticket:
            self._room_ticket = ticket
            self._room_next_touch = self._room_submitted_at = 0
        if self._room_submitted_at:
            if now - self._room_submitted_at >= 25 and self.control.consume_room(ticket):
                self.control.notify("O Brawl não confirmou a entrada. Confira o código atual da equipe do BOT 1.")
            return view is not None or solo
        if view is None and solo:
            view = self.vision.team_menu_entry(self._image(frame))
        if view is None:
            return False
        if now < self._room_next_touch or not self._stable("room-navigation", frame, (ticket, view.stage)):
            return True
        current = self._recent_view(frame, *view.evidence)
        if current is None:
            return True

        def advance():
            if self.control.room_request() != ticket:
                return False
            if view.stage == "type":
                return self.controller.submit_lobby_search(ticket[0].upper(), replace=True)
            return self.controller.click(*view.point, delay=.07)

        if self.runtime.launch_if_allowed(advance):
            self._room_next_touch = time.monotonic() + 1
            if view.stage == "submit":
                self._room_submitted_at = time.monotonic()
            self._publish("joining", f"Entrando pelo código autorizado do {HOST_NAME}.", current)
        return True

    @staticmethod
    def _lobby_brawler_preview(frame):
        # In a team, the local brawler is in the center. The trophy and
        # power badges above it stay visible throughout the idle animation.
        badges = crop_scaled_region(frame.game, (876, 132, 298, 95))
        model = crop_scaled_region(frame.game, (902, 245, 264, 565))
        return (cv2.resize(badges, (40, 12), interpolation=cv2.INTER_AREA),
                cv2.resize(model, (24, 32), interpolation=cv2.INTER_AREA))

    def _suggestion_host_side(self, frame, lobby):
        if lobby is None or not self._same_party(lobby, frame) or lobby.host_tag not in {None, self.control.tag}:
            return None
        if lobby.host:
            return lobby.host_side
        if self._team_seen and self._team_seen[:2] == (self.party, frame.geometry):
            side = self._host_side
            if self._checked_room is not None and side is None:
                side = self.vision.crowned_neighbor(self._image(frame))
            image = self._image(frame)
            if (side and (self._checked_room or self.team_code and 0 <= frame.timestamp - self._team_seen[2] <= 7)
                    and (self._host_label is None or self._confirmed_host_seat(image, side))
                    and self.vision.crowned_neighbor(image) == side):
                return side
        return None

    def _open_host_suggestion(self, frame):
        if self._opened_suggestion is not None:
            return False
        image = self._image(frame)
        bubble = self.vision.suggestion_bubble(image, self._host_side)
        if bubble is None:
            return False
        lobby = self._lobby(frame)
        side = self._suggestion_host_side(frame, lobby)
        if side is None or side != self._host_side:
            return False
        h, w = frame.game.shape[:2]
        x, y = round(bubble[0] * 1920 / w), round(bubble[1] * 1080 / h)
        current = self._recent_view(frame, (1064, 45, 228, 52), (x - 52, y - 38, 100, 75))
        if current is not None and self._touch(current, bubble):
            self._suggestion_open_at = time.monotonic()
            self._opened_suggestion = (self.party, current.geometry, time.monotonic() + 35,
                                       self._lobby_brawler_preview(current), False)
            self._chat_due_until = self._suggestion_open_at + 5
        return True

    def _open_team_chat(self, frame):
        now = time.monotonic()
        if self._chat is not None or self._opened_suggestion is not None or now < self._chat_retry_at:
            return False
        image = self._image(frame)
        if not self.vision.chat_button(image, unread=now >= self._chat_due_until):
            return False
        lobby = self._lobby(frame)
        side = self._suggestion_host_side(frame, lobby)
        if side is None or lobby.unready_button is not None or lobby.host_ready and now >= self._chat_due_until:
            return False
        current = self._recent_view(frame, CHAT_BUTTON_AREA)
        if current is None:
            return False
        image = self._image(current)
        point = self.vision.chat_button(image, unread=now >= self._chat_due_until)
        self._chat_retry_at = now + 3.0
        if not self._touch(current, point, delay=.045):
            return False
        self._chat = ChatVisit(self.party, current.geometry, now, self._lobby_brawler_preview(current),
                               self.vision.empty_teammate_seat(image, side))
        self._chat_due_until = 0.
        return True

    def _handle_team_chat(self, frame):
        visit = self._chat
        if visit is None:
            return False
        if visit.party != self.party or visit.geometry != frame.geometry:
            self._chat = None
            return False
        image = self._image(frame)
        close = self.vision.chat_close(image)
        if close is None:
            if time.monotonic() - visit.opened_at < 1.3:
                return True
            self._remember_chat_choice(visit)
            self._chat = None
            return False
        if self.interrupted() and not self.ending:
            return True
        if not (visit.card_tapped or self.ending):
            suggestion = self.vision.chat_suggestion(image, host_tag=self.control.tag, two_players=visit.two_players)
            if suggestion is not None:
                visit.brawler = suggestion.brawler or self.vision.chat_portrait_brawler(suggestion.portrait)
                current = self._recent_view(frame, CHAT_CLOSE_AREA, CHAT_HISTORY_AREA)
                if current is not None and self._touch(current, suggestion.point, delay=.045):
                    visit.card_tapped = True
                    self._suggestion_open_at = time.monotonic()
                    self._opened_suggestion = (self.party, current.geometry, self._suggestion_open_at + 8,
                                               visit.previous_brawler, False)
                    log_info("collab", f"Sugestão do {HOST_NAME} recuperada no chat da equipe.")
                return True
        current = self._recent_view(frame, CHAT_CLOSE_AREA)
        if current is not None and self._touch(current, close, leaving=self.ending, delay=.045):
            self._remember_chat_choice(visit)
            self._chat = None
        return True

    def _remember_chat_choice(self, visit):
        if visit.card_tapped and not visit.native_opened and visit.two_players and visit.brawler and not self.ending:
            self._chat_choice = visit.party, visit.brawler, time.monotonic() + 7

    def _handle_host_suggestion(self, frame):
        opened = self._opened_suggestion
        if opened is None:
            return False
        scope, geometry, deadline, preview, appeared = opened
        now = time.monotonic()
        image = self._image(frame)
        if scope != self.party or geometry != frame.geometry:
            self._opened_suggestion = None
            return False
        if not self.vision.suggestion_dialog_visible(image):
            timed_out = self._suggestion_open_at and now - self._suggestion_open_at >= 1.35
            if appeared or now >= deadline or timed_out:
                self._opened_suggestion = None
                return False
            return True
        self._opened_suggestion = scope, geometry, deadline, preview, True
        if self._chat is not None:
            self._chat.native_opened = True
        if self.interrupted() and not self.ending:
            return True
        if now >= deadline:
            current = self._recent_view(frame, SUGGESTION_TITLE_AREA, SUGGESTION_CLOSE_AREA)
            if current is not None and now >= self._retry_dialog_at:
                self._retry_dialog_at = now + .55
                if self._touch(current, self.vision.suggestion_close(self._image(current)), leaving=self.ending):
                    self._opened_suggestion = None
                    self._native_selection = None
                    self._publish("team", f"Sugestão expirada. Aguardando novo pedido do {HOST_NAME}.", current)
            return True
        if now < self._retry_dialog_at:
            return True
        buttons = self.vision.suggestion_controls(image)
        if buttons is None:
            return True
        current = self._recent_view(frame, *SUGGESTION_FIELDS)
        if current is None:
            return True
        self._retry_dialog_at = time.monotonic() + .55
        accept, decline = buttons
        if self.ending:
            self._touch(current, decline, leaving=True)
        elif self._touch(current, accept) and self._native_selection is None:
            self._proofs.pop("native-selection", None)
            self._publish("selecting", f"Aplicando a sugestão do {HOST_NAME}.", current)
            log_info("lobby", f"Collab: toque em Usar enviado para a sugestão do {HOST_NAME}.")
            # Read the same dialog after tapping Use. The game owns the switch.
            try:
                brawler = self.vision.suggestion_brawler(self._image(current))
            except (OSError, RuntimeError, cv2.error):
                brawler = None
            if brawler is None and self._chat is not None:
                brawler = self._chat.brawler
            self._native_selection = brawler, preview, time.monotonic() + 12
        return True

    def _read_request(self, frame, state):
        image = self._image(frame)
        invite = self.vision.invite(image)
        if invite is not None:
            return invite
        if self.party is None:
            if (state == "lobby" and not self.ending and not self._leaving and time.monotonic() >= self.join_until
                    and self.control.expected_room() is None):
                lobby = self._lobby(frame, read_seats=False)
                if (lobby is not None and lobby.party and (lobby.ready_button or lobby.unready_button)
                        and (lobby.code or lobby.leave_button or lobby.team_menu)):
                    signature = self.vision.room_signature(image)
                    previous = self._checked_room
                    if (previous is None or previous[0] != frame.geometry
                            or not TeamVision.same_room(signature, previous[1])):
                        request = TeamRequest("party", HOST_NAME, room_code=lobby.code, appearance=frame.number)
                        self._checked_room = frame.geometry, signature, request
                    return self._checked_room[2]
            return None
        if state == "lobby":
            return None
        lobby = self._lobby(frame, read_seats=bool(self.party))
        if lobby is not None:
            if not self._suggestion_host_side(frame, lobby):
                return None
            self._team_seen = self.party, frame.geometry, frame.timestamp
        elif (state not in {None, "phone_dialog", "popup", "match", "shop"} or self._team_seen is None or
              self._team_seen[:2] != (self.party, frame.geometry)):
            return None
        suggestion = self.vision.suggestion(image)
        if suggestion is None:
            return None
        context = self.party, frame.geometry, suggestion.key
        if lobby is None and self._suggestion_context != context and frame.timestamp - self._team_seen[2] > 3:
            return None
        self._suggestion_context = context
        return suggestion

    def handle_overlay(self, state):
        """Handle only recognized team controls before the generic dialog handler."""
        if self._post_match is not None and (self.in_flight is None or self.replayed and not self.match_visible):
            if state and (state.startswith("end_") or state == "phone_battle_highlight"):
                self._drive_post_match(state)
                return True
            if state == "lobby" and self.in_flight is None:
                self._post_match = None
        if state not in {None, "phone_dialog", "lobby", "match", "shop", "popup"}:
            self.control.clear()
            return False
        frame = self._fresh()
        if frame is None:
            self.control.clear()
            return state == "phone_dialog"
        if self.match_visible and state == "match":
            return False
        if self.in_flight is None:
            self._sync_manual()
            if self._handle_host_suggestion(frame):
                return True
            if self._handle_team_chat(frame):
                return True
        if state == "lobby":
            if self._room_submitted_at:
                self._accept_expected_team(frame)
            self._accept_invited_team(frame)
        if self._drive_room_entry(frame):
            return True
        if self.ending or self._leaving:
            leave = self.vision.leave_prompt(self._image(frame)) if state != "lobby" else None
            if leave is not None:
                self._leave(frame, None, prompt=leave)
                return True
        request = self._read_request(frame, state)
        if request is None:
            self._proofs.pop("request", None)
            self._handled = None
            self._suggestion_context = None
            self.control.clear()
            if state == "phone_dialog":
                if rating := get_phone_rating_later_button(self._image(frame)):
                    self._touch(frame, rating)
                return True
            if (state == "lobby" and self.party and self.in_flight is None and not self.ending
                    and not self.interrupted() and self._native_selection is None):
                if self._chat_due_until > time.monotonic() and self._open_team_chat(frame):
                    return True
                return self._open_host_suggestion(frame) or self._open_team_chat(frame)
            return False
        previous = self._proofs.get("request")
        if previous and (previous[0] != frame.geometry or previous[2] != request.key):
            self.control.clear()
            self._handled = None
        stable = self._stable("request", frame, request.key)
        if self.in_flight is not None or self.interrupted() and not self.ending:
            self.control.clear()
            return True
        if not stable or self._handled == request.key or time.monotonic() < self._retry_dialog_at:
            return True
        if self.ending:
            if request.kind == "invite":
                self._touch(frame, request.decline, leaving=True)
            return True
        # A new live frame must still show this request before using a Telegram
        # decision or sending a gesture authorized by the tag.
        current = self._fresh()
        if current is None or current.geometry != frame.geometry:
            self.control.clear()
            return True
        current_request = self._read_request(current, state)
        if current_request is None or current_request.key != request.key:
            self.control.clear()
            self._proofs.pop("request", None)
            return True
        if current_request.kind == "invite" and (self.party or time.monotonic() < self.join_until):
            self._touch(current, current_request.decline)
            return True
        identity = current_request.identity(self.control.tag)
        if identity == "unverified" and current_request.kind in {"invite", "party"} and self.party is None:
            decision = self.control.request(current_request, current.geometry, self.party)
            if decision is None:
                self._publish("waiting_confirmation", "Aguardando sua confirmação no Telegram.", current)
                return True
        else:
            decision = "accept" if identity == "verified" else "ignore"

        self._retry_dialog_at = time.monotonic() + .75
        handled = self._handle_request(current, current_request, identity, decision)
        if handled:
            self._handled = request.key
            self.control.clear()
        return True

    def _handle_request(self, frame, request, identity, decision):
        if request.kind == "party":
            lobby = self._lobby(frame)
            if (lobby is None or not lobby.party or lobby.host_tag not in {None, self.control.tag}
                    or not self._checked_room or self._checked_room[2] != request):
                return False
            if decision == "accept":
                self._authorize_party(lobby, frame)
                self._publish("team", f"Equipe do {HOST_NAME} confirmada pelo Telegram.", frame)
            else:
                self._leave(frame, lobby)
            return True
        if request.kind == "suggestion":
            if decision == "accept":
                return self._select_suggestion(frame, request)
            return self._touch(frame, request.decline)
        if decision == "accept":
            if self._touch(frame, request.button):
                self.join_until = time.monotonic() + 35
                self._publish("joining", f"Convite do {HOST_NAME} confirmado. Entrando na equipe.")
                return True
            return False
        if identity == "other" and request.tag:
            return dismiss_phone_dialog(self.controller, frame.game, lambda: self.interrupted() or self.ending)
        # An OCR name alone must not mute future invitations from this account.
        return self._touch(frame, request.decline)

    def _select_suggestion(self, frame, request):
        if self.selected == request.brawler:
            if not self._touch(frame, request.decline):
                return False
            name = self.brawler_names.get(request.brawler, request.brawler)
            self._publish("team", f"{name} já está selecionado.", brawler=self.selected)
            self._opened_suggestion = None
            return True
        # Only the verified inventory picker may select an unknown brawler.
        # A visible 'Usar' shortcut is safe only with account-scoped ownership.
        if request.decline is not None:
            if not self._touch(frame, request.decline):
                return False
        elif request.button is not None and self._known_owned(request.brawler):
            if not self._touch(frame, request.button):
                return False
        self._select(request.brawler, suggested=True)
        return True

    def _known_owned(self, brawler):
        known = read_json(resolve_project_path("data/validation_roster.json"), {})
        player = self.controller.lobby_player
        return (bool(player) and known.get("player") == player and
                known.get("game_build") == self.controller.game_build and brawler in known.get("brawlers", ()))

    def _select(self, brawler, *, suggested=False, confirmed_lobby=None):
        name = self.brawler_names.get(brawler, brawler)
        rows = self.stage.brawlers_pick_data
        row = next((item for item in rows if item["brawler"] == brawler), None)
        temporary = row is None
        if temporary:
            row = {"brawler": brawler, "type": "trophies", "push_until": 1000, "trophies": 0,
                   "wins": 0, "win_streak": 0, "automatically_pick": True}
            rows.append(row)
        if confirmed_lobby is None:
            self.stage.pending_brawler_reselection = True
        else:
            from phone_trophies import read_lobby_power_level

            if (trophies := self.controller.read_lobby_trophies(confirmed_lobby.game)) is not None:
                row["trophies"] = trophies
            self.controller.brawler_power_level = read_lobby_power_level(confirmed_lobby.game)
            self.worker.active_lobby_brawler = brawler
            self.stage.reward_brawler_check = self.stage.pending_brawler_reselection = False
        self._publish("selecting", f"Conferindo {name} no jogo.")
        if self._verify_brawler(row, MatchSlot(brawler, self.event.mode if self.event else self.schedule.modes[0])):
            self._native_name_pending = False
            self.selected = self.preferred_brawler = brawler
            self._publish("team", f"Brawler confirmado no jogo: {name}.", brawler=brawler)
            return True
        if temporary:
            rows.remove(row)
        self.selected = None
        self._selection_retry = time.monotonic() + (2 if suggested else 20)
        notice = f"Não consegui confirmar {name} no elenco. Vou conferir o brawler anterior." if suggested else (
            f"Aguardando confirmação de {name} no Samsung.")
        self._publish("brawler_unavailable", notice, brawler=None)
        if suggested and not self.interrupted() and not self.ending:
            self.control.notify(notice)
        return False

    def _leave(self, frame, lobby, *, prompt=None):
        now = time.monotonic()
        if now < self._leave_at:
            return
        button = prompt if lobby is None else lobby.unready_button or lobby.leave_button or lobby.team_menu
        self._leaving = True
        if button is not None and self._touch(frame, button, leaving=True):
            self._leave_at = now + 1
        self._publish("leaving", "Saindo da equipe para voltar ao lobby.")

    def launch_next(self):
        frame = self._fresh()
        if frame is None or self.runtime.should_stop() or self.runtime.should_pause():
            return False
        if self.in_flight is None:
            self._sync_manual()
        lobby = self._lobby(frame)
        if lobby is None:
            self._proofs.pop("lobby", None)
            return False
        self._accept_expected_team(frame, lobby)
        self._accept_invited_team(frame, lobby)
        if not self.party or not lobby.party or self.ending or self.in_flight is not None:
            witness = lobby.party, lobby.code, bool(lobby.unready_button)
            if not self._stable("lobby", frame, witness):
                return False
        if self.in_flight is not None and not self._lobby_after_ready(frame, lobby):
            return False
        if self.ending:
            self.control.clear()
            if lobby.party:
                self._leave(frame, lobby)
            elif self.runtime.finishing_for_battery:
                self.reserve_battery("Collab voltou ao lobby para recarregar o Samsung.")
            else:
                self.runtime.finish_at_lobby()
            return False
        self._sync_manual()
        now = time.monotonic()
        if not lobby.party:
            if self.join_until > now:
                return False
            if self.party is not None:
                self._clear_party()
            self._leaving = False
            self._unknown_party_at = None
            if self._drive_room_entry(frame, solo=True):
                return False
            self._publish("waiting_invite", f"Aguardando convite do {HOST_NAME}.", frame, mode=None, map=None)
            return False
        if self.party is None and not self._leaving:
            if self._unknown_party_at is None:
                self._unknown_party_at = now
            room = self.control.expected_room()
            self._publish("joining", "Conferindo a identidade do anfitrião na equipe.", frame)
            if room or now - self._unknown_party_at < 10 or lobby.host_tag in {None, self.control.tag}:
                return False
        host_side = self._suggestion_host_side(frame, lobby)
        if self._leaving or self.party is None:
            self._clear_party()
            self._leave(frame, lobby)
            return False
        if host_side is None:
            self._proofs.pop("event", None)
            self._host_ready_at = None
            self._publish("joining", f"Verificando o {HOST_NAME} na equipe.", frame)
            return False
        self.host_seen_at = now
        self._team_seen = self.party, frame.geometry, frame.timestamp
        self._host_side = host_side
        if lobby.host and not self._host_matches(self._image(frame), host_side):
            label = TeamVision.host_signature(self._image(frame), host_side)
            if label is not None:
                self._host_label = label
        if lobby.code and not self.team_code:
            self.team_code = lobby.code
        if lobby.code and lobby.code == self.team_code and lobby.host_has_crown:
            self._checked_room = frame.geometry, self.vision.room_signature(self._image(frame)), None
        if self._chat_choice is not None:
            scope, brawler, deadline = self._chat_choice
            self._chat_choice = None
            if scope == self.party and now < deadline and lobby.unready_button is None and brawler != self.selected:
                self._select(brawler, suggested=True)
                return False
        if self._native_selection:
            brawler, previous, deadline = self._native_selection
            old_badges, old_model = previous
            badges, model = self._lobby_brawler_preview(frame)
            changed = (cv2.absdiff(old_badges, badges).mean() > 12
                       or cv2.absdiff(old_model, model).mean() > 30)
            visible_selection = changed or brawler is not None and brawler == self.selected
            if not visible_selection:
                self._proofs.pop("native-selection", None)
            confirmed = visible_selection and self._stable("native-selection", frame, (self.party, brawler))
            if confirmed or now >= deadline:
                self._native_selection = None
                self._proofs.pop("native-selection", None)
                if brawler is None:
                    self.selected = self.worker.active_lobby_brawler = None
                    self._native_name_pending = now + 2
                    self._publish("brawler_unavailable", "Sugestão aceita. Aguardando identificar o brawler.",
                                  frame, brawler=None)
                elif confirmed:
                    self.preferred_brawler = brawler
                    self._select(brawler, suggested=True, confirmed_lobby=frame)
                else:
                    self._select(brawler, suggested=True)
            return False
        if self._native_name_pending and now < self._native_name_pending:
            return False
        self._native_name_pending = False
        event = self._read_event(frame)
        if event is None or event.mode not in EVENTS:
            self._publish("unsupported_event", f"Aguardando o {HOST_NAME} escolher um evento compatível.",
                          frame, mode=None, map=None)
            return False
        if not self.selected or self.stage.reward_brawler_check or self.stage.pending_brawler_reselection:
            if now >= self._selection_retry:
                self._select(self.preferred_brawler)
            return False
        if lobby.unready_button is not None:
            # The game already accepted Ready, even if the input acknowledgement was lost.
            if self._stable("visible-ready", frame, (self.party, event, self.selected)):
                slot = MatchSlot(self.selected, event.mode)
                policy = self._prepare_match(slot, event, replay=False)
                self._save_attempt(slot, event)
                self._mark_launched(slot, event, policy, replay=False)
                self._publish("ready", f"Pronto confirmado pelo jogo. Aguardando a partida do {HOST_NAME}.", frame)
                return True
            return False
        self._proofs.pop("visible-ready", None)
        if lobby.ready_button is None or not (lobby.host_ready or not lobby.host and
                                               self.vision.ready_seat(self._image(frame), host_side)):
            self._proofs.pop("event", None)
            self._host_ready_at = None
            self._publish("waiting_host", f"Na equipe do {HOST_NAME}. Aguardando Pronto.", frame,
                          brawler=self.selected, mode=event.mode, map=event.map_name)
            return False
        if self._host_ready_at is None:
            self._host_ready_at = frame.timestamp
        if not self._stable("event", frame, (self.party, event, self.selected)):
            return False
        return self._ready(frame, event, host_side, lobby.ready_button)

    def _lobby_after_ready(self, frame, lobby):
        if self.replayed and not self.match_visible:
            self._cancel_replay("A votação de Jogar de novo terminou sem uma nova partida.")
            self._post_match = None
            return True
        if not self.match_visible and lobby.party and lobby.unready_button is not None:
            if self.ending:
                if time.monotonic() >= self._leave_at and self._touch(frame, lobby.unready_button, leaving=True):
                    self._leave_at = time.monotonic() + 1
                    log_info("collab", "Pronto cancelado a pedido do encerramento da sessão.")
            else:
                self._publish("ready", f"Pronto na equipe do {HOST_NAME}. Aguardando a partida.", frame)
            return False
        elapsed = time.monotonic() - self.launch_at
        if lobby.party and not self.match_visible and (elapsed < 8 or lobby.ready_button is None and elapsed < 120):
            return False
        if self.runtime.finishing_for_battery and self.match_visible:
            self.runtime.battery_result_confirmed = False
        self._record_unconfirmed("O Collab voltou ao lobby sem um resultado confirmado.",
                                 no_match=not self.match_visible and self.match_started_at is None)
        self.schedule.in_flight = None
        self.worker.match_launch_pending = False
        self.match_visible = False
        return True

    def _read_event(self, frame):
        label = crop_scaled_region(frame.game, (936, 943, 426, 105))
        signature = cv2.resize(label, (72, 22))
        previous = self._event_read
        now = time.monotonic()
        if (previous is None or previous[0] != frame.geometry or cv2.absdiff(signature, previous[1]).mean() > 2
                or previous[2] is None and now - previous[3] >= 2):
            event = self._canonical_event(lobby_event(frame.game, team_lobby=True))
            self._event_read = frame.geometry, signature, event, now
        return self._event_read[2]

    def _ready(self, frame, event, side, ready_button):
        slot = MatchSlot(self.selected, event.mode)
        if self._opened_suggestion is not None:
            return False
        current = self._ready_view(frame, side)
        if current is None:
            return False
        policy = self._prepare_match(slot, event, replay=False)
        current = self._ready_view(current, side)
        if current is None:
            return False
        self._save_attempt(slot, event)
        if not self._touch(current, ready_button):
            self._record_unconfirmed("Pronto não foi confirmado no Collab.", no_match=True)
            return False
        self.match_visible = False
        self._mark_launched(slot, event, policy, replay=False)
        if self._host_ready_at is not None:
            log_info("collab", f"Pronto enviado em {round((time.time() - self._host_ready_at) * 1000)} ms após reconhecer o anfitrião pronto.")
        self._host_ready_at = None
        self._publish("ready", f"Pronto na equipe do {HOST_NAME}. Aguardando a partida.")
        return True

    def _ready_view(self, frame, side):
        current = self._recent_view(frame, (936, 943, 426, 105), (1590, 916, 246, 120))
        if current is None or current.number == frame.number:
            return current
        lobby = self._lobby(current)
        if (lobby is None or lobby.ready_button is None or self._suggestion_host_side(current, lobby) != side
                or not (lobby.host_ready or not lobby.host and self.vision.ready_seat(self._image(current), side))):
            return None
        return current

    def _save_attempt(self, slot, event):
        self.queue_attempt = {
            "attempt_id": uuid4().hex, "brawler": slot.brawler, "mode": slot.mode, "map": event.map_name,
            "started_at": time.time(), "started": False, "profile": "collab", "source": "device",
            "session": self.runtime.training_session, "map_id": event.map_id,
        }
        write_state_json(self.queue_attempt_path, self.queue_attempt)

    def may_record(self, state, evidence_frame=None):
        if self.in_flight is not None and (self.match_visible or self.match_started_at is not None):
            confirmed = super().may_record(state, evidence_frame)
            if not confirmed:
                self._first_result_frame = self._fresh() if self.result_frame is not None else None
            return confirmed
        frame = self._fresh()
        if frame is not None and get_state(frame.game) == state and self._stable("untracked-result", frame, state):
            self._post_match = PostMatch(frame.geometry, None, time.monotonic())
            self._drive_post_match(state)
        return False

    def _advance_result(self, post, frame, point):
        now = time.monotonic()
        if now - post.last_touch < .36 or not self._touch(frame, point, leaving=True, delay=.04):
            return False
        post.last_touch = now
        return True

    def _collect_result(self, screenshot, result):
        frame = self._fresh()
        if frame is None:
            return read_trophy_result(screenshot, result)
        now = time.monotonic()
        post = PostMatch(frame.geometry, self.party, self.result_recognized_at or now)
        self._post_match = post
        result_image = self.result_image if self.result_image is not None else frame.raw
        controls = self.vision.result_controls(self._image(frame))
        if controls is not None and controls.page == "summary":
            self._advance_result(post, frame, controls.proceed)

        # Read the captured cards after sending Advance so their OCR does not delay the touch.
        if post.party:
            post.host_seat = self.vision.result_host_slot(result_image, trio=self.in_flight.mode == TRIO)
        reading = read_trophy_result(result_image, result)
        if reading is not None:
            reading = replace(reading, frame=result_image)
        deadline = time.monotonic() + .86
        last_frame = None
        while time.monotonic() < deadline and not (self.runtime.should_stop() or self.runtime.should_pause()):
            frame = self._fresh()
            if frame is not None and frame.geometry == post.geometry and frame.number != last_frame:
                last_frame = frame.number
                controls = self.vision.result_controls(self._image(frame), post.host_seat)
                if controls is not None and controls.page == "receipt":
                    post.receipt_at = post.receipt_at or time.monotonic()
                    receipt = read_trophy_result(frame.raw, result)
                    if receipt is not None:
                        delta = receipt.delta if receipt.delta is not None else reading.delta if reading else None
                        reading = TrophyReading(receipt.total, delta, frame.raw)
                        if receipt.total is not None and receipt.delta is not None:
                            if self.ending or controls.replay is None or controls.host_vote == "leave":
                                self._advance_result(post, frame, controls.proceed)
                            break
                elif controls is not None:
                    self._advance_result(post, frame, controls.proceed)
            time.sleep(.04)
        self._read_result_statistics(result_image, post.geometry)
        self._first_result_frame = None
        return reading

    def _read_result_statistics(self, result_image, geometry):
        reader = getattr(type(self.controller), "read_battle_statistics", None)
        if reader is None or not self.controller.has_result_statistics(result_image):
            return
        statistics = self.stage.match_statistics = reader(self.controller, result_image)
        if all(type(statistics.get(key)) is int for key in ("deaths", "eliminations")):
            self.stage.match_statistics_frame = result_image
            previous = self._first_result_frame
            if previous is not None and previous.geometry == geometry:
                self.stage.match_statistics_confirmed = self.vision.same_result_cards(previous.raw, result_image)

    def _cancel_replay(self, reason):
        self._record_unconfirmed(reason, no_match=True)
        self.schedule.in_flight = None
        self.worker.match_launch_pending = self.replayed = False
        finish_combat_count()

    def _drive_post_match(self, state=None):
        post = self._post_match
        frame = self._fresh()
        if post is None or frame is None:
            return
        now = time.monotonic()
        if frame.geometry != post.geometry or self.manual_epoch != self.runtime.manual_epoch:
            if self.replayed and not self.match_visible:
                self._cancel_replay("A captura mudou antes de começar a repetição do Collab.")
            self._sync_manual()
            post = self._post_match = PostMatch(frame.geometry, None, now)
        if now - post.last_touch < .28:
            return
        if state == "phone_battle_highlight":
            self.handle_battle_highlight()
            post.last_touch = now
            return
        view = self.vision.result_controls(self._image(frame), post.host_seat)
        if view is None:
            if state and state.startswith("end_") and now - max(post.last_touch, post.seen_at) >= 2.5:
                if self.ending or not self.interrupted():
                    self.stage.dismiss_end_screen(use_play_again=False)
                    post.last_touch = now
            return
        if self.replayed and post.replay_at is not None:
            if (not self.ending and view.host_vote != "leave"
                    and now - post.replay_at < REPLAY_WAIT_LIMIT
                    and (view.replay is not None or now - post.replay_at < 2)):
                return
            self._cancel_replay("Jogar de novo terminou sem confirmar outra partida.")
        if view.page == "summary":
            self._advance_result(post, frame, view.proceed)
            return
        post.receipt_at = post.receipt_at or now
        authorized = (post.slot is not None and post.host_seat is not None and post.party == self.party
                      and self.party is not None and not self.ending and not self.interrupted())
        if (authorized and view.host_vote == "replay" and view.replay is not None
                and post.replay_at is None and self.selected == post.slot.brawler):
            if self._start_from_result(post, frame, view.replay):
                return
        if authorized and post.replay_at is None and view.replay is not None and view.host_vote != "leave":
            if now - post.receipt_at < HOST_REPLAY_WINDOW:
                self._publish("result", f"Aguardando a escolha de {HOST_NAME} em Jogar de novo.", frame)
                return
        if self._advance_result(post, frame, view.proceed):
            self._publish("result", "Saindo do resultado para voltar à equipe.", frame)

    def _start_from_result(self, post, frame, point):
        policy = self._prepare_match(post.slot, self.event, replay=True)
        current = self._fresh()
        if current is None or current.geometry != frame.geometry:
            return False
        view = self.vision.result_controls(self._image(current), post.host_seat)
        if view is None or view.page != "receipt" or view.replay != point or view.host_vote != "replay":
            return False
        self._save_attempt(post.slot, self.event)
        if not self._touch(current, point, delay=.04):
            self._record_unconfirmed("O toque de Jogar de novo não foi confirmado.", no_match=True)
            return False
        post.replay_at = post.last_touch = time.monotonic()
        log_info("collab", f"Jogar de novo com {HOST_NAME} em {round((post.replay_at - post.receipt_at) * 1000)} ms na tela de troféus.")
        self._mark_launched(post.slot, self.event, policy, replay=True)
        self._publish("replaying", f"Jogar de novo confirmado pelo {HOST_NAME}. Aguardando a próxima partida.", current)
        return True

    def result(self, record, adaptive):
        previous = self.runtime.gameplay.get("last_attempt")
        self.match_visible = False
        self._proofs.clear()
        super().result(record, adaptive)
        if self.runtime.gameplay.get("last_attempt") != previous and self._post_match is None:
            self._publish("result", "Resultado registrado. Voltando à equipe.")

    def _play_again(self, slot, entry):
        if self._post_match is None:
            return False
        self._post_match.slot = slot
        self._publish("result", "Resultado registrado.")
        self._drive_post_match()
        return True
