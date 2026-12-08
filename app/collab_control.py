"""Allow the paired Telegram chat to answer requests observed by the phone worker."""

from dataclasses import dataclass
from hashlib import sha256
import threading
import time
from uuid import uuid4


APPROVAL_SECONDS = 30


@dataclass
class Approval:
    id: str
    key: tuple
    kind: str
    brawler: str | None
    expires: float
    decision: str | None = None
    room_code: str | None = None
    subject: str = ""


class CollabControl:
    def __init__(self, tag):
        self.tag = tag
        self._lock = threading.Lock()
        self._pending = None
        self._notice = None
        self._expected_room = None
        self._team_active = False
        self._departed = None
        self._status = {"phase": "starting", "notice": "Preparando o lobby do Collab.", "observed_at": None}

    def publish(self, phase, notice, *, observed_at=None):
        with self._lock:
            self._status = {"phase": phase, "notice": notice, "observed_at": observed_at}

    def request(self, request, geometry, party):
        if party is not None or request.kind not in {"invite", "party"}:
            return "ignore"
        key = (geometry, party, request.key)
        with self._lock:
            if self._team_active:
                return "ignore"
            now = time.time()
            if self._pending is None or self._pending.key != key:
                subject = "|".join(str(field or "").casefold() for field in (
                    self.tag, self._departed, request.kind, request.tag or request.sender, request.room_code,
                ))
                self._pending = Approval(uuid4().hex, key, request.kind, request.brawler, now + APPROVAL_SECONDS,
                                         room_code=request.room_code, subject=sha256(subject.encode()).hexdigest()[:20])
            pending = self._pending
            if pending.expires <= now or pending.decision == "consumed":
                return "ignore"
            if pending.decision is not None:
                result, pending.decision = pending.decision, "consumed"
                return result
            return None

    def set_team_active(self, active):
        with self._lock:
            if self._team_active and not active:
                self._departed = uuid4().hex
            self._team_active = active
            self._pending = None

    def clear(self):
        with self._lock:
            self._pending = None

    def expect_room(self, code):
        with self._lock:
            self._pending = None
            self._expected_room = code, time.monotonic() + 90

    def expected_room(self):
        request = self.room_request()
        return request[0] if request else None

    def room_request(self):
        with self._lock:
            if self._expected_room and self._expected_room[1] > time.monotonic():
                return self._expected_room
            return None

    def consume_room(self, request):
        with self._lock:
            if request and request == self._expected_room and request[1] > time.monotonic():
                self._expected_room = None
                return True
            return False

    def notify(self, text):
        with self._lock:
            self._notice = {"id": uuid4().hex, "text": text, "expires_at": time.time() + 60}

    def decide(self, request_id, decision):
        if decision not in {"accept", "ignore"}:
            raise ValueError("Escolha confirmar ou ignorar o pedido do Collab.")
        with self._lock:
            pending = self._pending
            if (pending is None or pending.id != request_id or pending.decision is not None
                    or time.time() >= pending.expires):
                return False
            pending.decision = decision
            return True

    def status(self, *, private=False):
        with self._lock:
            detail = dict(self._status)
            if not private:
                return detail
            detail["in_team"] = self._team_active
            now = time.time()
            pending = self._pending
            if not self._team_active and pending is not None and pending.decision is None and pending.expires > now:
                detail["pending"] = {"id": pending.id, "kind": pending.kind, "brawler": pending.brawler,
                                     "expires_at": pending.expires, "subject": pending.subject}
                if pending.room_code:
                    detail["pending"]["room_code"] = pending.room_code.upper()
            if self._notice is not None and self._notice["expires_at"] > now:
                detail["notification"] = dict(self._notice)
            return detail
