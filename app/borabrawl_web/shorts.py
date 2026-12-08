"""Collect and publish Shorts without putting upload or rendering in the live process."""

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import logging
import os
from pathlib import Path
import signal
import socket
import time

import av

from circuit_policy import read_json, save_json
from .live_training import encoder_requested
from .shorts_boletim import BoletimYouTube, PROJECT_LIMIT, grant_matches, quota_day, upload_account
from .shorts_config import ShortsPaths, today, video_url
from .shorts_media import Clip, ClipBuffer, render
from .shorts_text import metadata
from .shorts_youtube import YouTube, YouTubeError


LOG = logging.getLogger(__name__)
TTL = 15 * 60
MAX_JOBS = 3
LIVE_RATE = 125_000


@dataclass
class Job:
    key: str
    clip: Clip
    source: str
    channel: str
    settings: dict
    test_id: str | None
    expires: float


class Uploads:
    def __init__(self, path):
        self.path = path
        self.rows = read_json(path, {})

    def set(self, key, **values):
        now = time.time()
        self.rows[key] = {**self.rows.get(key, {}), **values, "updated": now}
        self.rows = {item: row for item, row in self.rows.items() if row["updated"] >= now - 30 * 86400}
        save_json(self.path, self.rows)

    def used(self):
        return sum(row.get("day") == today() and row.get("state") in {"sending", "received", "confirmed", "uncertain"}
                   for row in self.rows.values())

    def shared_attempts(self):
        day = quota_day()
        return sum(row.get("project_day") == day for row in self.rows.values())


class Publisher(asyncio.DatagramProtocol):
    def __init__(self, paths):
        self.paths = paths
        self.buffer = ClipBuffer(self._offer)
        self.uploads = Uploads(paths.ledger)
        self.queue = deque()
        self.settings = {}
        self.epoch = self.source = self.authorization = self.youtube = None
        self.shared = None
        self.test = None
        self.live = self.healthy = self.capturing = False
        self.checked_source = self.blocked_until = self.next_source = 0.0
        self.next_recovery = 0.0
        self.source_key = None
        self.source_message = ""
        self.action = self.model = self.error = None
        self.publisher = self.resolver = self.recovery = None
        self.latest_status = None

    def datagram_received(self, data, address):
        if self.capturing:
            self.buffer.accept(data, self.epoch, self.settings)

    def _offer(self, clip):
        key = sha256(f"{self.source}/{clip.match['id']}".encode()).hexdigest()[:32]
        if key in self.uploads.rows or len(self.queue) + bool(self.publisher) >= MAX_JOBS:
            return
        if self.test:
            if self.queue or self.publisher or any(
                row.get("test_request") == self.test and row["state"] in {"sending", "received", "confirmed", "uncertain"}
                for row in self.uploads.rows.values()
            ):
                return
        channel = self.youtube.channel["id"]
        settings = {**self.settings}
        if self.test:
            settings.update(visibility="private", notify_subscribers=False)
        self.queue.append(Job(key, clip, self.source, channel, settings, self.test, time.time() + TTL))

    def _capture(self, ready):
        self.capturing = ready
        if ready:
            save_json(self.paths.capture, {"epoch": self.epoch, "updated": time.time()})
        else:
            self.paths.capture.unlink(missing_ok=True)
            self.buffer.reset()

    def _status(self, phase, message=""):
        fields = {"phase": phase, "reason": message, "queued": len(self.queue) + bool(self.publisher),
                  "source": video_url(self.source), "model": self.model}
        if fields != self.latest_status or time.monotonic() - getattr(self, "status_at", 0) >= 5:
            self.status_at = time.monotonic()
            self.latest_status = fields
            save_json(self.paths.status, {**fields, "updated": time.time()})

    async def _resolve_source(self, key, youtube, url):
        try:
            source = await asyncio.to_thread(youtube.active_live, url)
        except YouTubeError as error:
            if key == self.source_key:
                self.source_message = str(error)
                if error.code == "quota":
                    self._block_quota()
                if error.code not in {"network", "priority"}:
                    self.source = None
            return
        if key == self.source_key:
            if source != self.source:
                self.buffer.reset()
            self.source = source
            self.source_message = "" if source else "Aguardando a live ficar ativa no YouTube."
            self.checked_source = time.monotonic()

    def _read_health(self):
        if not encoder_requested(self.paths.state):
            return False, True, None
        health = read_json(self.paths.health, {})
        epoch = health.get("epoch")
        fresh = bool(epoch and 0 <= time.time() - health.get("updated_at", 0) <= 12)
        stable = fresh and (health.get("fps", 0) >= 28 and health.get("skipped_pts", 100) <= 6
                            and health.get("encode_max_ms", 1000) < 160 and health.get("mux_max_ms", 1000) < 230)
        return True, stable, epoch if fresh else None

    def _connect(self, shared, client, oauth):
        auth = (shared, client, oauth)
        if self.authorization != auth:
            self.youtube = None
            self.authorization = auth
            self.shared = shared
            self.error = None
            self.queue.clear()
            self.next_recovery = 0
            if grant_matches(client, oauth):
                self.youtube = BoletimYouTube(shared, client, oauth, self.paths.runtime) if shared else YouTube(client, oauth)

    def _project_blocked(self):
        return bool(self.shared and read_json(self.paths.shared_quota, {}).get("day") == quota_day())

    def _quota(self):
        if self.uploads.used() >= self.settings["daily_limit"] or time.monotonic() < self.blocked_until:
            return True
        return bool(self.shared and (self.uploads.shared_attempts() >= self.settings["daily_limit"] or self._project_blocked()))

    def _block_quota(self):
        if self.shared:
            save_json(self.paths.shared_quota, {"day": quota_day()})
            self.error = PROJECT_LIMIT
        else:
            self.blocked_until = time.monotonic() + 15 * 60

    async def tick(self):
        settings = self.paths.read()
        test = read_json(self.paths.test, {})
        self.test = test.get("id") if test.get("pending") and test.get("expires", 0) >= time.time() and not settings["enabled"] else None
        self.settings = settings
        self.live, self.healthy, self.epoch = self._read_health()
        oauth = read_json(self.paths.oauth)
        shared, client = upload_account(self.paths, oauth)
        self._connect(shared, client, oauth)
        now = time.monotonic()
        priority = self.shared.wait_reason() if self.shared else None
        quota = self._quota()
        unresolved = any(row["state"] in {"sending", "received", "uncertain"} for row in self.uploads.rows.values())
        if (unresolved and self.youtube and not self.publisher and self.healthy and not priority and not self._project_blocked()
                and now >= self.next_recovery and (self.recovery is None or self.recovery.done())):
            self.next_recovery = now + (120 if self.shared else 20)
            self.recovery = asyncio.create_task(self._recover(self.youtube))
        allowed = (settings["enabled"] or self.test) and type(settings["audience"]) is bool and bool(self.youtube)
        source_key = (self.epoch, settings["live_url"], self.youtube.channel["id"]) if allowed and self.epoch else None
        if source_key != self.source_key:
            self.source_key = source_key
            self.source = None
            self.next_source = 0
            self.buffer.reset()
        if (source_key and not (self.shared and (quota or priority)) and now >= self.next_source
                and (self.resolver is None or self.resolver.done())):
            interval = (120 if self.source else 60) if self.shared else (25 if self.source else 12)
            self.next_source = now + interval
            self.resolver = asyncio.create_task(self._resolve_source(source_key, self.youtube, settings["live_url"]))
        if self.source and now - self.checked_source > (255 if self.shared else 55):
            self.source = None
        self._capture(bool(allowed and self.healthy and self.source and not quota and len(self.queue) < MAX_JOBS))
        self.queue = deque(job for job in self.queue if job.expires > time.time() and self._allowed_job(job))
        if self.publisher and self.publisher.done():
            self.publisher.result()
            self.publisher = None
        if not self.publisher and self.queue and not quota and self.healthy and not priority:
            self.publisher = asyncio.create_task(self._publish(self.queue.popleft(), self.youtube))
        if self.publisher and self.action:
            self._status(self.action, self.error or "")
        elif not self.youtube:
            self._status("connect", "Conecte o canal de Brawl pelo painel.")
        elif not allowed:
            self._status("disabled", "Ative os Shorts ou solicite um teste privado.")
        elif quota:
            self._status("quota", PROJECT_LIMIT if self.shared else self.error or "Limite de envios atingido.")
        elif priority:
            self._status("editorial", priority)
        elif self.live and not self.healthy:
            self._status("deferred", "O encoder tem prioridade. Os cortes aguardam a live estabilizar.")
        elif self.source:
            self._status("collecting", self.error or "Aguardando um lance de partida confirmado.")
        else:
            self._status("waiting", self.source_message if self.live else "Aguardando a próxima live do BoraBrawl.")

    def _allowed_job(self, job):
        if not self.youtube or self.youtube.channel["id"] != job.channel:
            return False
        if self.settings.get("live_url") != job.settings["live_url"] or self.settings.get("audience") != job.settings["audience"]:
            return False
        if job.test_id:
            return self.test == job.test_id
        return self.settings.get("enabled") is True and all(
            self.settings.get(key) == job.settings[key] for key in ("visibility", "notify_subscribers")
        )

    def _wait_reason(self, job, youtube):
        if self.youtube is not youtube or time.time() >= job.expires or not self._allowed_job(job):
            return "A janela de envio deste corte terminou."
        if not self.healthy:
            return "A live está usando a capacidade disponível."
        return self.shared.wait_reason() if self.shared else None

    async def _wait(self, job, youtube):
        while self.youtube is youtube and time.time() < job.expires and self._allowed_job(job):
            reason = self._wait_reason(job, youtube)
            if not reason:
                return True
            self.action = "deferred" if not self.healthy else "editorial"
            self.error = reason
            await asyncio.sleep(1)
        return False

    async def _publish(self, job, youtube):
        key = job.key
        try:
            if not await self._wait(job, youtube):
                return
            self.action, self.error = "rendering", None
            title, description, self.model = await asyncio.to_thread(metadata, job.clip, video_url(job.source), job.settings)
            if not await self._wait(job, youtube):
                return
            self.action = "rendering"
            media = await asyncio.to_thread(render, job.clip)
            if not await self._wait(job, youtube) or self._quota():
                return
            self.action, self.error = "uploading", None
            await self._send(job, youtube, media, title, description)
        except YouTubeError as error:
            self.error = str(error)
            if error.code == "quota":
                self._block_quota()
        except (OSError, ValueError, av.AVError):
            self.error = "O corte ficou incompleto. Aguarde o próximo lance."
            LOG.warning("Short descartado por falha ao renderizar ou registrar o envio.")
        finally:
            self.action = None
            if self.uploads.rows.get(key, {}).get("state") == "sending":
                self.uploads.set(key, state="uncertain")

    async def _send(self, job, youtube, media, title, description):
        key = job.key
        # Reserve a slot before contacting YouTube. A lost response must not create a new upload.
        project_slot = {"project_day": quota_day()} if self.shared else {}
        self.uploads.set(key, day=today(), state="sending", channel=job.channel, source=job.source, title=title,
                         visibility=job.settings["visibility"], test=bool(job.test_id), test_request=job.test_id,
                         length=len(media), **project_slot)
        try:
            session = await asyncio.to_thread(youtube.begin, len(media), title, description, job.settings, "borabrawl-" + key)
        except YouTubeError:
            self.uploads.set(key, state="rejected")
            raise
        self.uploads.set(key, session=session)
        offset, probe, failures = 0, False, 0
        while await self._wait(job, youtube):
            self.action, self.error = "uploading", None
            try:
                if isinstance(youtube, BoletimYouTube):
                    result = await asyncio.to_thread(
                        youtube.transfer, session, media, LIVE_RATE, lambda: self._wait_reason(job, youtube),
                    )
                elif probe:
                    result = await asyncio.to_thread(youtube.probe, session, len(media))
                else:
                    result = await asyncio.to_thread(youtube.send, session, media, offset, LIVE_RATE if self.live else None)
            except YouTubeError as error:
                if error.code == "priority":
                    await asyncio.sleep(1)
                    continue
                if error.code != "network" or failures >= 6:
                    raise
                failures += 1
                probe = True
                await asyncio.sleep(min(2 ** failures, 30))
                continue
            if video := result.get("video"):
                self.uploads.set(key, video=video, state="received", day=today())
                # The media need not be kept while YouTube indexes the receipt.
                del media
                await self._verify(youtube, key)
                return
            following = result["offset"]
            if following >= len(media) or following < 0 or not probe and following <= offset:
                probe = True
                failures += 1
                if failures > 6:
                    raise YouTubeError("network", "O YouTube não confirmou o avanço do envio.")
                await asyncio.sleep(2)
                continue
            offset, probe, failures = following, False, 0

    async def _verify(self, youtube, key):
        row = self.uploads.rows[key]
        try:
            verified = await asyncio.to_thread(youtube.verify, row["video"], row["visibility"])
        except YouTubeError as error:
            if error.code == "processing":
                self.uploads.set(key, state="rejected", session=None)
            raise
        if not verified:
            self.error = "Envio aceito. O YouTube ainda está confirmando o vídeo."
            return
        self.uploads.set(key, state="confirmed", session=None)
        if row["test"] and read_json(self.paths.test, {}).get("id") == row.get("test_request"):
            self.paths.test.unlink(missing_ok=True)
        LOG.info("Short confirmado pelo YouTube (%s).", "teste privado" if row["test"] else "publicação automática")

    async def _recover(self, youtube):
        for key, row in list(self.uploads.rows.items()):
            if row.get("channel") != youtube.channel["id"] or row["updated"] < time.time() - 86400:
                continue
            try:
                if row["state"] in {"sending", "uncertain"}:
                    if not row.get("session"):
                        self.uploads.set(key, state="expired", session=None)
                        continue
                    result = await asyncio.to_thread(youtube.probe, row["session"], row["length"])
                    if video := result.get("video"):
                        self.uploads.set(key, video=video, state="received", day=row["day"])
                    else:
                        self.uploads.set(key, state="expired", session=None)
                if self.uploads.rows[key]["state"] == "received":
                    await self._verify(youtube, key)
            except YouTubeError as error:
                if error.code == "quota":
                    self._block_quota()
                    return
                if error.code == "missing" and row["state"] != "received":
                    self.uploads.set(key, state="expired", session=None)
                else:
                    self.error = str(error)


async def serve(paths):
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopping.set)
    paths.runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths.capture.unlink(missing_ok=True)
    paths.socket.unlink(missing_ok=True)
    publisher = Publisher(paths)
    transport, _ = await loop.create_datagram_endpoint(lambda: publisher, local_addr=str(paths.socket), family=socket.AF_UNIX)
    try:
        while not stopping.is_set():
            try:
                await publisher.tick()
            except (OSError, ValueError, TypeError, YouTubeError) as error:
                publisher._connect(None, None, None)
                publisher._capture(False)
                publisher._status("error", str(error) if isinstance(error, YouTubeError) else "Confira a configuração de Shorts no painel.")
            try:
                await asyncio.wait_for(stopping.wait(), timeout=1)
            except TimeoutError:
                pass
    finally:
        transport.close()
        paths.capture.unlink(missing_ok=True)
        paths.socket.unlink(missing_ok=True)
        for task in (publisher.publisher, publisher.resolver, publisher.recovery):
            if task:
                task.cancel()
        for key, row in list(publisher.uploads.rows.items()):
            if row["state"] == "sending":
                publisher.uploads.set(key, state="uncertain")
        publisher._status("stopped", "Publicador de Shorts parado.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    av.logging.set_level(av.logging.PANIC)
    asyncio.run(serve(ShortsPaths(state=args.state_dir, config=args.config_dir)))


if __name__ == "__main__":
    main()
