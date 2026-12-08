"""A secondary channel for the Boletim Binário publishing engine."""

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import importlib
from io import BytesIO
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from zoneinfo import ZoneInfo

from circuit_policy import read_json
from .shorts_config import CHANNEL_ID, VIDEO_ID
from .shorts_youtube import CHUNK, PacedChunk, UPLOAD, YouTube, YouTubeError, _request, identify_channel, valid_session


PACIFIC = ZoneInfo("America/Los_Angeles")
EDITORIAL_BUSY = "O Boletim Binário tem prioridade. Os Shorts aguardam a operação editorial terminar."
EDITORIAL_UNKNOWN = "Os Shorts aguardam a verificação da operação do Boletim Binário."
PROJECT_LIMIT = "Envios do BoraBrawl pausados para preservar a cota do projeto do Boletim Binário."


def quota_day():
    return datetime.now(PACIFIC).date().isoformat()


def upload_account(paths, grant=None):
    shared = BoletimPublisher.for_paths(paths)
    client = shared.client(grant) if shared else read_json(paths.oauth_client)
    return shared, client


def grant_matches(client, grant):
    return (client and grant and client.get("provider") == grant.get("provider")
            and client["client_id"] == grant.get("client_id"))


@lru_cache(maxsize=4)
def publisher_engine(root):
    name = "_boletim_publisher_" + sha256(os.fsencode(root)).hexdigest()[:16]
    package = ModuleType(name)
    package.__path__ = [str(root / "newsroom")]
    sys.modules[name] = package
    engine = importlib.import_module(name + ".youtube")
    if engine.UPLOAD != UPLOAD:
        raise ValueError("A versão do publicador do Boletim Binário é incompatível.")
    # This isolated copy uses short, paced blocks. The editorial process keeps its own defaults.
    engine.CHUNK = CHUNK
    return engine


@dataclass(frozen=True)
class BoletimPublisher:
    source: Path
    credentials: Path
    lock: Path

    @classmethod
    def for_paths(cls, paths):
        raw = read_json(paths.shared_publisher)
        if raw is None:
            return None
        try:
            values = [Path(raw[key]) for key in ("source", "credentials", "lock")]
        except (KeyError, TypeError):
            raise ValueError("A configuração do publicador do Boletim Binário está incompleta.") from None
        if not all(value.is_absolute() for value in values):
            raise ValueError("Os caminhos do publicador do Boletim Binário precisam ser absolutos.")
        return cls(*values)

    def client(self, grant=None):
        try:
            info = self.credentials.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError
            raw = read_json(self.credentials, {})
            identity, secret, editorial_grant = (raw[key] for key in ("client_id", "client_secret", "refresh_token"))
            if not re.fullmatch(r"[A-Za-z0-9_-]{10,150}\.apps\.googleusercontent\.com", identity):
                raise ValueError
            if not re.fullmatch(r"[A-Za-z0-9_-]{8,150}", secret) or not isinstance(editorial_grant, str) or not editorial_grant:
                raise ValueError
            publisher_engine(self.source)
        except (OSError, KeyError, TypeError, ValueError, ImportError, AttributeError):
            raise YouTubeError("auth", "Confira a instalação local do publicador do Boletim Binário.") from None
        if grant and secrets.compare_digest(grant.get("refresh_token", ""), editorial_grant):
            raise YouTubeError("channel", "Autorize o canal de Brawl separadamente do canal do Boletim Binário.")
        return {"client_id": identity, "client_secret": secret, "provider": "boletim"}

    def wait_reason(self):
        # Observe the editorial lock in the kernel without acquiring it or delaying a job.
        try:
            lock = self.lock.stat()
            device, inode = lock.st_dev, lock.st_ino
            key = (os.major(device), os.minor(device), inode)
            with Path("/proc/locks").open(encoding="ascii") as entries:
                for line in entries:
                    columns = line.split()
                    if len(columns) >= 8 and columns[1] == "FLOCK":
                        major, minor, owned_inode = columns[5].split(":")
                        if (int(major, 16), int(minor, 16), int(owned_inode)) == key:
                            return EDITORIAL_BUSY
        except (OSError, ValueError):
            return EDITORIAL_UNKNOWN
        return None

    def identify(self, access):
        channel = self.channel(access)

        def get(resource, **params):
            items = channel.get(resource, params).get("items", [])
            if "forHandle" in params and not any(CHANNEL_ID.fullmatch(row.get("id", "")) for row in items):
                raise YouTubeError("channel", "O publicador não conseguiu verificar o canal do Boletim Binário.")
            return items

        return identify_channel(get)

    def channel(self, access, *, rate=None, keep_going=None):
        engine = publisher_engine(self.source)

        class SecondaryChannel(engine.Channel):
            def __init__(self):
                self.http = PublisherSession(access, rate, keep_going)

        return SecondaryChannel()


class PublisherSession:
    """Use a separate bearer token with the newsroom channel's publishing methods."""

    def __init__(self, access, rate, keep_going):
        self.access, self.rate, self.keep_going = access, rate, keep_going

    def request(self, method, url, *, expected=(200,), **kwargs):
        if self.keep_going and (reason := self.keep_going()):
            raise YouTubeError("priority", reason)
        headers = {**kwargs.pop("headers", {}), "Authorization": "Bearer " + self.access}
        data = kwargs.get("data")
        if self.rate and data:
            kwargs["data"] = PacedChunk(data, self.rate)
            headers["Content-Length"] = str(len(data))
        # The original engine supplies its own defaults. Shorts use the shorter transport timeout.
        kwargs.pop("timeout", None)
        kwargs.pop("allow_redirects", None)
        return _request(method, url, expected=expected, headers=headers, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def put(self, url, **kwargs):
        return self.request("PUT", url, expected=(200, 201, 308), **kwargs)


class MemoryVideo:
    def __init__(self, media):
        self.media = media

    def open(self, mode):
        return BytesIO(self.media)


class BoletimYouTube(YouTube):
    def __init__(self, publisher, client, oauth, runtime):
        super().__init__(client, oauth)
        self.publisher = publisher
        self.runtime = runtime

    def identify(self, access):
        return self.publisher.identify(access)

    def get(self, resource, **params):
        channel = self.publisher.channel(self.access(), keep_going=self.publisher.wait_reason)
        return channel.get(resource, params).get("items", [])

    def request(self, method, url, **kwargs):
        channel = self.publisher.channel(self.access(), keep_going=self.publisher.wait_reason)
        return channel.http.request(method, url, **kwargs)

    def transfer(self, session, media, rate, keep_going):
        if not valid_session(session):
            raise YouTubeError("missing", "A sessão de envio expirou.")
        channel = self.publisher.channel(self.access(), rate=rate, keep_going=keep_going)
        state = {"session": session}
        with TemporaryDirectory(dir=self.runtime) as receipt:
            try:
                channel.transfer(MemoryVideo(media), len(media), state, Path(receipt) / "receipt.json", None)
            except YouTubeError:
                raise
            except (RuntimeError, KeyError, ValueError):
                raise YouTubeError("network", "O publicador ainda não confirmou o bloco enviado.") from None
        if not VIDEO_ID.fullmatch(state.get("id", "")):
            raise YouTubeError("network", "O publicador ainda não confirmou o vídeo enviado.")
        return {"video": state["id"]}
