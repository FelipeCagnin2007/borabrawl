"""YouTube OAuth and resumable uploads for the separately authorized Brawl channel."""

from base64 import urlsafe_b64encode
from hashlib import sha256
import re
import secrets
import time
from urllib.parse import urlencode, urlsplit

import requests

from .shorts_config import CHANNEL_ID, VIDEO_ID, video_id


AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE = "https://oauth2.googleapis.com/revoke"
YT = "https://www.googleapis.com/youtube/v3/"
UPLOAD = "https://www.googleapis.com/upload/youtube/v3/videos"
SCOPES = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
)
CHUNK = 256 * 1024


class YouTubeError(RuntimeError):
    def __init__(self, code, message="O YouTube recusou a operação."):
        super().__init__(message)
        self.code = code


def _request(method, url, *, expected=(200,), **kwargs):
    try:
        response = requests.request(method, url, timeout=(5, 18), allow_redirects=False, **kwargs)
    except requests.RequestException:
        raise YouTubeError("network", "A comunicação com o YouTube expirou.") from None
    if response.status_code not in expected:
        try:
            error = response.json()["error"]
            code = (error.get("errors") or [{}])[0].get("reason") if isinstance(error, dict) else error
        except (ValueError, TypeError, KeyError, IndexError):
            code = None
        if code in {"quotaExceeded", "dailyLimitExceeded", "uploadLimitExceeded", "rateLimitExceeded",
                    "userRateLimitExceeded"} or response.status_code == 429:
            raise YouTubeError("quota", "Limite de envio do YouTube atingido. A publicação foi adiada.")
        if code in {"invalid_grant", "authError", "invalidCredentials"} or response.status_code == 401:
            raise YouTubeError("auth", "Conecte o canal novamente pelo painel.")
        if response.status_code in {404, 410}:
            raise YouTubeError("missing", "O recurso ou a sessão de envio expirou.")
        if response.status_code >= 500:
            raise YouTubeError("network", "O YouTube está temporariamente indisponível.")
        if code == "liveStreamingNotEnabled":
            raise YouTubeError("source", "Informe o link da live na aba Shorts.")
        raise YouTubeError("rejected", f"O YouTube recusou a operação (HTTP {response.status_code}).")
    return response


def _json(response):
    try:
        return response.json()
    except ValueError:
        raise YouTubeError("network", "O YouTube retornou uma resposta incompleta.") from None


def desktop_client(document):
    client = document.get("installed") if isinstance(document, dict) else None
    if not isinstance(client, dict):
        raise ValueError("Use o JSON de um cliente OAuth do tipo App para computador.")
    identity, secret, project = (client.get(key) for key in ("client_id", "client_secret", "project_id"))
    if (not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]{10,150}\.apps\.googleusercontent\.com", identity)
            or not isinstance(secret, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,150}", secret)
            or not isinstance(project, str) or not re.fullmatch(r"[a-z0-9-]{5,90}", project)):
        raise ValueError("O arquivo OAuth do Google está incompleto.")
    if "boletim" in project:
        raise ValueError("Use o projeto OAuth dedicado ao BoraBrawl.")
    return {"client_id": identity, "client_secret": secret, "project_id": project}


def consent(client, redirect):
    state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
    challenge = urlsafe_b64encode(sha256(verifier.encode()).digest()).rstrip(b"=").decode("ascii")
    query = urlencode({"client_id": client["client_id"], "redirect_uri": redirect, "response_type": "code",
                       "scope": " ".join(SCOPES), "state": state, "prompt": "consent select_account",
                       "access_type": "offline", "code_challenge": challenge, "code_challenge_method": "S256"})
    return AUTHORIZE + "?" + query, state, verifier


def _token(client, **kwargs):
    values = {key: client[key] for key in ("client_id", "client_secret")}
    result = _json(_request("POST", TOKEN_URL, data={**values, **kwargs}))
    if not result.get("access_token"):
        raise YouTubeError("auth", "O Google não retornou uma autorização utilizável.")
    return result


def redeem(client, code, redirect, verifier, *, identify=None):
    data = _token(client, grant_type="authorization_code", code=code, redirect_uri=redirect, code_verifier=verifier)
    if not set(SCOPES).issubset(data.get("scope", "").split()) or not data.get("refresh_token"):
        raise YouTubeError("auth", "Autorize o envio e a leitura do canal para continuar.")
    channel = (identify or identity)(data["access_token"])
    return {"refresh_token": data["refresh_token"], "channel": channel, "client_id": client["client_id"]}


def _headers(access):
    return {"Authorization": "Bearer " + access}


def _get(access, resource, **params):
    return _json(_request("GET", YT + resource, headers=_headers(access), params=params)).get("items", [])


def identity(access):
    return identify_channel(lambda resource, **params: _get(access, resource, **params))


def identify_channel(get):
    items = get("channels", part="snippet", mine="true", maxResults=2)
    if len(items) != 1 or not CHANNEL_ID.fullmatch(items[0].get("id", "")):
        raise YouTubeError("channel", "Escolha um único canal de Brawl no consentimento do Google.")
    row = items[0]
    title, handle = row["snippet"]["title"], row["snippet"].get("customUrl", "")
    if handle.casefold().lstrip("@") == "boletimbinario" or title.casefold().strip() == "boletim binário":
        raise YouTubeError("channel", "Escolha o canal de Brawl. O Boletim Binário está bloqueado.")
    official = get("channels", part="id", forHandle="@boletimbinario")
    if any(item.get("id") == row["id"] for item in official):
        raise YouTubeError("channel", "Escolha o canal de Brawl. O Boletim Binário está bloqueado.")
    return {"id": row["id"], "title": title, "handle": handle}


def revoke(refresh):
    _request("POST", REVOKE, expected=(200, 400), data={"token": refresh})


def valid_session(url):
    if not isinstance(url, str):
        return False
    parts = urlsplit(url)
    return (parts.scheme == "https" and parts.netloc in
            {"www.googleapis.com", "youtube.googleapis.com", "upload.youtube.com"}
            and parts.path == "/upload/youtube/v3/videos" and "upload_id=" in parts.query
            and not parts.fragment)


def _reply(response):
    if response.status_code == 308:
        found = re.fullmatch(r"bytes=0-(\d+)", response.headers.get("Range", ""))
        return {"offset": int(found[1]) + 1 if found else 0}
    body = _json(response)
    if not VIDEO_ID.fullmatch(body.get("id", "")):
        raise YouTubeError("network", "A confirmação do envio do YouTube ficou pendente.")
    return {"video": body["id"]}


class YouTube:
    def __init__(self, client, oauth):
        if not client or not oauth or client.get("client_id") != oauth.get("client_id"):
            raise YouTubeError("auth", "Conecte o canal de Brawl pelo painel.")
        self.client, self.oauth = client, oauth
        self.channel = oauth["channel"]
        self._access, self._expires = None, 0

    def identify(self, access):
        return identity(access)

    def get(self, resource, **params):
        return _get(self.access(), resource, **params)

    def request(self, method, url, **kwargs):
        headers = {**_headers(self.access()), **kwargs.pop("headers", {})}
        return _request(method, url, headers=headers, **kwargs)

    def access(self):
        if time.monotonic() >= self._expires:
            value = _token(self.client, grant_type="refresh_token", refresh_token=self.oauth["refresh_token"])
            access = value["access_token"]
            if self.identify(access)["id"] != self.channel["id"]:
                raise YouTubeError("channel", "O canal do Google mudou. Confirme o canal de destino no painel.")
            self._access = access
            self._expires = time.monotonic() + max(1, int(value.get("expires_in", 3600)) - 60)
        return self._access

    def active_live(self, url):
        if reference := video_id(url):
            rows = self.get("videos", part="liveStreamingDetails", id=reference)
            if rows and (live := rows[0].get("liveStreamingDetails", {})).get("actualStartTime") and not live.get("actualEndTime"):
                return reference
            return None
        rows = self.get("liveBroadcasts", part="snippet,status", broadcastStatus="active",
                        broadcastType="all", maxResults=50)
        active = [row["id"] for row in rows if row.get("status", {}).get("lifeCycleStatus") == "live"
                  and row.get("snippet", {}).get("channelId") == self.channel["id"] and VIDEO_ID.fullmatch(row.get("id", ""))]
        if len(active) > 1:
            raise YouTubeError("source", "Mais de uma live está ativa. Informe o link da transmissão.")
        return active[0] if active else None

    def begin(self, length, title, description, settings, marker):
        headers = {"X-Upload-Content-Length": str(length),
                   "X-Upload-Content-Type": "video/mp4"}
        body = {
            "snippet": {"title": title, "description": description, "categoryId": "20", "defaultLanguage": "pt-BR",
                        "tags": ["Brawl Stars", "BoraBrawl", marker]},
            "status": {"privacyStatus": settings["visibility"], "selfDeclaredMadeForKids": settings["audience"]},
        }
        response = self.request("POST", UPLOAD, expected=(200, 201), headers=headers, json=body, params={
            "part": "snippet,status", "uploadType": "resumable",
            "notifySubscribers": str(settings["notify_subscribers"]).lower(),
        })
        session = response.headers.get("Location")
        if not valid_session(session):
            raise YouTubeError("network", "O YouTube retornou uma sessão de upload inválida.")
        return session

    def probe(self, session, length):
        if not valid_session(session):
            raise YouTubeError("missing", "A sessão de envio expirou.")
        return _reply(self.request("PUT", session, expected=(200, 201, 308), headers={
            "Content-Length": "0", "Content-Range": f"bytes */{length}",
        }, data=b""))

    def send(self, session, media, offset, rate=None):
        if not valid_session(session) or not 0 <= offset < len(media):
            raise YouTubeError("network", "O YouTube retornou um intervalo inválido para o envio.")
        end = min(offset + CHUNK, len(media))
        body = media[offset:end]
        return _reply(self.request("PUT", session, expected=(200, 201, 308), headers={
            "Content-Type": "video/mp4", "Content-Length": str(len(body)),
            "Content-Range": f"bytes {offset}-{end - 1}/{len(media)}",
        }, data=PacedChunk(body, rate) if rate else body))

    def verify(self, video, visibility):
        rows = self.get("videos", part="snippet,status", id=video)
        if not rows:
            return False
        row = rows[0]
        if row["snippet"]["channelId"] != self.channel["id"] or row["status"]["privacyStatus"] != visibility:
            raise YouTubeError("channel", "O YouTube retornou outro canal ou outra visibilidade. Confira no Studio.")
        processing = row["status"].get("uploadStatus")
        if processing in {"failed", "rejected", "deleted"}:
            raise YouTubeError("processing", "O YouTube rejeitou o processamento do Short. Confira no Studio.")
        return processing == "processed"


class PacedChunk:
    def __init__(self, data, rate):
        self.data, self.rate = data, rate

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        start = time.monotonic()
        for offset in range(0, len(self.data), 16_384):
            if remaining := start + offset / self.rate - time.monotonic():
                time.sleep(max(0, remaining))
            yield self.data[offset:offset + 16_384]
