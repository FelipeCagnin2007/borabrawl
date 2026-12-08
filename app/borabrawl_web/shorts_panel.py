"""Loopback dashboard endpoints for Shorts and Telegram pairing."""

import asyncio
import secrets
import time
from uuid import uuid4

from aiohttp import web

from circuit_policy import read_json, save_json
from .operations import TOKEN, _send, pair_telegram
from .shorts_boletim import grant_matches, upload_account
from .shorts_config import ShortsPaths, save_live_key, status, validate_settings
from .shorts_youtube import YouTubeError, consent, desktop_client, redeem, revoke


AUTH_LIFETIME = 8 * 60


class ShortsPanel:
    def __init__(self, origin, paths=None):
        self.paths = paths or ShortsPaths()
        self.redirect = origin + "/api/shorts/oauth/callback"
        self.attempt = self.candidate = None
        self.oauth_note = ""
        self.pairing = None
        self.telegram = {}

    def routes(self, app):
        app.router.add_get("/api/shorts", self.short_status)
        app.router.add_put("/api/shorts", self.save_settings)
        app.router.add_post(r"/api/shorts/{action:client|connect|confirm|disconnect|test|activate|pause|live-key}",
                            self.short_action)
        app.router.add_get("/api/shorts/oauth/callback", self.callback)
        app.router.add_get("/api/telegram", self.telegram_status)
        app.router.add_post(r"/api/telegram/{action:pair|test}", self.telegram_action)
        app.on_shutdown.append(self.close)

    async def close(self, app):
        if self.pairing is not None:
            self.pairing.cancel()
            await asyncio.gather(self.pairing, return_exceptions=True)

    async def _body(self, request):
        if not request.can_read_body:
            return {}
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Dados inválidos.")
        return body

    def _view(self):
        if self.candidate and self.candidate[0] < time.monotonic():
            self.candidate = None
        view = status(self.paths)
        note = self.oauth_note
        if self.paths.shared_publisher.is_file():
            view.update(provider="boletim", client_configured=False)
            grant = read_json(self.paths.oauth, {})
            try:
                _, client = upload_account(self.paths, grant)
                view["client_configured"] = True
            except (OSError, ValueError, YouTubeError) as error:
                client = None
                note = str(error) if isinstance(error, YouTubeError) else "Confira a configuração do publicador."
            if not grant_matches(client, grant):
                view.update(channel=None, tested=False)
        return {**view, "candidate": self.candidate[1]["channel"] if self.candidate else None, "oauth_note": note}

    async def short_status(self, request):
        try:
            return web.json_response(self._view())
        except RuntimeError as error:
            return _error(error, 503)

    async def save_settings(self, request):
        try:
            body = await self._body(request)
            existing = self.paths.read()
            if "enabled" in body:
                raise ValueError("Use o botão de ativação para autorizar a publicação automática.")
            candidate = validate_settings({**existing, **body})
            trigger = ("visibility", "audience", "notify_subscribers")
            if any(candidate[key] != existing[key] for key in trigger):
                candidate["enabled"] = False
            save_json(self.paths.settings, candidate)
            return web.json_response(self._view())
        except (ValueError, TypeError, OSError, RuntimeError) as error:
            return _error(error)

    def _disable(self):
        save_json(self.paths.settings, {**self.paths.read(), "enabled": False})
        self.paths.test.unlink(missing_ok=True)

    async def short_action(self, request):
        try:
            body = await self._body(request)
            action = request.match_info["action"]
            if action == "client":
                if self.paths.shared_publisher.is_file():
                    raise ValueError("O publicador do Boletim Binário já fornece o cliente OAuth.")
                client = desktop_client(body.get("client"))
                former = read_json(self.paths.oauth_client)
                if former and former != client:
                    self._disable()
                    self.paths.oauth.unlink(missing_ok=True)
                save_json(self.paths.oauth_client, client)
                self.candidate = self.attempt = None
                self.oauth_note = ""
            elif action == "connect":
                shared, client = upload_account(self.paths)
                if not client:
                    raise ValueError("Importe o JSON do cliente OAuth do BoraBrawl.")
                url, state, verifier = consent(client, self.redirect)
                self.attempt = (time.monotonic() + AUTH_LIFETIME, state, verifier, client, shared)
                self.candidate = None
                self.oauth_note = ""
                return web.json_response({"url": url})
            elif action == "confirm":
                if (not self.candidate or self.candidate[0] < time.monotonic()
                        or self.candidate[1]["channel"]["id"] != body.get("channel")):
                    raise ValueError("Conecte o canal pelo Google e confirme o canal exibido.")
                if self.paths.shared_publisher.is_file() or self.candidate[1].get("provider"):
                    _, client = upload_account(self.paths, self.candidate[1])
                    if not grant_matches(client, self.candidate[1]):
                        raise ValueError("O publicador mudou. Conecte o canal novamente.")
                self._disable()
                save_json(self.paths.oauth, self.candidate[1])
                self.candidate = None
            elif action == "disconnect":
                oauth = read_json(self.paths.oauth, {})
                self._disable()
                self.paths.oauth.unlink(missing_ok=True)
                self.candidate = self.attempt = None
                if oauth and oauth.get("provider") != "boletim" and not self.paths.shared_publisher.is_file():
                    await asyncio.to_thread(revoke, oauth["refresh_token"])
            elif action == "pause":
                self._disable()
            elif action == "live-key":
                save_live_key(self.paths, body.get("key"))
            else:
                self._publication(action, body)
            return web.json_response(self._view())
        except (ValueError, TypeError, OSError, RuntimeError) as error:
            return _error(error)

    def _publication(self, action, body):
        current = self._view()
        settings = current["settings"]
        if not current["channel"] or type(settings["audience"]) is not bool:
            raise ValueError("Conecte o canal e salve a configuração de público antes de enviar.")
        if action == "test":
            if settings["enabled"]:
                raise ValueError("Pause a publicação automática para fazer um teste privado.")
            if current["test"].get("pending") and current["test"].get("expires", 0) >= time.time():
                raise ValueError("Já há um teste privado aguardando um lance da live.")
            save_json(self.paths.test, {"pending": True, "expires": time.time() + 3600, "id": uuid4().hex})
        elif action == "activate":
            if not current["tested"]:
                raise ValueError("Aguarde a confirmação de um Short privado neste canal.")
            if body.get("confirmed") is not True or current["channel"]["id"] != body.get("channel"):
                raise ValueError("Confirme a autorização de publicação no canal exibido.")
            save_json(self.paths.settings, {**settings, "enabled": True})
            self.paths.test.unlink(missing_ok=True)

    async def callback(self, request):
        query = request.query
        attempt = self.attempt
        if not attempt or attempt[0] < time.monotonic() or not secrets.compare_digest(attempt[1], query.get("state", "")):
            return web.Response(text="A autorização expirou. Inicie a conexão novamente pelo painel.", status=400,
                                headers={"Referrer-Policy": "no-referrer"})
        self.attempt = None
        self.oauth_note = ""
        try:
            if not query.get("code"):
                raise YouTubeError("auth", "A autorização do Google foi cancelada.")
            shared = attempt[4]
            options = {"identify": shared.identify} if shared else {}
            result = await asyncio.to_thread(redeem, attempt[3], query["code"], self.redirect, attempt[2], **options)
            if shared:
                result["provider"] = "boletim"
            current, client = upload_account(self.paths, result)
            if current == shared and client == attempt[3] and self.attempt is None:
                self.candidate = (time.monotonic() + AUTH_LIFETIME, result)
        except (OSError, ValueError, YouTubeError) as error:
            self.oauth_note = str(error) if isinstance(error, YouTubeError) else "O canal não pôde ser conectado."
        return web.HTTPSeeOther(location="/#shorts", headers={"Referrer-Policy": "no-referrer"})

    def _telegram_view(self):
        return {"paired": (self.paths.config / "telegram.json").is_file(), **self.telegram}

    async def telegram_status(self, request):
        return web.json_response(self._telegram_view())

    async def telegram_action(self, request):
        try:
            if request.match_info["action"] == "test":
                config = read_json(self.paths.config / "telegram.json")
                if not config or not await _send(config, "BoraBrawl · alerta de teste"):
                    raise ValueError("O teste não chegou. Confira o pareamento do Telegram.")
                return web.json_response({**self._telegram_view(), "message": "Alerta de teste enviado."})
            token = (await self._body(request)).get("token")
            if not isinstance(token, str) or not TOKEN.fullmatch(token.strip()):
                raise ValueError("Informe o token do bot criado no BotFather.")
            if self.pairing and not self.pairing.done():
                raise ValueError("Já há um pareamento do Telegram em andamento.")
            self.telegram = {"phase": "checking"}
            self.pairing = asyncio.create_task(self._pair(token.strip()))
            return web.json_response(self._telegram_view())
        except (ValueError, OSError, RuntimeError) as error:
            return _error(error)

    async def _pair(self, token):
        def code(username, value):
            self.telegram = {"phase": "pending", "username": username, "code": value, "expires": time.time() + 175}

        try:
            await pair_telegram(self.paths.config, token, code)
            self.telegram = {"phase": "paired"}
        except (OSError, ValueError, RuntimeError) as error:
            self.telegram = {"phase": "error", "message": _message(error)}


def _message(error):
    return str(error) if isinstance(error, (ValueError, RuntimeError)) else "O BoraBrawl não conseguiu salvar a configuração."


def _error(error, code=400):
    return web.json_response({"error": _message(error)}, status=code)
