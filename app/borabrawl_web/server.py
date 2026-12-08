from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import time

from aiohttp import WSMsgType, web
import cv2


LOG = logging.getLogger(__name__)
STATIC = Path(__file__).with_name("static")
APP = Path(__file__).resolve().parent.parent


class Panel:
    def __init__(self, session, port):
        self.session = session
        self.host = f"127.0.0.1:{port}"
        self.origin = f"http://{self.host}"
        self.viewers = set()
        self._jpeg_lock = asyncio.Lock()
        self._jpeg_id = 0
        self._jpeg = b""
        self._stream_readers = 0
        self._touch_lock = asyncio.Lock()
        self._touch_owner = None

    @web.middleware
    async def same_origin(self, request, handler):
        if request.host != self.host:
            raise web.HTTPForbidden()
        if (request.method not in {"GET", "HEAD"} or request.path == "/ws") and request.headers.get("Origin") != self.origin:
            raise web.HTTPForbidden()
        response = await handler(request)
        if not response.prepared:
            versioned = request.path in {"/static/panel.css", "/static/panel.js", "/static/trophies.js", "/static/shorts.js"} and request.query.get("v")
            icon = request.path.startswith("/static/game-icons/") and request.path.endswith(".webp")
            response.headers["Cache-Control"] = ("private, max-age=604800, immutable" if versioned or icon else "no-store")
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                f"base-uri 'none'; frame-ancestors 'none'; connect-src 'self' ws://{self.host}"
            )
        return response

    def application(self):
        app = web.Application(middlewares=[self.same_origin], client_max_size=128 * 1024)
        app.router.add_get("/", self.index)
        app.router.add_static("/static", STATIC)
        app.router.add_get("/api/status", self.status)
        app.router.add_get("/api/trophies", self.trophies)
        app.router.add_get("/api/setup", self.get_setup)
        app.router.add_put("/api/setup", self.save_setup)
        app.router.add_post("/api/game/open", self.open_game)
        app.router.add_post(r"/api/bot/{action:start|start-circuit|start-prestige|start-collab|pause|resume|stop|stop-at-lobby|review-continue}", self.command)
        app.router.add_post("/api/bot/selection", self.select_gameplay)
        app.router.add_post("/api/telegram/collab/config", self.configure_collab)
        app.router.add_post("/api/telegram/collab/team", self.authorize_collab_room)
        app.router.add_get("/api/telegram/collab/request", self.pending_collab)
        app.router.add_post("/api/telegram/collab/request", self.confirm_collab)
        app.router.add_post(r"/api/live/{action:start|stop}", self.live_command)
        app.router.add_put("/api/training/plan", self.save_training_plan)
        app.router.add_post(r"/api/training/{action:start|pause|resume|stop|rollback/[a-f0-9]+}", self.training_command)
        app.router.add_get("/api/performance", self.performance)
        app.router.add_get("/api/performance/audit.csv", self.performance_audit)
        app.router.add_get("/api/replay/{round}/{match}/{scene}", self.replay)
        app.router.add_get("/ws", self.websocket)
        from .shorts_panel import ShortsPanel

        ShortsPanel(self.origin).routes(app)
        app.on_shutdown.append(self.close_viewers)
        return app

    async def index(self, request):
        return web.FileResponse(STATIC / "index.html")

    async def status(self, request):
        if request.query.get("view") == "compact":
            return web.json_response(await asyncio.to_thread(self.session.status, compact=True))
        return web.json_response(await asyncio.to_thread(self.session.status))

    async def trophies(self, request):
        try:
            snapshot = await asyncio.to_thread(self.session.trophy_panel.snapshot,
                                               request.query.get("period", "7d"),
                                               request.query.getall("brawler", None))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(snapshot)

    async def get_setup(self, request):
        return web.json_response(await asyncio.to_thread(self.session.setup))

    async def save_setup(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError()
        except (ValueError, TypeError):
            return web.json_response({"error": "O plano de partidas é inválido."}, status=400)
        return await self.mutate(self.session.save_setup, payload)

    async def command(self, request):
        return await self.mutate(self.session.command, request.match_info["action"])

    async def select_gameplay(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError()
        except (ValueError, TypeError):
            return web.json_response({"error": "Seleção de jogo inválida."}, status=400)
        return await self.mutate(self.session.select_gameplay, payload)

    @staticmethod
    def require_telegram(request):
        from circuit_policy import read_json
        from .operations import TELEGRAM_LOCAL_HEADER, telegram_local_key

        config = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "borabrawl"
        try:
            pair = read_json(config / "telegram.json", {})
        except (ValueError, OSError):
            raise web.HTTPForbidden() from None
        expected = telegram_local_key(pair) if isinstance(pair, dict) else None
        supplied = request.headers.get(TELEGRAM_LOCAL_HEADER, "").encode()
        if not expected or not hmac.compare_digest(supplied, expected.encode()):
            raise web.HTTPForbidden()

    async def _collab_mutation(self, request, operation):
        self.require_telegram(request)
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError()
        except (ValueError, TypeError):
            return web.json_response({"error": "Pedido do Collab inválido."}, status=400)
        return await self.mutate(operation, payload)

    async def configure_collab(self, request):
        return await self._collab_mutation(request, self.session.configure_collab)

    async def authorize_collab_room(self, request):
        return await self._collab_mutation(request, self.session.authorize_collab_room)

    async def pending_collab(self, request):
        self.require_telegram(request)
        return web.json_response(await asyncio.to_thread(self.session.pending_collab))

    async def confirm_collab(self, request):
        return await self._collab_mutation(request, self.session.confirm_collab)

    async def open_game(self, request):
        return await self.mutate(self.session.show_game, None)

    async def live_command(self, request):
        return await self.mutate(self.session.command_live, request.match_info["action"])

    async def training_command(self, request):
        return await self.mutate(self.session.command_training, request.match_info["action"])

    async def save_training_plan(self, request):
        try:
            payload = await request.json()
        except (ValueError, TypeError):
            return web.json_response({"error": "O plano de treino é inválido."}, status=400)
        return await self.mutate(self.session.save_training_plan, payload)

    async def performance(self, request):
        from .performance import performance

        try:
            return web.json_response(await asyncio.to_thread(performance, request.query))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def performance_audit(self, request):
        from .performance import performance_csv

        try:
            content = await asyncio.to_thread(performance_csv, request.query)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.Response(text=content, content_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="borabrawl-partidas.csv"'})

    async def replay(self, request):
        from .performance import replay_scene

        path = replay_scene(request.match_info["round"], request.match_info["match"], request.match_info["scene"])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def mutate(self, operation, arg):
        from .session import Conflict

        try:
            return web.json_response(await asyncio.to_thread(operation, arg))
        except Conflict as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except (ValueError, TypeError) as exc:
            return web.json_response({"error": str(exc) or "Dados inválidos."}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=503)

    @staticmethod
    def encode_frame(frame):
        height, width = frame.raw.shape[:2]
        bgr = cv2.cvtColor(frame.raw, cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        return struct.pack(">IHH", frame.geometry, width, height) + jpg.tobytes() if ok else b""

    async def send_frames(self, ws, *, game_only=False, timestamps=False, preview=False, shorts=False):
        last_id = 0
        game_visible = False
        next_focus_check = 0.0
        next_shorts = 0.0
        clock = asyncio.get_running_loop().time
        next_tick = clock()
        try:
            while not ws.closed:
                available = self.session.available.is_set()
                run = getattr(self.session, "run", None)
                covered = game_only and getattr(run, "waiting_for_relaunch_video", False) is True
                if covered:
                    available = False
                if shorts and clock() >= next_shorts:
                    match = getattr(run, "shorts_match", None)
                    usable = match and run.phase in {"running", "pausing"} and available
                    await ws.send_json({"shorts": match.snapshot() if usable else None})
                    next_shorts = clock() + .15
                if game_only and (not available or clock() >= next_focus_check):
                    try:
                        visible = available and await asyncio.to_thread(self.session.controller.is_game_visible)
                    except (OSError, RuntimeError):
                        visible = False
                    if not visible and game_visible:
                        await ws.send_str("waiting")
                    game_visible = visible
                    next_focus_check = clock() + 0.45
                frame = self.session.controller.latest() if available and (not game_only or game_visible) else None
                if game_only and frame is not None and (frame.game is None or time.time() - frame.timestamp > 0.8):
                    frame = None
                if frame is not None and frame.number != last_id:
                    async with self._jpeg_lock:
                        if self._jpeg_id != frame.number:
                            self._jpeg = await asyncio.to_thread(self.encode_frame, frame)
                            self._jpeg_id = frame.number
                        payload = self._jpeg
                    if payload:
                        if timestamps:
                            payload = struct.pack(">4sd", b"BOR2", frame.timestamp) + payload
                        await asyncio.wait_for(ws.send_bytes(payload), timeout=2)
                    last_id = frame.number
                interval = 1 / 30 if game_only else .4 if preview else 1 / 6 if self._stream_readers else 0.1
                now = clock()
                next_tick = max(next_tick + interval, now)
                await asyncio.sleep(max(0, next_tick - now))
        except (ConnectionError, TimeoutError):
            await ws.close()

    async def handle_touch(self, ws, raw):
        try:
            data = json.loads(raw)
            action, x, y, geometry = (data[key] for key in ("action", "x", "y", "geometry"))
            if action not in ("down", "move", "up") or not isinstance(geometry, int):
                return
            if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in (x, y)):
                return
        except (ValueError, KeyError, TypeError, OverflowError):
            return
        async with self._touch_lock:
            if self._touch_owner is not ws and (action != "down" or self._touch_owner is not None):
                return
            if not self.session.available.is_set():
                return
            accepted = await asyncio.to_thread(self.session.controller.manual_touch, action, x, y, geometry)
            if accepted and action == "down":
                self._touch_owner = ws
            if self._touch_owner is ws and (action == "up" or not accepted):
                await asyncio.to_thread(self.session.controller.release_manual)
                self._touch_owner = None

    async def send_decisions(self, ws):
        last = object()
        try:
            while not ws.closed:
                run = getattr(self.session, "run", None)
                decision = getattr(run, "gameplay", {}).get("decision")
                if (getattr(run, "game_state", None) != "match" or getattr(run, "phase", None) != "running"
                        or not decision or time.time() - decision["at"] > 1.2):
                    decision = None
                if decision is not last:
                    await asyncio.wait_for(ws.send_json({"decision": decision}), timeout=2)
                    last = decision
                await asyncio.sleep(.25)
        except (ConnectionError, TimeoutError):
            await ws.close()

    async def websocket(self, request):
        if request.query.get("view") == "decisions":
            ws = web.WebSocketResponse(heartbeat=6, max_msg_size=256)
            await ws.prepare(request)
            self.viewers.add(ws)
            sender = asyncio.create_task(self.send_decisions(ws))
            try:
                async for _ in ws:
                    pass
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sender
                self.viewers.discard(ws)
            return ws
        game_only = request.query.get("source") == "game"
        timestamps = game_only and request.query.get("timestamps") == "1"
        shorts = game_only and request.query.get("shorts") == "1"
        preview = not game_only and request.query.get("view") == "preview"
        ws = web.WebSocketResponse(heartbeat=4, max_msg_size=2048)
        await ws.prepare(request)
        self.viewers.add(ws)
        if game_only:
            self._stream_readers += 1
        sender = asyncio.create_task(self.send_frames(ws, game_only=game_only, timestamps=timestamps, preview=preview, shorts=shorts))
        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT and not game_only and not preview:
                    await self.handle_touch(ws, message.data)
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
            async with self._touch_lock:
                if self._touch_owner is ws:
                    await asyncio.to_thread(self.session.controller.release_manual)
                    self._touch_owner = None
            self.viewers.discard(ws)
            if game_only:
                self._stream_readers -= 1
        return ws

    async def close_viewers(self, app):
        await asyncio.gather(*(ws.close(code=1001) for ws in tuple(self.viewers)))


def prepare_state(state):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ["BORABRAWL_STATE_DIR"] = str(state)
    for relative in ("cfg/bot_config.toml", "cfg/general_config.toml", "cfg/match_history.csv", "data/latest_brawler_data.json"):
        source = APP / relative
        if relative.startswith("data/") and not source.is_file():
            source = APP / "latest_brawler_data.json"
        destination = state / relative
        if source.is_file() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(source, destination)


def signal_ready():
    name = os.environ.get("NOTIFY_SOCKET")
    if name:
        address = "\0" + name[1:] if name.startswith("@") else name
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as connection:
            connection.sendto(b"READY=1", address)


async def monitor_phone(session, stopping):
    while not stopping.is_set():
        await asyncio.to_thread(session.refresh_phone)
        try:
            await asyncio.wait_for(stopping.wait(), timeout=2)
        except TimeoutError:
            pass


async def monitor_battery(session, stopping):
    while not stopping.is_set():
        try:
            await asyncio.to_thread(session.refresh_battery)
        except Exception:
            LOG.exception("Falha no monitor da bateria.")
        try:
            await asyncio.wait_for(stopping.wait(), timeout=1)
        except TimeoutError:
            pass


async def monitor_trophies(session, stopping):
    while not stopping.is_set():
        if session.available.is_set() and (not session.run or session.run.phase == "stopped"
                                            or session.run.game_state == "lobby"):
            try:
                await asyncio.to_thread(session.trophy_panel.sample, session.controller)
            except (OSError, ValueError, RuntimeError, cv2.error):
                LOG.warning("Leitura do total de troféus não confirmada.", exc_info=True)
        try:
            await asyncio.wait_for(stopping.wait(), timeout=.8)
        except TimeoutError:
            pass


async def serve(session, port):
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopping.set)
    runner = web.AppRunner(Panel(session, port).application(), access_log=None, shutdown_timeout=3)
    await runner.setup()
    watcher = None
    battery_watcher = None
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        LOG.info("Painel pronto em http://127.0.0.1:%s", port)
        signal_ready()
        watcher = asyncio.create_task(monitor_phone(session, stopping))
        battery_watcher = asyncio.create_task(monitor_battery(session, stopping))
        trophy_watcher = asyncio.create_task(monitor_trophies(session, stopping))
        await stopping.wait()
    finally:
        stopping.set()
        if watcher is None:
            await runner.cleanup()
        else:
            try:
                await asyncio.to_thread(session.begin_shutdown)
                await asyncio.gather(watcher, battery_watcher, trophy_watcher)
                await runner.cleanup()
            finally:
                await asyncio.to_thread(session.close)


def main():
    parser = argparse.ArgumentParser(description="Painel do BoraBrawl para Android USB")
    parser.add_argument("--serial", default=os.environ.get("BORABRAWL_ADB_SERIAL"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-dir", type=Path)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--validation", action="store_true", help="Avaliação anterior de Fute-Brawl e Combate Triplo")
    profiles.add_argument("--circuit", action="store_true", help="Circuito no Samsung com simulação em paralelo")
    parser.add_argument("--training-only", action="store_true", help="Executa somente a simulação do circuito")
    parser.add_argument("--dashboard", action="store_true", help="Habilita os perfis editáveis e o treinador independente")
    parser.add_argument("--authorized-venue", default=os.environ.get("BORABRAWL_CIRCUIT_VENUE"),
                        help="Identificador esperado no manifesto da sala autorizada")
    parser.add_argument("--authorized-room", type=Path, default=os.environ.get("BORABRAWL_CIRCUIT_ROOM"),
                        help="Manifesto local da sala de teste autorizada")
    args = parser.parse_args()
    if not args.serial:
        parser.error("informe o serial USB do Samsung com --serial ou BORABRAWL_ADB_SERIAL")
    if args.training_only and not args.circuit:
        parser.error("--training-only requer --circuit")
    state_dir = args.state_dir
    if state_dir is None:
        state_dir = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")) / "borabrawl"
        if args.validation:
            state_dir /= "validation"
        if args.circuit:
            state_dir /= "circuit-top3"
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_state(state_dir.expanduser().resolve())

    from .phone import UsbController
    from .session import Session

    room = None
    if args.circuit and not args.training_only and args.authorized_room:
        from circuit_venue import CircuitVenue

        try:
            room = CircuitVenue.load(args.authorized_room.expanduser(), name=args.authorized_venue)
        except (OSError, ValueError):
            LOG.warning("Manifesto da sala de teste inválido. O circuito seguirá em treino offline.")
    elif args.circuit and not args.training_only and args.authorized_venue:
        LOG.warning("Configure o manifesto da sala de teste para habilitar partidas no circuito.")
    controller = UsbController(args.serial, package=room.package if room else None)
    matchmaking = (args.circuit or args.dashboard) and not (args.training_only or args.authorized_room or args.authorized_venue)
    session = Session(controller, validation=args.validation, circuit=args.circuit, circuit_room=room,
                      circuit_matchmaking=matchmaking, dashboard=args.dashboard)
    exit_status = 0
    try:
        asyncio.run(serve(session, args.port))
    except Exception:
        exit_status = 1
        LOG.exception("Erro no serviço BoraBrawl")
        raise
    finally:
        if session.closing.is_set() and session.run and session.run.thread.is_alive():
            # Android and scrcpy cleanup already ran. Native OCR may still be
            # busy, so avoid tearing its libraries down underneath the worker.
            LOG.warning("O motor excedeu o tempo de parada após fechar o jogo.")
            os._exit(exit_status)
