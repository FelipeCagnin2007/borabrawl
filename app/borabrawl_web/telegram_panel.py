"""Private Telegram controls for the Linux dashboard."""
import argparse
import asyncio
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import fcntl
from html import escape
import logging
import os
from pathlib import Path
import secrets
import time
import unicodedata

import aiohttp

from brawl_ball_catalog import load_catalog
from circuit_policy import read_json, save_json
from circuit_rules import EVENTS
from utils import normalize_brawler_name

from .battery import LiveService, read_ubuntu_battery
from .operations import TELEGRAM_LOCAL_HEADER, TOKEN, telegram_local_key

LOG = logging.getLogger(__name__)
PANEL = "http://127.0.0.1:8765"
PROFILES = {"prestige": "Prestígio 1", "collab": "Collab", "circuit": "Circuito Top 3", "queue": "Fila salva",
            "rotation": "Rodízio"}
QUICK_PROFILES = ("prestige", "collab", "circuit")
COLLAB_REQUEST = "/api/telegram/collab/request"
LABELS = {"active": "ativo", "activating": "iniciando", "deactivating": "encerrando",
          "failed": "falha", "inactive": "desligado", "running": "em execução",
          "paused": "pausado", "starting": "iniciando", "stopping": "encerrando",
          "stopped": "parado", "standby": "em espera", "ready": "conectado"}
TITLES = {mode: event.title for mode, event in EVENTS.items()}
PERIODS = {"all": "Todo o histórico", "current": "Rodada atual", "hoje": "Hoje (UTC)",
           "7d": "Últimos 7 dias (UTC)", "30d": "Últimos 30 dias (UTC)"}
RESULTS = {"victory": "Vitória", "defeat": "Derrota", "draw": "Empate", "1st": "1º lugar", "2nd": "2º lugar"}
MENU_TARGET = ContextVar("telegram_menu_target", default=None)
COLLAB_DELIVERY_SECONDS = 600


class ControlError(Exception):
    pass


class TelegramError(Exception):
    def __init__(self, code, retry_after=0, description=""):
        self.code = code
        self.retry_after = retry_after
        self.description = description


def authorized(message, sender, chat_id):
    chat = message.get("chat") or {}
    return chat.get("type") == "private" and chat.get("id") == sender.get("id") == chat_id


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if unicodedata.category(c) != "Mn").strip(" ?!.")


def keyboard(*rows):
    return [[{"text": label, "callback_data": value} for label, value in row] for row in rows]


def label(value):
    return LABELS.get(value, value or "indisponível")


def number(value):
    if type(value) is int:
        return f"{value:,}".replace(",", ".")
    return "indisponível" if value is None else str(value)


def heading(title, *blocks):
    return f"<b>{escape(title)}</b>\n\n" + "\n\n".join(escape(block) for block in blocks if block)


def observed_at(stamp):
    if type(stamp) in (int, float):
        return datetime.fromtimestamp(stamp, timezone.utc).strftime("%d/%m/%Y às %H:%M UTC")
    return "horário indisponível"


def brawler_name(brawler):
    profile = load_catalog().get(brawler) if brawler else None
    return profile.name if profile else (brawler or "indisponível")


def metric_filters(args):
    period, mode, *name = (*args, *[""] * max(0, 2 - len(args)))
    period = period or "all"
    mode = mode or "todos"
    if period not in PERIODS or mode not in {*EVENTS, "todos"}:
        raise ControlError("Use /metricas e escolha os filtros no menu.")
    return period, mode, normalize_brawler_name(" ".join(name))


def performance_params(period, mode="todos"):
    params = {"round": "current" if period == "current" else "all"}
    if period in {"hoje", "7d", "30d"}:
        today = datetime.now(timezone.utc).date()
        days = {"hoje": 1, "7d": 7, "30d": 30}[period]
        params.update({"from": (today - timedelta(days=days - 1)).isoformat(), "to": today.isoformat()})
    if mode != "todos":
        params["mode"] = mode
    return params


class TelegramPanel:
    def __init__(self, client, config, state, launcher):
        self.client = client
        self.config = config
        self.cursor_path = state / "telegram-control-cursor.json"
        self.delivery_path = state / "telegram-collab-delivery.json"
        self.panel_data = state / "circuit-top3" / "data"
        self.launcher = launcher
        self.pair = {}
        self.pending = {}
        self.collab_sent = {}
        self.action = None
        self.connected = False
        self.menu_message_id = None

    async def telegram(self, method, payload):
        try:
            async with self.client.post(
                f"https://api.telegram.org/bot{self.pair['token']}/{method}", json=payload,
                allow_redirects=False, timeout=aiohttp.ClientTimeout(total=16),
            ) as response:
                result = await response.json()
                if not result.get("ok"):
                    raise TelegramError(result.get("error_code", response.status),
                                        result.get("parameters", {}).get("retry_after", 0),
                                        result.get("description", ""))
                return result["result"]
        except (aiohttp.ClientError, TimeoutError, ValueError):
            raise TelegramError(0) from None

    async def send(self, content, buttons=None, *, formatted=False):
        menu = MENU_TARGET.get()
        payload = {"chat_id": self.pair["chat"], "text": content[:4000]}
        if formatted and len(content) <= 4000:
            payload["parse_mode"] = "HTML"
        if menu is not None and not any(button["callback_data"] == "menu" for row in buttons or () for button in row):
            buttons = [*(buttons or ()), *keyboard((("Voltar ao painel", "menu"),))]
        if buttons:
            payload["reply_markup"] = {"inline_keyboard": buttons}
        if menu:
            try:
                result = await self.telegram("editMessageText", {**payload, "message_id": menu})
                self.menu_message_id = menu
                return result
            except TelegramError as error:
                if "message is not modified" in error.description.casefold():
                    return None
                if error.code not in (400, 403):
                    raise
        result = await self.telegram("sendMessage", payload)
        if menu is not None and isinstance(result, dict):
            self.menu_message_id = result.get("message_id")
        return result

    async def panel(self, path, *, body=None, params=None, timeout=8):
        method = "GET" if body is None else "POST"
        headers = {"Origin": PANEL}
        if path.startswith("/api/telegram/collab/"):
            key = telegram_local_key(self.pair)
            if key is None:
                raise ControlError("Vincule o bot ao seu chat privado no Telegram.")
            headers[TELEGRAM_LOCAL_HEADER] = key
        try:
            async with self.client.request(
                method, PANEL + path, params=params, json=body, headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout), allow_redirects=False,
            ) as response:
                if response.status == 403:
                    raise ControlError("O painel recusou o acesso. Confira o vínculo com o Telegram.")
                data = await response.json()
                if response.status >= 400:
                    raise ControlError(data.get("error") or "O painel recusou o pedido.")
                return data
        except aiohttp.ClientConnectorError:
            raise ControlError("O painel do BoraBrawl está parado ou inacessível.") from None
        except (aiohttp.ClientError, TimeoutError, ValueError):
            raise ControlError("O painel demorou a responder. Consulte /status para verificar.") from None

    async def status(self, full=False):
        try:
            status = await self.panel("/api/status", params=None if full else {"view": "compact"})
        except ControlError:
            encoder = await asyncio.to_thread(LiveService().inspect)
            return {"offline": True, "live": {"state": encoder[0] if encoder else None,
                                              "pid": encoder[1] if encoder else None},
                    "ubuntu_battery": read_ubuntu_battery()}
        return status

    async def signature(self, group):
        state = await self.status(full=group == "training")
        if group == "live":
            encoder = await asyncio.to_thread(LiveService().inspect)
            return (state.get("control_revision"), encoder)
        if group == "training":
            training = (state.get("circuit") or {}).get("training") or {}
            return (state.get("control_revision"), training.get("phase"), training.get("manually_paused"))
        return state.get("control_revision")

    async def ensure_panel(self):
        process = await asyncio.create_subprocess_exec(
            str(self.launcher), "--telegram-panel", stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL)
        try:
            if await asyncio.wait_for(process.wait(), 35):
                raise ControlError("Não foi possível ligar o painel no Ubuntu.")
        except TimeoutError:
            process.kill()
            await process.wait()
            raise ControlError("O painel demorou a iniciar. Consulte /status.") from None
        for _ in range(20):
            state = await self.status()
            if not state.get("offline") and (state.get("phone") == "ready" or state.get("battery_wait")):
                return state
            await asyncio.sleep(1)
        if state.get("offline"):
            raise ControlError("O painel ainda está inacessível.")
        raise ControlError(state.get("detail") or "O Samsung ainda não está pronto.")

    async def summary(self):
        state = await self.status(full=True)
        game = state.get("gameplay") or {}
        if state.get("offline"):
            match = "Painel parado ou inacessível."
        else:
            result = game.get("last_result")
            match = "\n".join([
                f"{PROFILES.get(state.get('profile'), 'Jogo')} · {label(state.get('phase'))}",
                f"Brawler: {brawler_name(game.get('brawler'))}",
                f"Evento: {TITLES.get(game.get('mode'), 'indisponível')}",
                f"Mapa: {number(game.get('map'))}",
                f"Último resultado: {RESULTS.get(result, number(result))}",
            ])
        progress = []
        if prestige := game.get("prestige"):
            progress.append(f"Prestígio 1: {number(prestige.get('done'))}/{number(prestige.get('total'))} concluídos")
            progress.append(f"{brawler_name(prestige.get('brawler'))}: {number(prestige.get('trophies'))}/"
                            f"{number(prestige.get('target'))} troféus para a meta")
            if decision := prestige.get("mode_decision"):
                reason = {"test": "teste curto", "keep": "evento mantido", "fallback": "melhor alternativa disponível",
                          "return": "melhor retorno estimado"}.get(decision["reason"], "")
                mode = TITLES.get(decision["mode"], decision["mode"])
                api = {"ready": "ativa", "partial": "parcial", "pending": "a verificar",
                       "unavailable": "indisponível", "unconfigured": "dados do Samsung"}.get(decision["api"])
                progress.append(f"Escolha: {mode} · {reason}")
                if decision["rate"] is not None:
                    progress.append(f"Projeção: {number(decision['rate'])} troféus/h")
                if decision["observed_balance"] is not None:
                    progress.append(f"Saldo confirmado: {number(decision['observed_balance'])} troféus")
                progress.append(f"Saldos lidos: {decision['verified']}/{decision['matches']} · API {api}")
        if goal := game.get("goal"):
            progress.append(f"Meta de {brawler_name(goal.get('brawler'))}: "
                            f"{number(goal.get('progress'))}/{number(goal.get('target'))}")
        if wait := state.get("battery_wait"):
            progress.append(f"Em espera por carga até {wait.get('target', 80)}%")
        services = []
        for key, title in (("battery", "Samsung"), ("ubuntu_battery", "Ubuntu")):
            sample = state.get(key) or {}
            percent = sample.get("percent")
            charging = " · carregando" if sample.get("state") == "charging" else ""
            services.append(f"{title}: {percent}%{charging}" if percent is not None else f"{title}: sem leitura")
        training = (state.get("circuit") or {}).get("training") or {}
        services.extend((f"Treino: {label(training.get('phase'))}",
                         f"Live: {label((state.get('live') or {}).get('state'))}"))
        notice = str(state.get("error") or (game.get("collab") or {}).get("notice") or game.get("notice") or "")[:500]
        await self.send(heading("Status do BoraBrawl", match, "\n".join(progress), "\n".join(services), notice),
                        keyboard((("Métricas", "metrics-menu"), ("Voltar ao painel", "menu"))), formatted=True)

    async def metrics(self, args):
        period, mode, brawler = metric_filters(args)
        params = performance_params(period, mode)
        if brawler:
            params["brawler"] = brawler
        data = (await self.panel("/api/performance", params=params, timeout=15))["summary"]
        confirmed, wins = data["confirmed"], data["wins"]
        rate = f"{(200 * wins + confirmed) // (2 * confirmed)}%" if confirmed else "indisponível"
        scope = f"{PERIODS[period]} · {TITLES.get(mode, 'Todos os eventos')}"
        outcomes = [f"Vitórias: {number(wins)}", f"Derrotas: {number(data['losses'])}"]
        for key, title in (("second", "2º lugar"), ("draws", "Empates")):
            if data.get(key):
                outcomes.append(f"{title}: {number(data[key])}")
        sample = f"Partidas confirmadas: {number(confirmed)} de {number(data['matches'])} registradas"
        if not confirmed:
            sample += "\nSem partidas confirmadas para estes filtros."
        receipts = data.get("trophy_matches", 0)
        balance = f"Saldo observado: {number(data['trophy_delta'])} troféus" if receipts else "Saldo: sem leitura de troféus"
        if receipts:
            if data["trophy_delta"] > 0:
                balance = balance.replace(": ", ": +", 1)
            balance += f"\nLeitura em {number(receipts)} partidas"
        blocks = [scope]
        if brawler:
            roster = (await self.panel("/api/trophies"))["brawlers"]
            if owned := next((row for row in roster if row["id"] == brawler), None):
                blocks.append(f"Troféus do brawler: {number(owned.get('trophies'))}\n"
                              f"Último registro: {observed_at(owned.get('observed_at'))}")
        blocks.extend([sample, " · ".join(outcomes) + f"\nTaxa de vitória: {rate}", balance])
        title = brawler_name(brawler) if brawler else "Desempenho geral"
        await self.send(heading(title, *blocks), keyboard(
            (("Período", f"period:{mode}:{brawler}"), ("Evento", f"events:{period}:{brawler}")),
            (("Escolher brawler", f"pick:{period}:{mode}:0"), ("Conta", "trophies")),
            (("Visão geral", f"metrics:{period}:{mode}"), ("Menu de métricas", "metrics-menu"))), formatted=True)

    async def metric_menu(self):
        await self.send(heading("Métricas", "Escolha a visão que quer consultar."), keyboard(
            (("Geral · partidas do bot", "metrics:all"),),
            (("Conta · troféus e ranking", "trophies"),),
            (("Brawler · desempenho individual", "pick:all:todos:0"),),
            (("Voltar ao painel", "menu"),)), formatted=True)

    async def pick_brawler(self, period, mode, page):
        period, mode, _ = metric_filters([period, mode])
        roster = (await self.panel("/api/trophies"))["brawlers"]
        data = await self.panel("/api/performance", params=performance_params(period, mode), timeout=15)
        choices = {name: brawler_name(name) for name in data.get("filters", {}).get("brawler", [])}
        choices.update({row["id"]: row["name"] for row in roster})
        choices = sorted(choices.items(), key=lambda row: row[1].casefold())
        size = 12
        page = min(max(0, int(page)), max(0, (len(choices) - 1) // size))
        entries = [(title, f"metrics:{period}:{mode}:{name}") for name, title in choices[page*size:(page+1)*size]]
        rows = [entries[i:i+2] for i in range(0, len(entries), 2)]
        nav = []
        if page:
            nav.append(("Anterior", f"pick:{period}:{mode}:{page-1}"))
        if (page + 1) * size < len(choices):
            nav.append(("Próxima", f"pick:{period}:{mode}:{page+1}"))
        if nav:
            rows.append(nav)
        rows.append([("Menu de métricas", "metrics-menu")])
        description = f"{PERIODS[period]} · {TITLES.get(mode, 'Todos os eventos')}"
        if not entries:
            description += "\nElenco e histórico ainda indisponíveis."
        await self.send(heading("Escolha um brawler", description), keyboard(*rows), formatted=True)

    def freshest_account_total(self, total):
        try:
            player = read_json(self.panel_data / "validation_roster.json", {}).get("player")
            totals = read_json(self.panel_data / "account_trophies.json", {})
        except (OSError, ValueError):
            return total
        saved = totals.get(player, {})
        if (saved.get("source") == "lobby_video" and total.get("value") == saved.get("previous_value")
                and (total.get("observed_at") or 0) == saved.get("previous_observed_at")
                and saved["observed_at"] > (total.get("observed_at") or 0)):
            return saved
        return total

    async def account_trophies(self):
        status = await self.panel("/api/status", params={"view": "compact"})
        total = self.freshest_account_total(status.get("account_trophies") or {})
        roster = (await self.panel("/api/trophies"))["brawlers"]
        known = [row for row in roster if type(row.get("trophies")) is int]
        observed_sum = sum(row["trophies"] for row in known)
        value = total.get("value")
        if type(value) is int and value < observed_sum:
            reading = ("Total da conta: aguardando confirmação\n"
                       f"O lobby leu {number(value)}, mas os últimos registros de {len(known)} brawlers somam "
                       f"{number(observed_sum)}. As leituras podem ser de momentos diferentes.")
        else:
            reading = f"Total da conta no lobby: {number(value)}"
        if value is not None:
            source = "Conferido no vídeo" if total.get("source") == "lobby_video" else "Leitura do lobby"
            reading += f"\n{source}: {observed_at(total.get('observed_at'))}"
        entries = [f"{i}. {item['name']}  ·  {number(item['trophies'])}" for i, item in enumerate(known[:10], 1)]
        rank = "Ranking · últimos registros por brawler\n" + ("\n".join(entries) or "Sem leituras por brawler.")
        await self.send(heading("Troféus da conta", reading, rank),
                        keyboard((("Ver um brawler", "pick:all:todos:0"), ("Menu de métricas", "metrics-menu"))),
                        formatted=True)

    async def show(self, section):
        if section == "status":
            return await self.summary()
        if section == "trophies":
            return await self.account_trophies()
        if section == "metrics-menu":
            return await self.metric_menu()
        if section == "game":
            state = await self.status()
            quick = state.get("phase") == "stopped" or state.get("offline")
            choices = tuple((PROFILES[profile], self.game_button(profile, state, quick)) for profile in QUICK_PROFILES)
            detail = "Escolha o que o BoraBrawl vai jogar."
            if not state.get("offline") and not state.get("collab_configured"):
                detail += "\nPara vincular o BOT 1, envie /collab configurar #TAG."
            return await self.send(detail, keyboard(choices,
                (("Fila salva", "ask:game:queue"), ("Rodízio", "ask:game:rotation")),
                (("Escolher evento", "game-events"),),
                (("Pausar", "ask:game:pause"), ("Retomar", "ask:game:resume"),
                 ("Parar no lobby", "ask:game:stop-at-lobby"))))
        if section == "live":
            live = (await self.status()).get("live") or {}
            return await self.send(f"Encoder · {label(live.get('state'))}",
                                   keyboard((("Iniciar live", "ask:live:start"), ("Encerrar live", "ask:live:stop"))))
        if section == "training":
            data = ((await self.status(full=True)).get("circuit") or {}).get("training") or {}
            custom = data.get("custom") or {}
            return await self.send(f"Treino · {label(data.get('phase'))}\n"
                                   f"Simulações por hora · {number(custom.get('simulations_per_hour'))}\n"
                                   f"Ciclo · {number(custom.get('cycle'))}",
                                   keyboard((("Iniciar", "ask:training:start"), ("Pausar", "ask:training:pause")),
                                            (("Retomar", "ask:training:resume"), ("Parar", "ask:training:stop"))))
        state = await self.status()
        current = PROFILES.get(state.get("profile"), "Jogo")
        await self.send(f"BoraBrawl\n{current} · {label(state.get('phase'))}",
                        keyboard((("Jogar", "game"), ("Status", "status")),
                                 (("Troféus", "trophies"), ("Métricas", "metrics-menu")),
                                 (("Treino", "training"), ("Live", "live"))))

    def confirmation(self, group, action, signature):
        now = time.monotonic()
        self.pending = {key: item for key, item in self.pending.items() if item[0] > now}
        if len(self.pending) >= 20:
            self.pending.pop(next(iter(self.pending)))
        nonce = secrets.token_urlsafe(12)
        self.pending[nonce] = (now + 90, group, action, signature)
        return nonce

    def game_button(self, profile, state, quick):
        if profile == "collab" and not state.get("offline") and not state.get("collab_configured"):
            return "collab-help"
        if quick:
            return f"ok:{self.confirmation('game', profile, state.get('control_revision'))}"
        return f"ask:game:{profile}"

    async def ask(self, group, action):
        groups = {"game": {*PROFILES, *EVENTS, "pause", "resume", "stop-at-lobby"},
                  "live": {"start", "stop"}, "training": {"start", "stop", "pause", "resume"}}
        if action not in groups.get(group, ()):
            return
        nonce = self.confirmation(group, action, await self.signature(group))
        verb = {"start": "Iniciar", "stop": "Encerrar", "pause": "Pausar", "resume": "Retomar",
                "stop-at-lobby": "Parar no lobby"}
        subject = {"game": "Jogo", "training": "Treino", "live": "Live"}[group]
        title = PROFILES.get(action) or TITLES.get(action) or verb[action]
        await self.send(f"{subject} · confirmar {title}?\nVálido por 90 segundos.",
                        keyboard((("Confirmar", f"ok:{nonce}"), ("Cancelar", f"cancel:{nonce}"))))

    async def execute(self, group, action, signature):
        try:
            if await self.signature(group) != signature:
                raise ControlError("A sessão mudou. Abra o menu e confirme novamente.")
            starts_game = group == "game" and action in {*PROFILES, *EVENTS}
            state = await self.status()
            if state.get("offline") and (starts_game or (group, action) == ("live", "start")):
                state = await self.ensure_panel()
            if starts_game:
                revision = state.get("control_revision") if signature is None else signature
                if not revision:
                    raise ControlError("A troca de modo estará disponível após a próxima inicialização do painel.")
                profile = action if action in QUICK_PROFILES else "queue"
                selection = "saved" if action == "queue" else action
                if profile == "collab" and state.get("profile") == "collab" and state.get("phase") in {"starting", "running"}:
                    return await self.send("O Collab já está em execução. Consulte /status.")
                if state.get("phase") in {"starting", "running"}:
                    await self.send("Troca solicitada. Aguardando a partida terminar e o lobby voltar.")
                result = await self.panel("/api/bot/selection", body={"profile": profile, "selection": selection,
                                          "revision": revision}, timeout=315)
                if result.get("battery_wait"):
                    message = f"Modo solicitado. Aguardando o Samsung carregar até {result['battery_wait']['target']}%."
                elif profile == "collab" and result.get("phase") == "stopped":
                    message = "Collab solicitado. Aguardando o Samsung ficar pronto."
                else:
                    message = f"Modo solicitado · {PROFILES.get(action) or TITLES.get(action)} · {label(result.get('phase'))}."
            elif group == "live":
                if state.get("offline") and action == "stop":
                    encoder = LiveService()
                    if not await asyncio.to_thread(encoder.stop):
                        raise ControlError("O encoder recusou o encerramento.")
                else:
                    await self.panel(f"/api/live/{action}", body={})
                target = "active" if action == "start" else "inactive"
                for _ in range(15):
                    await asyncio.sleep(2)
                    live = (await self.status()).get("live") or {}
                    if live.get("state") in {target, "failed"}:
                        break
                message = {"active": "Encoder conectado. Confira a publicação no YouTube Studio.",
                           "inactive": "Encoder desligado.", "failed": "O encoder informou falha."}.get(
                               live.get("state"), "Pedido enviado. Consulte /live para acompanhar.")
                if action == "start" and live.get("state") == "inactive":
                    message = "O encoder ainda não confirmou a conexão. Consulte /live."
            else:
                path = "bot" if group == "game" else "training"
                result = await self.panel(f"/api/{path}/{action}", body={})
                message = ("Parada solicitada para o próximo retorno ao lobby." if action == "stop-at-lobby"
                           else f"Comando aceito · {label(result.get('phase'))}.")
            await self.send(message)
        except ControlError as error:
            try:
                await self.send(str(error))
            except TelegramError as failure:
                LOG.warning("Falha na resposta de controle do Telegram (%s).", failure.code)
        except TelegramError as error:
            LOG.warning("Falha na resposta de controle do Telegram (%s).", error.code)
        except (OSError, KeyError, ValueError):
            LOG.warning("Falha ao executar controle do BoraBrawl.")
            try:
                await self.send("A operação encontrou uma falha. Consulte /status.")
            except TelegramError:
                LOG.warning("Falha ao enviar resposta do Telegram.")

    async def collab_command(self, args):
        if not args:
            state = await self.status()
            quick = state.get("phase") == "stopped" or state.get("offline")
            if state.get("collab_configured") or state.get("offline"):
                notice = ((state.get("gameplay") or {}).get("collab") or {}).get("notice")
                return await self.send(notice or "O Collab aguarda convites na conta do Samsung.",
                                       keyboard((("Iniciar Collab", self.game_button("collab", state, quick)),)))
            return await self.send("Envie /collab configurar #TAG com o Player Tag do BOT 1.")
        if len(args) == 2 and args[0] == "equipe":
            state = await self.status()
            await self.panel("/api/telegram/collab/team", body={"code": args[1], "revision": state.get("control_revision")})
            if state.get("phase") == "paused":
                return await self.send("Código autorizado por 90 segundos. Retome o Collab para o BOT 2 entrar.")
            return await self.send("Código autorizado por 90 segundos. O BOT 2 vai entrar pelo jogo quando estiver livre no lobby.")
        if len(args) != 2 or args[0] != "configurar":
            raise ControlError("Use /collab configurar #TAG para vincular ou /collab equipe CODIGO para autorizar um lobby.")
        from phone_collab import player_tag

        try:
            tag = player_tag(args[1])
        except ValueError as exc:
            raise ControlError(str(exc)) from exc
        state = await self.status()
        if state.get("offline"):
            state = await self.ensure_panel()
        await self.panel("/api/telegram/collab/config", body={"tag": tag, "revision": state.get("control_revision")})
        await self.send("BOT 1 vinculado. Abra /jogo e toque em Collab.")

    async def notify_collab(self):
        pair = self.pair
        if not pair or read_json(self.config / "telegram.json", {}) != pair:
            return
        result = await self.panel(COLLAB_REQUEST, timeout=3)
        if self.pair != pair or read_json(self.config / "telegram.json", {}) != pair:
            return
        now = time.time()
        self.collab_sent = {key: item for key, item in self.collab_sent.items() if item[0] > now}
        saved = read_json(self.delivery_path, {}) or {}
        deliveries = saved.get("entries", {}) if saved.get("chat") == pair["chat"] else {}
        deliveries = {subject: item for subject, item in deliveries.items() if item.get("until", 0) > now}
        request = None if result.get("in_team") else result.get("pending")
        current_id = request.get("id") if request else None
        changed = False
        for item in deliveries.values():
            if item.get("open") and item["id"] != current_id and item.get("chat_message"):
                await self._close_approval(item["chat_message"])
                item["open"] = False
                changed = True
        if request:
            key, expires = request["id"], request["expires_at"]
            if key not in self.collab_sent and expires > now:
                subject = {"suggestion": f"Sugestão de {brawler_name(request.get('brawler'))}",
                           "party": (f"Equipe com código {code}" if (code := request.get('room_code')) else "Equipe aberta no jogo"),
                           "invite": "Convite de equipe"}[request["kind"]]
                contact = request.get("subject") or key
                entry = deliveries.get(contact, {})
                buttons = keyboard((("Confirmar BOT 1", f"cb:{key}:accept"), ("Ignorar", f"cb:{key}:ignore")))
                message = entry.get("chat_message")
                if message:
                    try:
                        if key != entry.get("id") or not entry.get("open"):
                            await self.telegram("editMessageReplyMarkup", {"chat_id": pair["chat"],
                                                "message_id": message, "reply_markup": {"inline_keyboard": buttons}})
                    except TelegramError as error:
                        if error.code not in (400, 403):
                            raise
                elif not entry:
                    sent = await self.send(f"{subject} no Samsung. Confirme se veio do BOT 1.",
                                           buttons)
                    message = sent.get("message_id") if isinstance(sent, dict) else None
                deliveries[contact] = {"id": key, "until": now + COLLAB_DELIVERY_SECONDS,
                                       "chat_message": message, "open": True}
                changed = True
                self.collab_sent[key] = expires, result["revision"]
        if changed:
            save_json(self.delivery_path, {"chat": pair["chat"], "entries": deliveries})
        if notice := result.get("notification"):
            key = notice["id"]
            if key not in self.collab_sent and notice["expires_at"] > now:
                await self.send(notice["text"])
                self.collab_sent[key] = notice["expires_at"], None

    async def _close_approval(self, message):
        try:
            await self.telegram("editMessageReplyMarkup", {"chat_id": self.pair["chat"], "message_id": message,
                                                            "reply_markup": {"inline_keyboard": []}})
        except TelegramError as error:
            if error.code not in (400, 403):
                raise

    async def poll_collab(self):
        while True:
            delay = 2
            try:
                await self.notify_collab()
            except (ControlError, OSError, ValueError):
                delay = 5
            except TelegramError as error:
                delay = max(5, error.retry_after)
                LOG.warning("Falha ao enviar o pedido do Collab (%s).", error.code)
            await asyncio.sleep(delay)

    async def handle(self, update):
        query = update.get("callback_query") or {}
        message = query.get("message") or update.get("message") or {}
        value = query.get("data") or normalize(message.get("text") or "")
        active_menu = not value.startswith("cb:") and not value.startswith(("/collab equipe ", "/collab configurar "))
        target = (message.get("message_id") if query else self.menu_message_id) if active_menu else None
        token = MENU_TARGET.set((target or 0) if active_menu else None)
        try:
            return await self._dispatch(update)
        finally:
            MENU_TARGET.reset(token)

    async def _dispatch(self, update):
        if query := update.get("callback_query"):
            if not authorized(query.get("message") or {}, query.get("from") or {}, self.pair["chat"]):
                return
            value = query.get("data", "")
            await self.telegram("answerCallbackQuery", {"callback_query_id": query["id"]})
            if value.startswith("cb:") and value.count(":") == 2:
                _, key, decision = value.split(":")
                request = self.collab_sent.get(key)
                if not request or request[1] is None or request[0] <= time.time() or decision not in {"accept", "ignore"}:
                    return await self.send("Este pedido expirou ou já foi respondido.")
                await self.panel(COLLAB_REQUEST, body={"id": key, "decision": decision, "revision": request[1]})
                self.collab_sent.pop(key, None)
                if (message := (query.get("message") or {}).get("message_id")) is not None:
                    await self._close_approval(message)
                return await self.send("Confirmação enviada ao Samsung." if decision == "accept" else "Pedido ignorado.")
            if value == "collab-help":
                return await self.send("Envie /collab configurar #TAG com o Player Tag do BOT 1 e volte para /jogo.")
            if value.startswith(("ok:", "cancel:")):
                request = self.pending.pop(value.split(":", 1)[1], None)
                if not request or request[0] < time.monotonic():
                    return await self.send("Confirmação expirada. Abra /painel novamente.")
                if value.startswith("cancel:"):
                    return await self.send("Pedido cancelado.")
                if self.action and not self.action.done():
                    return await self.send("Aguarde o comando em execução e confirme novamente.")
                self.action = asyncio.create_task(self.execute(*request[1:]))
            elif value.startswith("ask:") and value.count(":") == 2:
                await self.ask(*value.split(":")[1:])
            elif value == "game-events":
                await self.send("Escolha um evento da fila salva.",
                                keyboard(*[((title, f"ask:game:{mode}"),) for mode, title in TITLES.items()]))
            elif value.startswith("events:"):
                _, period, *selection = value.split(":")
                brawler = selection[0] if selection else ""
                choices = {"todos": "Todos os eventos", **TITLES}
                await self.send(heading("Filtrar por evento", PERIODS[period]),
                                keyboard(*[((title, f"metrics:{period}:{mode}:{brawler}"),)
                                           for mode, title in choices.items()]), formatted=True)
            elif value.startswith("period:"):
                _, mode, brawler = value.split(":")
                await self.send(heading("Escolha o período"), keyboard(*[
                    ((title, f"metrics:{period}:{mode}:{brawler}"),) for period, title in PERIODS.items()
                ]), formatted=True)
            elif value.startswith("pick:"):
                await self.pick_brawler(*value.split(":")[1:])
            elif value.startswith("metrics:"):
                await self.metrics(value.split(":")[1:])
            else:
                await self.show(value)
            return

        message = update.get("message") or {}
        if not authorized(message, message.get("from") or {}, self.pair["chat"]):
            return
        value = normalize(message.get("text") or "")
        if not value:
            return
        command, *args = value.split()
        command = command.partition("@")[0]
        if command == "/start" and args:
            return
        if command == "/metricas":
            return await (self.metrics(args) if args else self.metric_menu())
        if command == "/collab":
            return await self.collab_command(args)
        sections = {"/status": "status", "/trofeus": "trophies", "/painel": "menu", "/start": "menu",
                    "/jogo": "game", "/live": "live", "/treino": "training", "o que esta rodando": "status",
                    "a live esta ativa": "live", "a live esta no ar": "live", "como esta o prestigio": "status"}
        await self.show(sections.get(value, sections.get(command, "menu")))

    async def run(self):
        self.config.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cursor_path.parent.mkdir(parents=True, exist_ok=True)
        with (self.config / "telegram-consumer.lock").open("ab") as receiver:
            fcntl.flock(receiver, fcntl.LOCK_EX | fcntl.LOCK_NB)
            notifier = asyncio.create_task(self.poll_collab())
            try:
                await self.poll()
            finally:
                notifier.cancel()
                await asyncio.gather(notifier, return_exceptions=True)

    async def poll(self):
        offset = 0
        delay = 1
        while True:
            pair = read_json(self.config / "telegram.json", {}) or {}
            token = pair.get("token", "")
            if not isinstance(token, str) or not TOKEN.fullmatch(token) or type(pair.get("chat")) is not int:
                await asyncio.sleep(5)
                continue
            if pair != self.pair:
                if self.action and not self.action.done():
                    self.action.cancel()
                    await asyncio.gather(self.action, return_exceptions=True)
                self.pending.clear()
                self.collab_sent.clear()
                self.menu_message_id = None
                self.pair = pair
                cursor = read_json(self.cursor_path, {}) or {}
                identity = [token.partition(":")[0], pair["chat"]]
                offset = cursor.get("offset", 0) if cursor.get("identity") == identity else 0
            try:
                if await self.poll_updates(identity, offset) is None:
                    await asyncio.sleep(.5)
                    continue
                offset = self.offset
                if not self.connected:
                    LOG.info("Receptor do Telegram conectado.")
                    self.connected = True
                delay = 1
            except TelegramError as error:
                LOG.warning("Receptor do Telegram indisponível (%s).", error.code)
                await asyncio.sleep(max(error.retry_after, 30 if error.code == 409 else delay))
                delay = min(delay * 2, 60)

    async def poll_updates(self, identity, offset):
        with (self.config / "telegram-pair.lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            with (self.config / "telegram-pair-intent.lock").open("ab") as intent:
                try:
                    fcntl.flock(intent, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
            updates = await self.telegram("getUpdates", {"offset": offset, "timeout": 8,
                                                         "allowed_updates": ["message", "callback_query"]})
        self.offset = offset
        for update in sorted(updates, key=lambda item: item["update_id"]):
            if update["update_id"] < self.offset:
                continue
            self.offset = update["update_id"] + 1
            save_json(self.cursor_path, {"identity": identity, "offset": self.offset})
            if read_json(self.config / "telegram.json") != self.pair:
                break
            message = update.get("message")
            if message and time.time() - message.get("date", 0) > 90:
                continue
            try:
                await self.handle(update)
            except ControlError as error:
                try:
                    await self.send(str(error))
                except TelegramError:
                    LOG.warning("Falha ao enviar resposta do Telegram.")
            except TelegramError as error:
                LOG.warning("Falha ao responder ao Telegram (%s).", error.code)
        return self.offset


async def serve(args):
    async with aiohttp.ClientSession() as client:
        await TelegramPanel(client, args.config_dir, args.state_dir, args.launcher).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        asyncio.run(serve(args))
    except BlockingIOError:
        LOG.error("Já existe um receptor do Telegram em execução.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
