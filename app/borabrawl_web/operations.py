"""Durable lobby alerts and checkpoint publication outside live broadcasts."""

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import fcntl
from getpass import getpass
from hashlib import sha256
import html
import hmac
from pathlib import Path
import re
import secrets
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import aiohttp

from circuit_policy import read_json, save_json


ORIGINS = {"git@github.com:FelipeCagnin2007/borabrawl.git", "https://github.com/FelipeCagnin2007/borabrawl.git"}
CHECKPOINTS = "app/training_checkpoints"
LIVE_LOCK = "live-publication.lock"
TOKEN = re.compile(r"\d+:[A-Za-z0-9_-]{20,}")
TELEGRAM_LOCAL_HEADER = "X-BoraBrawl-Telegram"


def telegram_local_key(pair):
    token, chat = pair.get("token"), pair.get("chat")
    if not isinstance(token, str) or not TOKEN.fullmatch(token) or type(chat) is not int:
        return None
    return hmac.new(token.encode(), f"BoraBrawl Collab {chat}".encode(), sha256).hexdigest()


def _git(repo, *args, timeout=25):
    result = subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args],
                            capture_output=True, timeout=timeout, text=True, check=True)
    return result.stdout.strip()


def encoder_idle():
    result = subprocess.run(["systemctl", "--user", "show", "borabrawl-live.service", "-p", "ActiveState", "--value"],
                            capture_output=True, timeout=4, text=True, check=True)
    return result.stdout.strip() == "inactive"


def _backup_day():
    return (datetime.now(timezone.utc) - timedelta(hours=4)).date().isoformat()


def _publish(repo, state, root):
    from tools.export_circuit_checkpoint import export_checkpoint

    if (_git(repo, "remote", "get-url", "origin") not in ORIGINS
            or _git(repo, "remote", "get-url", "--push", "origin") not in ORIGINS):
        raise ValueError("O destino precisa ser a main do BoraBrawl.")
    # Fetch into FETCH_HEAD and use a detached checkout, even if the operator's
    # working branch contains uncommitted code.
    _git(repo, "fetch", "--no-tags", "origin", "refs/heads/main", timeout=30)
    reference = _git(repo, "rev-parse", "FETCH_HEAD")
    with TemporaryDirectory(dir=root, prefix="checkpoint-") as scratch:
        worktree = Path(scratch) / "main"
        _git(repo, "worktree", "add", "--detach", str(worktree), reference, timeout=35)
        try:
            export_checkpoint(state, worktree / CHECKPOINTS)
            _git(worktree, "add", "--", CHECKPOINTS)
            if not _git(worktree, "diff", "--cached", "--name-only", "--", CHECKPOINTS):
                return "up_to_date", reference
            _git(worktree, "diff", "--cached", "--check")
            changes = _git(worktree, "diff", "--cached", "--name-only").splitlines()
            if not changes or any(not path.startswith(CHECKPOINTS + "/") for path in changes):
                raise ValueError("O checkout isolado tem mudanças fora do checkpoint.")
            _git(worktree, "commit", "-m", f"BoraBrawl checkpoint {_backup_day()}")
            version = _git(worktree, "rev-parse", "HEAD")
            with (root / LIVE_LOCK).open("a", encoding="utf-8") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return "waiting_live", None
                if not encoder_idle():
                    return "waiting_live", None
                _git(worktree, "push", "origin", "HEAD:refs/heads/main", timeout=15)
            remote = _git(worktree, "ls-remote", "--exit-code", "origin", "refs/heads/main", timeout=12)
            if remote.split()[0] != version:
                raise ValueError("O commit de backup ainda não foi confirmado na main.")
            return "published", version
        finally:
            _git(repo, "worktree", "remove", "--force", str(worktree), timeout=25)


def backup(repo, root, state):
    path = root / "backup-status.json"
    previous = read_json(path, {})
    day = _backup_day()
    if previous.get("day") == day or time.time() - previous.get("attempt_at", 0) < 180:
        return
    if not (state / "data/circuit/round.json").is_file():
        return
    result = {**previous, "attempt_at": time.time()}
    try:
        if not encoder_idle():
            result["state"] = "waiting_live"
        elif shutil.disk_usage(root).free < 5 * 1024 ** 3:
            result["state"] = "storage"
        else:
            status, commit = _publish(repo, state, root)
            result["state"] = status
            if commit:
                result.update(day=day, commit=commit, confirmed_at=time.time())
    except (OSError, ValueError, subprocess.SubprocessError):
        result["state"] = "retry"
    save_json(path, result)


def _alert_text(row):
    heading = "Lobby recuperado" if row["phase"] == "recovered" else "Lobby precisa de atenção"
    screen = "Presente de evento" if row["screen"] == "phone_event_gift" else row["screen"]
    return html.escape(
        f"BoraBrawl · {heading}\nIncidente {row['id']} · {screen}\n"
        f"{row['seconds']:.0f} s sem avanço · {row['retries']} tentativas locais\n{row['detail']}"
    )


async def _send(config, text):
    from telegram_notifier import async_send_message

    return await async_send_message(config["chat"], text, token=config["token"])


async def alerts(root, state, config_dir):
    config = read_json(config_dir / "telegram.json", {})
    if not config:
        return
    path = root / "alert-status.json"
    previous = read_json(path, {})
    handled = previous.get("handled", [])
    rows = read_json(state / "data/circuit/lobby_incidents.json", [])
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    state_label = "ready"
    for incident, events in by_id.items():
        blocked = next((row for row in reversed(events) if row["phase"] == "blocked"), None)
        for row in (blocked, events[-1] if blocked and events[-1]["phase"] == "recovered" else None):
            if row is None or row["at"] < time.time() - 86400:
                continue
            key = incident + "/" + row["phase"]
            if key in handled:
                continue
            if not await _send(config, _alert_text(row)):
                state_label = "retry"
                break
            handled.append(key)
            save_json(path, {"state": "ready", "handled": handled[-160:], "sent_at": time.time()})
        if state_label == "retry":
            break
    current = read_json(path, {})
    if current.get("state") != state_label:
        save_json(path, {**current, "state": state_label, "handled": handled[-160:]})


async def _telegram_request(client, token, method, payload):
    url = f"https://api.telegram.org/bot{token}/{method}"
    try:
        async with client.post(url, json=payload) as response:
            data = await response.json()
            if response.status != 200 or data.get("ok") is not True:
                raise RuntimeError("Telegram recusou a operação. Confira o token e se este bot já usa outro receptor.")
            return data["result"]
    except (aiohttp.ClientError, TimeoutError, ValueError):
        raise RuntimeError("A comunicação com o Telegram falhou.") from None


async def pair_telegram(config_dir, token, show_code):
    if not isinstance(token, str) or not TOKEN.fullmatch(token):
        raise ValueError("O token informado não tem o formato esperado.")
    config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (config_dir / "telegram-pair-intent.lock").open("ab") as intent:
        try:
            fcntl.flock(intent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Já há um pareamento do Telegram em andamento.") from None
        deadline = time.monotonic() + 18
        with (config_dir / "telegram-pair.lock").open("ab") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("O receptor do Telegram está ocupado. Tente parear novamente.") from None
                    await asyncio.sleep(.2)
            await _pair_telegram(config_dir, token, show_code)


async def _pair_telegram(config_dir, token, show_code):
    code = secrets.token_hex(4)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=14)) as client:
        info = await _telegram_request(client, token, "getMe", {})
        show_code(info["username"], code)
        offset = 0
        deadline = time.monotonic() + 175
        while time.monotonic() < deadline:
            updates = await _telegram_request(client, token, "getUpdates",
                                              {"offset": offset, "timeout": 8, "allowed_updates": ["message"]})
            for update in updates:
                offset = max(offset, update["update_id"] + 1)
                message = update.get("message", {})
                chat = message.get("chat", {})
                if chat.get("type") == "private" and message.get("text") == "/start " + code:
                    config = {"token": token, "chat": chat["id"]}
                    save_json(config_dir / "telegram.json", config)
                    return
    raise RuntimeError("O prazo de pareamento acabou. Inicie a configuração novamente.")


async def pair(config_dir):
    token = getpass("Token do bot criado no BotFather: ").strip()

    def show_code(username, code):
        print(f"Abra @{username} no Telegram e envie /start {code} no chat privado.", flush=True)

    await pair_telegram(config_dir, token, show_code)


def main():
    parser = argparse.ArgumentParser(description="Alertas e backups do BoraBrawl")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("command", choices=("tick", "pair", "test"))
    args = parser.parse_args()
    root = args.state_dir
    if args.command == "pair":
        try:
            asyncio.run(pair(args.config_dir))
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print("Telegram pareado. Os alertas serão enviados para o seu chat.")
    elif args.command == "test":
        config = read_json(args.config_dir / "telegram.json", {})
        if not config or not asyncio.run(_send(config, "BoraBrawl · alerta de teste")):
            parser.exit(1, "O teste do Telegram não foi entregue. Confira o pareamento.\n")
        print("Alerta de teste enviado.")
    else:
        if args.repo is None:
            parser.error("Informe o repositório que será usado no backup.")
        state = root / "circuit-top3"
        asyncio.run(alerts(root, state, args.config_dir))
        backup(args.repo, root, state)


if __name__ == "__main__":
    main()
