"""Read internal audio from scrcpy while keeping the physical Android outputs muted."""

from collections import deque
from contextlib import contextmanager, suppress
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave


LOG = logging.getLogger(__name__)
RATE = 48_000
SAMPLES = 1024
SILENCE = bytes(SAMPLES * 2 * 2)
MEDIA_CATEGORY = 64
REMOTE_HELPER = "/data/local/tmp/borabrawl-live-audio.jar"


class LiveAudioError(RuntimeError):
    pass


def music_status(shell):
    dump = shell("dumpsys", "audio")
    stream = re.search(r"(?ms)^- STREAM_MUSIC:[ \t]*\n(.*?)(?=^- STREAM_|\Z)", dump)
    return stream[1] if stream else ""


def physical_media_is_zero(music):
    return all(re.search(rf"\({output}\): 0(?:\\0)?(?:,|[ \t]*$)", music, re.M)
               for output in ("speaker", "earpiece"))


def only_usb_route(music):
    return bool(re.search(r"(?m)^\s*Devices: remote_submix[ \t]*$", music))


def media_only_dnd(shell):
    policy = shell("dumpsys", "notification", "zen")
    return bool(re.search(r"(?m)^\s*mZenMode=ZEN_MODE_IMPORTANT_INTERRUPTIONS\s*$", policy)
                and re.search(r"(?m)^\s*mConsolidatedPolicy=NotificationManager\.Policy\["
                              r"priorityCategories=PRIORITY_CATEGORY_MEDIA,priorityCallSenders="
                              r".*areChannelsBypassingDnd=false\]", policy))


def silent_usb_audio(shell):
    music = music_status(shell)
    return physical_media_is_zero(music) and only_usb_route(music) and media_only_dnd(shell)


class AndroidAudio:
    def __init__(self, serial, helper, state_dir):
        if not serial or not re.fullmatch(r"[A-Za-z0-9_.-]+", serial):
            raise LiveAudioError("Configure o Android USB com linux/install.sh.")
        self.serial = serial
        self.helper = helper
        self.recovery = state_dir / "live-audio-policy"

    def adb(self, *args):
        try:
            result = subprocess.run(["/usr/bin/adb", "-s", self.serial, *args],
                                    capture_output=True, text=True, check=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            raise LiveAudioError("Falha ao configurar a saída virtual de áudio do Samsung por USB.") from None
        return result.stdout.strip()

    def shell(self, *args):
        return self.adb("shell", *args)

    def push_helper(self):
        if not self.helper.is_file():
            raise LiveAudioError("Instale o componente de áudio com linux/install.sh e o SDK do Android.")
        self.adb("push", str(self.helper), REMOTE_HELPER)

    def policy(self, *args):
        return int(self.shell(f"CLASSPATH={REMOTE_HELPER}", "app_process", "/",
                              "borabrawl.audio.LiveAudio", *args))

    def total_silence(self):
        self.shell("cmd", "notification", "set_dnd", "none")
        for _ in range(8):
            if self.shell("settings", "get", "global", "zen_mode") == "2":
                return
            time.sleep(0.1)
        raise LiveAudioError("O Samsung ainda não confirmou o Silêncio total.")

    def prepare(self):
        self.restore()
        self.total_silence()
        music = music_status(self.shell)
        if not physical_media_is_zero(music):
            self.shell("cmd", "media_session", "volume", "--stream", "3", "--set", "0")
            if not physical_media_is_zero(music_status(self.shell)):
                raise LiveAudioError("O áudio USB exige mídia em zero no alto-falante e no fone do Samsung.")
        self.push_helper()

    def enable(self):
        music = music_status(self.shell)
        maximum = re.search(r"(?m)^\s*Max: (\d+)[ \t]*$", music)
        if not (maximum and only_usb_route(music) and physical_media_is_zero(music)):
            raise LiveAudioError("O Samsung não confirmou que a mídia sai apenas pela rota virtual USB.")
        original = self.policy("inspect")
        self.recovery.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.recovery.parent, delete=False) as pending:
            pending.write(f"{self.serial} {original}\n")
        Path(pending.name).replace(self.recovery)
        if original != MEDIA_CATEGORY:
            self.policy("media")
        self.shell("cmd", "notification", "set_dnd", "priority")
        for _ in range(8):
            if media_only_dnd(self.shell):
                break
            time.sleep(0.1)
        else:
            raise LiveAudioError("O Samsung não confirmou que apenas mídia está liberada no modo Ao Vivo.")
        self.policy("gain", maximum[1])
        LOG.info("Áudio interno USB ativo. Alto-falante e fone em zero, alertas silenciados.")

    def restore(self):
        try:
            saved = self.recovery.read_text().split()
        except FileNotFoundError:
            return
        if len(saved) != 2 or saved[0] != self.serial or not saved[1].isdecimal():
            raise LiveAudioError("A recuperação da política de áudio pertence a outro aparelho ou está inválida.")
        self.total_silence()
        self.push_helper()
        if self.policy("inspect") == MEDIA_CATEGORY and saved[1] != str(MEDIA_CATEGORY):
            self.policy("restore", saved[1])
        self.recovery.unlink()


class AudioPipe:
    def __init__(self):
        self.latest_at = 0.0
        self.ready = threading.Event()
        self.pcm = deque(maxlen=12)

    def read(self, source):
        try:
            with source, wave.open(source, "rb") as stream:
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 2, 2):
                    return
                while block := stream.readframes(SAMPLES):
                    if len(block) == len(SILENCE):
                        self.latest_at = time.monotonic()
                        self.pcm.append((self.latest_at, block))
                        self.ready.set()
        except (EOFError, OSError, wave.Error):
            pass
        finally:
            self.ready.set()

    def block(self, visible):
        now = time.monotonic()
        if now - self.latest_at > 3:
            raise LiveAudioError("O Samsung parou de enviar a faixa de áudio por USB.")
        if not visible:
            self.pcm.clear()
            return SILENCE
        while self.pcm:
            timestamp, block = self.pcm.popleft()
            if now - timestamp < 0.35:
                return block
        return SILENCE


@contextmanager
def capture_usb_audio(phone):
    scrcpy = shutil.which("scrcpy")
    if not scrcpy:
        raise LiveAudioError("Instale o scrcpy com suporte a áudio para transmitir o som do jogo.")
    phone.prepare()
    source = AudioPipe()
    process = reader = None
    try:
        read_fd, write_fd = os.pipe()
        data = os.fdopen(read_fd, "rb")
        try:
            process = subprocess.Popen([
                scrcpy, "-s", phone.serial, "--no-video", "--no-window", "--no-control", "--no-playback",
                "--audio-source=output", "--audio-codec=raw", "--require-audio", "--force-adb-forward",
                "--record-format=wav", f"--record=/proc/self/fd/{write_fd}",
            ], pass_fds=(write_fd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            data.close()
            raise LiveAudioError("O scrcpy não iniciou a captura de áudio por USB.") from None
        finally:
            os.close(write_fd)
        reader = threading.Thread(target=source.read, args=(data,), daemon=True)
        reader.start()
        if not source.ready.wait(timeout=8) or source.latest_at == 0.0:
            raise LiveAudioError("O scrcpy não entregou áudio interno do Android. Desbloqueie e confira a USB.")
        phone.enable()
        yield source
    finally:
        try:
            phone.total_silence()
            phone.restore()
            with suppress(LiveAudioError):
                phone.shell("rm", "-f", REMOTE_HELPER)
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if reader:
                reader.join(timeout=1)
