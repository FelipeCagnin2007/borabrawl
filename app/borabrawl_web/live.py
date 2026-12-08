"""Publish the game's USB video and internal audio to YouTube."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from fractions import Fraction
import json
import logging
import os
from pathlib import Path
import queue
import re
import select
import signal
import stat
import struct
import subprocess
import sys
import threading
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType
import av
import cv2
import numpy as np

from .server import signal_ready
from .live_audio import AndroidAudio, LiveAudioError, RATE, SAMPLES, SILENCE, capture_usb_audio


LOG = logging.getLogger(__name__)
YOUTUBE = "rtmps://a.rtmps.youtube.com:443/live2"
WIDTH, HEIGHT, FPS = 1280, 720, 30
AAC_RATE = 44_100
WORKER_READY_FD = "BORABRAWL_ENCODER_READY_FD"
ENCODER_STOP_SECONDS = 8
FRAME_HEADER = struct.Struct(">IHH")
TIMESTAMP_HEADER = struct.Struct(">4sd")
PROFILES = {"720p": (1280, 720, 4_000_000), "480p": (854, 480, 2_500_000)}
RTMPS_OPTIONS = {
    "fifo_format": "flv",
    "queue_size": "16",
    "format_opts": "tls_verify=1:ca_file=/etc/ssl/certs/ca-certificates.crt:rw_timeout=8000000:flvflags=no_duration_filesize",
}


class LiveError(RuntimeError):
    pass


class GameFeed:
    def __init__(self):
        self.latest: tuple[float, bytes, float | None] | None = None
        self.clip_state = None

    def receive(self, payload):
        captured = None
        if payload.startswith(b"BOR2") and len(payload) > TIMESTAMP_HEADER.size:
            _, captured = TIMESTAMP_HEADER.unpack_from(payload)
            payload = payload[TIMESTAMP_HEADER.size:]
        if len(payload) > FRAME_HEADER.size:
            _, width, height = FRAME_HEADER.unpack_from(payload)
            if width > height > 0:
                self.latest = time.monotonic(), payload[FRAME_HEADER.size:], captured
                return
        self.latest = None


def load_key(path):
    try:
        metadata = path.lstat()
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid()
                or metadata.st_mode & 0o077 or metadata.st_size > 256):
            raise LiveError("A chave do YouTube deve ficar num arquivo privado do usuário.")
        key = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        raise LiveError("Configure a chave do canal com bora-brawl live configurar.") from None
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", key):
        raise LiveError("A chave do YouTube tem formato inválido. Confira a chave de transmissão no Studio.")
    return key


async def capture_game(feed, port, *, shorts=False):
    base = f"http://127.0.0.1:{port}"
    query = "/ws?source=game&timestamps=1" + ("&shorts=1" if shorts else "")
    async with ClientSession(base, headers={"Origin": base}, timeout=ClientTimeout(sock_connect=3)) as client:
        while True:
            try:
                async with client.ws_connect(query, receive_timeout=3) as ws:
                    async for message in ws:
                        if message.type == WSMsgType.BINARY:
                            feed.receive(message.data)
                        elif message.type == WSMsgType.TEXT and message.data == "waiting":
                            feed.latest = None
                            feed.clip_state = None
                        elif shorts and message.type == WSMsgType.TEXT:
                            with contextlib.suppress(ValueError, TypeError, KeyError):
                                clip_state = json.loads(message.data)["shorts"]
                                feed.clip_state = time.monotonic(), clip_state
            except (ClientError, TimeoutError):
                pass
            feed.latest = None
            feed.clip_state = None
            await asyncio.sleep(0.4)


def video_frame(jpeg, width=WIDTH, height=HEIGHT):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    if image is not None:
        h, w = image.shape[:2]
        scale = min(width / w, height / h)
        scaled_width, scaled_height = round(w * scale), round(h * scale)
        left, top = (width - scaled_width) // 2, (height - scaled_height) // 2
        canvas[top:top + scaled_height, left:left + scaled_width] = cv2.resize(image, (scaled_width, scaled_height))
    else:
        label = "BoraBrawl | Aguardando o jogo"
        (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.putText(canvas, label, ((width - label_width) // 2, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (220, 220, 220), 2, cv2.LINE_AA)
    return av.VideoFrame.from_ndarray(canvas, format="bgr24").reformat(format="yuv420p")


def stream_to(output, feed, stop, on_ready, audio_source=None, *, profile="720p", health_path=None, tap=None):
    width, height, bitrate = PROFILES[profile]
    video = output.add_stream("libx264", rate=FPS)
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    video.bit_rate = bitrate
    video.codec_context.thread_count = 2
    video.codec_context.options = {
        "preset": "superfast", "tune": "zerolatency",
        "x264-params": f"nal-hrd=cbr:vbv-maxrate={bitrate // 1000}:vbv-bufsize={bitrate // 500}:keyint=60:scenecut=0",
    }
    # PyAV resamples the 48 kHz USB frames to YouTube's stereo AAC rate.
    audio = output.add_stream("aac", rate=AAC_RATE)
    audio.layout, audio.bit_rate = "stereo", 128_000
    audio_time_base = Fraction(1, RATE)
    silence = av.AudioFrame(format="fltp", layout="stereo", samples=SAMPLES)
    silence.sample_rate = RATE
    silence.time_base = audio_time_base
    for plane in silence.planes:
        plane.update(bytes(plane.buffer_size))

    output.start_encoding()
    started = report_at = time.monotonic()
    ready = False
    video_pts = audio_pts = 0
    jpeg = None
    frame = video_frame(None, width, height)
    frames = fresh = waiting = audio_blocks = skipped = payload_bytes = 0
    mux_peak = encode_peak = source_age = 0.0
    while not stop.is_set():
        now = time.monotonic()
        sample = feed.latest
        live_jpeg = sample[1] if sample and now - sample[0] < 0.8 else None
        if live_jpeg is not None and sample[2] is not None:
            source_age = max(0.0, time.time() - sample[2])
            if source_age > 0.8:
                live_jpeg = None
        captured = sample[2] if live_jpeg is not None and sample[2] is not None else 0.
        if tap is not None:
            tap.scene(now, feed.clip_state, captured, video, audio)
        wall_pts = int((now - started) * FPS)
        if wall_pts - video_pts >= 3:
            skipped += wall_pts - video_pts
            video_pts = wall_pts
            audio_pts = max(audio_pts, ((video_pts * RATE) // (FPS * SAMPLES) - 1) * SAMPLES)
        if live_jpeg is not jpeg:
            jpeg = live_jpeg
            frame = video_frame(jpeg, width, height)
            fresh += jpeg is not None
        frame.pts = video_pts
        frame.time_base = Fraction(1, FPS)
        packets = video.encode(frame)
        encode_peak = max(encode_peak, time.monotonic() - now)
        mux_started = time.monotonic()
        for packet in packets:
            payload_bytes += packet.size
            if tap is not None:
                tap.packet(packet, video=True, captured=captured)
            output.mux(packet)
        mux_peak = max(mux_peak, time.monotonic() - mux_started)
        waiting += jpeg is None
        frames += 1
        video_pts += 1
        while audio_pts * FPS < video_pts * RATE:
            pcm = audio_source.block(live_jpeg is not None) if audio_source is not None else SILENCE
            sample_frame = silence
            if pcm is not SILENCE:
                audio_blocks += 1
                channels = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).T.astype(np.float32, order="C") / 32768.0
                sample_frame = av.AudioFrame.from_ndarray(channels, format="fltp", layout="stereo")
                sample_frame.sample_rate = RATE
                sample_frame.time_base = audio_time_base
            sample_frame.pts = audio_pts
            for packet in audio.encode(sample_frame):
                payload_bytes += packet.size
                if tap is not None:
                    tap.packet(packet, video=False, captured=captured)
                output.mux(packet)
            audio_pts += SAMPLES
        if not ready and video_pts >= 6:
            on_ready()
            ready = True
        if now - report_at >= 5 and health_path is not None:
            elapsed = now - report_at
            write_health(health_path, {
                "updated_at": time.time(), "profile": profile, "seconds": round(now - started),
                "epoch": tap.epoch.hex() if tap is not None else None,
                "fps": round(frames / elapsed, 2), "new_fps": round(fresh / elapsed, 2),
                "duplicate_frames": frames - fresh - waiting, "waiting_frames": waiting, "skipped_pts": skipped,
                "encoded_mbps": round(payload_bytes * 8 / elapsed / 1_000_000, 3),
                "source_age_ms": round(source_age * 1000), "encode_max_ms": round(encode_peak * 1000),
                "mux_max_ms": round(mux_peak * 1000), "game_audio_blocks": audio_blocks,
            })
            frames = fresh = waiting = audio_blocks = skipped = payload_bytes = 0
            mux_peak = encode_peak = source_age = 0.0
            report_at = now
        deadline = started + video_pts / FPS
        stop.wait(max(0, deadline - time.monotonic()))

    for stream in (video, audio):
        for packet in stream.encode(None):
            output.mux(packet)


def write_health(path, stats):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(stats), encoding="utf-8")
        pending.replace(path)
    except OSError as exc:
        LOG.warning("Falha ao registrar a saúde do encoder: %s", exc)


def publish(feed, stop, key, audio_source=None, *, profile="720p", health_path=None, tap=None):
    def on_ready():
        mark_encoder_ready()
        LOG.info("Encoder conectado ao YouTube por RTMPS.")

    # The FIFO muxer forwards TLS options to the network transport. Its
    # small queue also lets readiness wait for media to reach that transport.
    with av.open(f"{YOUTUBE}/{key}", mode="w", format="fifo", options=RTMPS_OPTIONS) as output:
        stream_to(output, feed, stop, on_ready, audio_source, profile=profile, health_path=health_path, tap=tap)


class AudioRelay:
    def __init__(self):
        self.source = None

    def block(self, visible):
        source = self.source
        if source is not None:
            with contextlib.suppress(LiveAudioError):
                return source.block(visible)
        return SILENCE


def follow_usb_audio(phone, stop, relay, startup):
    started = False
    while not stop.is_set():
        try:
            with capture_usb_audio(phone) as source:
                relay.source = source
                if not started:
                    started = True
                    startup.put(None)
                while not stop.wait(0.35) and time.monotonic() - source.latest_at < 3:
                    pass
                relay.source = None
        except Exception as exc:
            relay.source = None
            if not started:
                startup.put(exc)
                return
            LOG.warning("Recuperando o áudio USB: %s", exc)
        stop.wait(1.5)


def publish_with_usb_audio(feed, stop, key, phone, profile, health_path, tap=None):
    startup, relay = queue.Queue(maxsize=1), AudioRelay()
    audio_thread = threading.Thread(target=follow_usb_audio, args=(phone, stop, relay, startup), daemon=True)
    audio_thread.start()
    try:
        try:
            error = startup.get(timeout=22)
        except queue.Empty:
            raise LiveAudioError("O áudio USB não confirmou a inicialização.") from None
        if error:
            raise error
        publish(feed, stop, key, relay, profile=profile, health_path=health_path, tap=tap)
    finally:
        stop.set()
        audio_thread.join(timeout=9)


async def run(key, port, phone, profile, health_path):
    from .shorts_config import ShortsPaths
    from .shorts_media import EncoderTap

    stop = threading.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    feed = GameFeed()
    tap = None
    try:
        tap = EncoderTap(ShortsPaths(state=health_path.parent.parent))
    except OSError:
        LOG.warning("A captura para Shorts está indisponível. A live seguirá normalmente.")
    capture = asyncio.create_task(capture_game(feed, port, shorts=tap is not None))
    try:
        await asyncio.to_thread(publish_with_usb_audio, feed, stop, key, phone, profile, health_path, tap)
    finally:
        stop.set()
        if tap is not None:
            tap.close()
        capture.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await capture


def mark_encoder_ready():
    descriptor = os.environ.pop(WORKER_READY_FD, None)
    if descriptor is None:
        signal_ready()
        return
    with os.fdopen(int(descriptor), "wb") as ready:
        ready.write(b"1")


def supervise_encoder(command, reservation=()):
    # Native muxing can block the worker's Python signal handler when the
    # receiver disappears. Keep the systemd process responsive to stop.
    stopping = threading.Event()
    handlers = {signum: signal.signal(signum, lambda *_: stopping.set())
                for signum in (signal.SIGTERM, signal.SIGINT)}
    read_fd, write_fd = os.pipe()
    child = None
    try:
        env = dict(os.environ, **{WORKER_READY_FD: str(write_fd)})
        env.pop("NOTIFY_SOCKET", None)
        try:
            child = subprocess.Popen(command, env=env, pass_fds=(write_fd, *reservation))
        finally:
            os.close(write_fd)
        awaiting_ready = True
        while child.poll() is None and not stopping.is_set():
            if not awaiting_ready:
                stopping.wait(0.2)
                continue
            if select.select([read_fd], [], [], 0.2)[0]:
                awaiting_ready = False
                if os.read(read_fd, 1) == b"1":
                    signal_ready()
        if stopping.is_set():
            return 0
        return 1 if child.returncode < 0 else child.returncode
    finally:
        os.close(read_fd)
        if child is not None and child.poll() is None:
            try:
                child.terminate()
                child.wait(timeout=ENCODER_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                LOG.warning("O encoder ficou bloqueado no fechamento da conexão. Encerrando o processo de vídeo.")
                child.kill()
                child.wait(timeout=2)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description="Transmissão do BoraBrawl para o YouTube")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--audio-helper", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--restore-audio", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--profile", choices=PROFILES, default=os.environ.get("BORABRAWL_LIVE_PROFILE", "720p"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    av.logging.set_level(av.logging.PANIC)
    cv2.setNumThreads(1)
    try:
        phone = AndroidAudio(os.environ.get("BORABRAWL_ADB_SERIAL"), args.audio_helper, args.state_dir)
        if args.restore_audio:
            phone.restore()
        else:
            if args.key_file is None:
                parser.error("--key-file é obrigatório para iniciar a transmissão")
            if args.profile not in PROFILES:
                parser.error("Use o perfil 720p ou 480p.")
            if WORKER_READY_FD not in os.environ:
                import fcntl
                from .live_training import encoder_reservation
                from .operations import LIVE_LOCK

                args.state_dir.mkdir(parents=True, exist_ok=True)
                with (args.state_dir / LIVE_LOCK).open("a", encoding="utf-8") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
                    try:
                        with encoder_reservation(args.state_dir) as reservation:
                            command = [sys.executable, "-B", "-u", "-m", "borabrawl_web.live", *sys.argv[1:]]
                            return supervise_encoder(command, reservation)
                    except RuntimeError as error:
                        raise LiveError(str(error)) from None
            asyncio.run(run(load_key(args.key_file), args.port, phone, args.profile, args.state_dir / "logs/live_health.json"))
    except (LiveError, LiveAudioError) as error:
        LOG.error("%s", error)
        return 1
    except (av.AVError, OSError) as error:
        # FFmpeg diagnostics can include details of the RTMP publish request.
        LOG.error("Falha no encoder ou na conexão com o YouTube. Código %s.", getattr(error, "errno", None))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
