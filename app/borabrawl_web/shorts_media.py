"""Nonblocking tap of already encoded video and audio and an in-memory clip buffer."""

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import io
import json
import math
import socket
import struct
import time
from uuid import uuid4

import av
import numpy as np

from circuit_policy import read_json


META, VIDEO, KEYFRAME, AUDIO, END = range(5)
HEADER = struct.Struct(">16sQ B d d")
MAX_PACKET = 256 * 1024
MAX_SEGMENT = 44 * 1024 * 1024
MAX_RENDERED = 35 * 1024 * 1024
MARGIN = 1.35
MICROSECOND = Fraction(1, 1_000_000)


class EncoderTap:
    def __init__(self, paths):
        self.paths = paths
        self.epoch = uuid4().bytes
        self.seq = 0
        self.active = self.allowed = False
        self._state = None
        self._check_at = self._meta_at = 0.0
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, MAX_PACKET * 2)

    def close(self):
        if self.active:
            self._send(END, 0., 0., b"")
        self._socket.close()

    def _send(self, kind, pts, stamp, data):
        self.seq += 1
        if len(data) > MAX_PACKET - HEADER.size:
            return
        try:
            self._socket.sendmsg([HEADER.pack(self.epoch, self.seq, kind, pts, stamp), data], [], 0, str(self.paths.socket))
        except OSError:
            # The receiver can disappear or fall behind. The live mux always proceeds.
            pass

    def scene(self, now, snapshot, captured, video, audio):
        if now >= self._check_at:
            self._check_at = now + .65
            try:
                flag = read_json(self.paths.capture, {})
                self.active = flag.get("epoch") == self.epoch.hex() and 0 <= time.time() - flag.get("updated", 0) <= 5
            except (OSError, TypeError, ValueError):
                self.active = False
        if not self.active:
            self.allowed, self._state = False, None
            return
        received, state = snapshot or (0, None)
        state = state if now - received <= .65 and state else {}
        self.allowed = bool(state.get("match") and captured and state.get("approved")
                            and -.2 <= captured - state["approved"] <= .72)
        payload = (state.get("match"), self.allowed, state.get("events"), state.get("result"))
        if payload != self._state or now >= self._meta_at:
            self._state = payload
            self._meta_at = now + .35
            info = {"match": payload[0], "allowed": self.allowed, "events": payload[2], "result": payload[3],
                    "video": (video.codec_context.extradata or b"").hex(),
                    "audio": (audio.codec_context.extradata or b"").hex()}
            self._send(META, 0., 0., json.dumps(info, separators=(",", ":")).encode())

    def packet(self, packet, *, video, captured):
        if not self.allowed or packet.pts is None or packet.time_base is None:
            return
        kind = KEYFRAME if video and packet.is_keyframe else VIDEO if video else AUDIO
        self._send(kind, float(packet.pts * packet.time_base), captured, bytes(packet))


@dataclass(frozen=True)
class MediaPacket:
    kind: int
    pts: float
    stamp: float
    data: bytes


@dataclass(frozen=True)
class Clip:
    match: dict
    event: dict
    result: dict | None
    packets: tuple[MediaPacket, ...]
    video_header: bytes
    audio_header: bytes
    start: float
    end: float
    epoch: str


class Segment:
    def __init__(self, headers):
        self.headers = headers
        self.packets = deque()
        self.bytes = 0
        self.last = None

    def append(self, packet):
        if not self.packets and packet.kind != KEYFRAME:
            return
        self.packets.append(packet)
        self.bytes += len(packet.data)
        if packet.kind != AUDIO:
            self.last = packet
        while self.packets and (self.bytes > MAX_SEGMENT or packet.pts - self.packets[0].pts > 64):
            self.bytes -= len(self.packets.popleft().data)
        while self.packets and self.packets[0].kind != KEYFRAME:
            self.bytes -= len(self.packets.popleft().data)

    def clip(self, epoch, match, event, result, settings):
        if not self.packets or self.last is None:
            return None
        end = self.last.pts - MARGIN
        if not event["at"] and result and not 0 <= result["at"] - self.last.stamp <= 40:
            return None
        if event["at"]:
            # The match proof and the preview frames share the Samsung capture clock.
            anchor = min((packet for packet in self.packets if packet.kind != AUDIO),
                         key=lambda packet: abs(packet.stamp - event["at"]))
            if abs(anchor.stamp - event["at"]) > 1.25 or not anchor.pts - .65 <= end:
                return None
            end = min(end, anchor.pts + 2.5)
        head = next((packet for packet in self.packets if packet.kind == KEYFRAME
                     and end - settings["max_seconds"] <= packet.pts <= end - settings["min_seconds"]), None)
        if head is None:
            return None
        packets = tuple(packet for packet in self.packets if head.pts <= packet.pts <= end)
        if not any(packet.kind == AUDIO for packet in packets):
            return None
        return Clip(match, event, result, packets, *self.headers, head.pts, end, epoch)


class ClipBuffer:
    def __init__(self, ready):
        self.ready = ready
        self.seen = deque(maxlen=96)
        self.epoch = None
        self.seq = 0
        self.match = self.result = None
        self.events = ()
        self.current = self.previous = None

    def reset(self):
        self.match = self.result = None
        self.events = ()
        self.current = self.previous = None
        self.seq = 0

    def _close_span(self):
        if self.current and self.current.packets and self.current.last:
            duration = self.current.last.pts - self.current.packets[0].pts
            if duration >= 10:
                self.previous = self.current
        self.current = None

    def accept(self, data, epoch, settings):
        if len(data) < HEADER.size or len(data) > MAX_PACKET:
            return
        raw, seq, kind, pts, stamp = HEADER.unpack_from(data)
        if raw.hex() != epoch:
            return
        if self.epoch != epoch:
            self.reset()
            self.epoch = epoch
        if seq <= self.seq:
            return
        if self.seq and seq != self.seq + 1:
            self._close_span()
        self.seq = seq
        payload = data[HEADER.size:]
        if kind == META:
            self._meta(payload, settings)
        elif kind == END:
            self._close_span()
        elif self.current is not None and kind in {KEYFRAME, VIDEO, AUDIO} and math.isfinite(pts) and math.isfinite(stamp):
            self.current.append(MediaPacket(kind, pts, stamp, payload))

    def _meta(self, payload, settings):
        try:
            state = json.loads(payload)
            match = state["match"]
            headers = bytes.fromhex(state["video"]), bytes.fromhex(state["audio"])
        except (TypeError, ValueError, KeyError):
            self._close_span()
            return
        result = state.get("result")
        if self.match and result and self.match["id"] == result["match"]:
            self.result = result
            self._choose(settings)
        if not match or not self.match or match["id"] != self.match["id"]:
            self.current = self.previous = self.result = None
            self.match = match
        if not match:
            return
        self.events = tuple(state.get("events") or ())
        # The RTMP FIFO emits H.264 headers in the keyframes. AAC needs its separate config.
        if state.get("allowed") and headers[1] and match["id"] not in self.seen:
            if self.current is None:
                self.current = Segment(headers)
        else:
            self._close_span()
        self._choose(settings)

    def _choose(self, settings):
        if self.match["id"] in self.seen:
            return
        events = sorted(self.events, key=lambda event: event["weight"], reverse=True)
        if self.result and (self.result["victory"] or self.result.get("eliminations")):
            events.append({"kind": "decisive", "at": None, "label": "Reta final da partida", "weight": 50})
        for event in events:
            if event["kind"] not in settings["highlights"]:
                continue
            for segment in (self.current, self.previous):
                if segment and (clip := segment.clip(self.epoch, self.match, event, self.result, settings)):
                    self.seen.append(self.match["id"])
                    self.ready(clip)
                    self.current = self.previous = None
                    return


def _decoder(codec, header):
    decoder = av.CodecContext.create(codec, "r")
    if header:
        decoder.extradata = header
    decoder.thread_count = 1
    return decoder


def _vertical(frame, pts):
    width = 720
    height = round(frame.height * width / frame.width / 2) * 2
    landscape = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
    canvas = np.zeros((1280, width, 3), dtype=np.uint8)
    top = (1280 - height) // 2
    canvas[top:top + height] = landscape
    output = av.VideoFrame.from_ndarray(canvas, format="rgb24").reformat(format="yuv420p")
    output.pts, output.time_base = pts, Fraction(1, 30)
    return output


def render(clip):
    """Decode only the selected GOPs. The entire MP4 remains in memory."""
    video_in = _decoder("h264", clip.video_header)
    audio_in = _decoder("aac", clip.audio_header)
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=44_100)
    target = io.BytesIO()
    video_frames = audio_frames = 0
    with av.open(target, mode="w", format="mp4") as output:
        video = output.add_stream("libx264", rate=30)
        video.width, video.height, video.pix_fmt = 720, 1280, "yuv420p"
        video.codec_context.thread_count = 1
        video.codec_context.options = {"preset": "ultrafast", "crf": "25", "tune": "zerolatency"}
        audio = output.add_stream("aac", rate=44_100)
        audio.layout, audio.bit_rate = "stereo", 112_000
        output.start_encoding()
        for source in clip.packets:
            packet = av.Packet(source.data)
            packet.pts = packet.dts = round((source.pts - clip.start) * 1_000_000)
            packet.time_base = MICROSECOND
            if source.kind == AUDIO:
                for frame in audio_in.decode(packet):
                    frame.pts = None
                    for samples in resampler.resample(frame):
                        samples.pts = round((source.pts - clip.start) * 44_100)
                        samples.time_base = Fraction(1, 44_100)
                        output.mux(audio.encode(samples))
                        audio_frames += 1
            else:
                for frame in video_in.decode(packet):
                    output.mux(video.encode(_vertical(frame, round((source.pts - clip.start) * 30))))
                    video_frames += 1
            if target.tell() > MAX_RENDERED:
                raise ValueError("O Short ultrapassou o limite do buffer de vídeo.")
        output.mux(video.encode(None))
        output.mux(audio.encode(None))
    if not video_frames or not audio_frames or target.tell() > MAX_RENDERED:
        raise ValueError("O corte ficou sem uma faixa válida de imagem ou de áudio.")
    return target.getvalue()
