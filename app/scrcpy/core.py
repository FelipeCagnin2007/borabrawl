import os
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from time import sleep
from typing import Any, Callable, Optional, Tuple, Union

import cv2
import numpy as np
from adbutils import AdbConnection, AdbDevice, AdbError, Network, adb
from av import Packet
from av.codec import CodecContext
from av.error import InvalidDataError

from .const import (
    EVENT_DISCONNECT,
    EVENT_FRAME,
    EVENT_INIT,
    LOCK_SCREEN_ORIENTATION_UNLOCKED,
)
from .control import ControlSender


@dataclass(frozen=True)
class VideoTiming:
    pts_us: int
    received_ns: int
    decoded_ns: int
    backlog_ms: float


class Client:
    def __init__(
        self,
        device: Optional[Union[AdbDevice, str, any]] = None,
        max_width: int = 0,
        bitrate: int = 8000000,
        max_fps: int = 0,
        flip: bool = False,
        block_frame: bool = False,
        stay_awake: bool = False,
        lock_screen_orientation: int = LOCK_SCREEN_ORIENTATION_UNLOCKED,
        connection_timeout: int = 3000,
        encoder_name: Optional[str] = None,
        session_id: Optional[int] = None,
    ):
        """
        Create a scrcpy client, this client won't be started until you call the start function

        Args:
            device: Android device, select first one if none, from serial if str
            max_width: frame width that will be broadcast from android server
            bitrate: bitrate
            max_fps: maximum fps, 0 means not limited (supported after android 10)
            flip: flip the video
            block_frame: only return nonempty frames, may block cv2 render thread
            stay_awake: keep Android device awake
            lock_screen_orientation: lock screen orientation, LOCK_SCREEN_ORIENTATION_*
            connection_timeout: timeout for connection, unit is ms
            encoder_name: encoder name, enum: [OMX.google.h264.encoder, OMX.qcom.video.encoder.avc, c2.qti.avc.encoder, c2.android.avc.encoder], default is None (Auto)
            session_id: optional 31-bit ID that isolates the Android socket and server file
        """
        # Check Params
        assert max_width >= 0, "max_width must be greater than or equal to 0"
        assert bitrate >= 0, "bitrate must be greater than or equal to 0"
        assert max_fps >= 0, "max_fps must be greater than or equal to 0"
        assert (
            -1 <= lock_screen_orientation <= 3
        ), "lock_screen_orientation must be LOCK_SCREEN_ORIENTATION_*"
        assert (
            connection_timeout >= 0
        ), "connection_timeout must be greater than or equal to 0"
        assert encoder_name in [
            None,
            "OMX.google.h264.encoder",
            "OMX.qcom.video.encoder.avc",
            "c2.qti.avc.encoder",
            "c2.android.avc.encoder",
        ]

        # Params
        self.flip = flip
        self.max_width = max_width
        self.bitrate = bitrate
        self.max_fps = max_fps
        self.block_frame = block_frame
        self.stay_awake = stay_awake
        self.lock_screen_orientation = lock_screen_orientation
        self.connection_timeout = connection_timeout
        self.encoder_name = encoder_name
        self.session_id = session_id
        self.socket_name = "scrcpy" if session_id is None else f"scrcpy_{session_id:08x}"
        self.server_path = (
            "/data/local/tmp/scrcpy-server.jar" if session_id is None
            else f"/data/local/tmp/bb{session_id:08x}.jar"
        )

        # Connect to device
        if device is None:
            raise ValueError("scrcpy Client requires an explicit ADB device or serial")
        elif isinstance(device, str):
            device = adb.device(serial=device)

        self.device = device
        self.listeners = dict(frame=[], init=[], disconnect=[])

        # User accessible
        self.last_frame: Optional[np.ndarray] = None
        self.last_video_timing: Optional[VideoTiming] = None
        self.resolution: Optional[Tuple[int, int]] = None
        self.device_name: Optional[str] = None
        self.control = ControlSender(self)

        # Need to destroy
        self.alive = False
        self.__server_stream: Optional[AdbConnection] = None
        self.__video_socket: Optional[socket.socket] = None
        self.control_socket: Optional[socket.socket] = None
        self.control_socket_lock = threading.Lock()

        # Available if start with threaded or daemon_threaded
        self.stream_loop_thread = None

    def __init_server_connection(self) -> None:
        """
        Connect to android server, there will be two sockets, video and control socket.
        This method will set: video_socket, control_socket, resolution variables
        """
        for _ in range(self.connection_timeout // 100):
            try:
                self.__video_socket = self.device.create_connection(
                    Network.LOCAL_ABSTRACT, self.socket_name
                )
                break
            except AdbError:
                sleep(0.1)
                pass
        else:
            raise ConnectionError("Failed to connect to the scrcpy server")

        self.__video_socket.settimeout(max(1, self.connection_timeout / 1000))
        if self.__read_video_bytes(1) != b"\x00":
            raise ConnectionError("Did not receive Dummy Byte!")

        self.control_socket = self.device.create_connection(
            Network.LOCAL_ABSTRACT, self.socket_name
        )
        self.control_socket.settimeout(1)
        self.device_name = self.__read_video_bytes(64).decode("utf-8").rstrip("\x00")
        if not len(self.device_name):
            raise ConnectionError("Did not receive Device Name!")

        codec, width, height = struct.unpack(">4sII", self.__read_video_bytes(12))
        if codec != b"h264" or not (width and height):
            raise ConnectionError("Invalid H.264 video metadata from scrcpy 2.4")
        self.resolution = (width, height)
        self.__video_socket.setblocking(self.session_id is not None)

    def __read_video_bytes(self, size: int) -> bytes:
        result = bytearray()
        while len(result) < size:
            chunk = self.__video_socket.recv(size - len(result))
            if not chunk:
                raise ConnectionError("scrcpy closed the video socket during startup")
            result.extend(chunk)
        return bytes(result)

    def __deploy_server(self) -> None:
        """
        Deploy server to android device
        """
        jar_name = "scrcpy-server.jar"
        server_file_path = os.path.join(
            os.path.abspath(os.path.dirname(__file__)), jar_name
        )
        self.device.sync.push(server_file_path, self.server_path)
        # Keep the Android app_process command compact for older Samsung builds.
        commands = [
            f"CLASSPATH={self.server_path}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            "2.4",  # Scrcpy server version
            f"max_size={self.max_width}",
            f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bitrate}",
            "tunnel_forward=true",
            "audio=false",
            "clipboard_autosync=false"
        ]
        if self.session_id is None:
            commands.extend(("log_level=info", "send_frame_meta=false"))
        else:
            commands.append(f"scid={self.session_id:08x}")
        if self.stay_awake:
            commands.append("stay_awake=true")
        if self.encoder_name:
            commands.append(f"video_encoder={self.encoder_name}")

        self.__server_stream: AdbConnection = self.device.shell(
            commands,
            stream=True,
        )

    def start(self, threaded: bool = False, daemon_threaded: bool = False) -> None:
        """
        Start listening video stream

        Args:
            threaded: Run stream loop in a different thread to avoid blocking
            daemon_threaded: Run stream loop in a daemon thread to avoid blocking
        """
        assert self.alive is False

        try:
            self.__deploy_server()
            self.__init_server_connection()
        except Exception:
            self.stop()
            raise
        self.alive = True
        self.__send_to_listeners(EVENT_INIT)

        if threaded or daemon_threaded:
            self.stream_loop_thread = threading.Thread(
                target=self.__stream_loop, daemon=daemon_threaded
            )
            self.stream_loop_thread.start()
        else:
            self.__stream_loop()

    def stop(self) -> None:
        """
        Stop listening (both threaded and blocked)
        """
        self.alive = False
        if self.__server_stream is not None:
            try:
                self.__server_stream.close()
            except Exception:
                pass

        if self.control_socket is not None:
            try:
                self.control_socket.close()
            except Exception:
                pass

        if self.__video_socket is not None:
            try:
                self.__video_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.__video_socket.close()
            except Exception:
                pass

    def __stream_loop(self) -> None:
        """
        Core loop for video parsing
        """
        codec = CodecContext.create("h264", "r")
        if self.session_id is not None:
            try:
                self.__stream_framed_video(codec)
            except (ConnectionError, OSError):
                self.__disconnected()
            return
        while self.alive:
            try:
                raw_h264 = self.__video_socket.recv(0x100000)
                if raw_h264 == b"":
                    raise ConnectionError("Video stream is disconnected")
                packets = codec.parse(raw_h264)
                for packet in packets:
                    self.__decode_frames(codec, packet)
            except (BlockingIOError, InvalidDataError):
                time.sleep(0.01)
                if not self.block_frame:
                    self.__send_to_listeners(EVENT_FRAME, None)
            except (ConnectionError, OSError):  # Socket closed or reset by emulator/host
                self.__disconnected()
                return

    def __stream_framed_video(self, codec) -> None:
        # scrcpy prefixes SPS/PPS and video packets with flags and a packet length.
        # Bound reads and feed full packets to PyAV, including on an idle screen.
        config = b""
        arrived = {}
        clock_offsets = deque(maxlen=240)
        last_pts = None
        while self.alive:
            flags, size = struct.unpack(">QI", self.__read_video_bytes(12))
            if not 0 < size <= 16 * 1024 * 1024:
                raise ConnectionError("Invalid scrcpy video packet length")
            data = self.__read_video_bytes(size)
            if flags & (1 << 63):
                config = data
                continue
            packet = Packet(config + data)
            config = b""
            pts = flags & ((1 << 62) - 1)
            if last_pts is not None and pts <= last_pts:
                clock_offsets.clear()
                arrived.clear()
            last_pts = pts
            packet.pts, packet.time_base = pts, Fraction(1, 1_000_000)
            received = time.monotonic_ns()
            offset = received - pts * 1_000
            clock_offsets.append(offset)
            arrived[pts] = received, (offset - min(clock_offsets)) / 1_000_000
            if len(arrived) > 32:
                arrived.pop(next(iter(arrived)))
            try:
                self.__decode_frames(codec, packet, arrived)
            except InvalidDataError:
                continue

    def __decode_frames(self, codec, packet, arrived=None) -> None:
        for frame in codec.decode(packet):
            pts = frame.pts
            timing = arrived.pop(pts, None) if arrived is not None else None
            frame = frame.to_ndarray(format="rgb24")
            if self.flip:
                frame = cv2.flip(frame, 1)
            self.last_video_timing = VideoTiming(pts, timing[0], time.monotonic_ns(), timing[1]) if timing else None
            self.last_frame = frame
            self.resolution = (frame.shape[1], frame.shape[0])
            self.__send_to_listeners(EVENT_FRAME, frame)

    def __disconnected(self) -> None:
        if self.alive:
            self.stop()
            self.__send_to_listeners(EVENT_DISCONNECT)

    def add_listener(self, cls: str, listener: Callable[..., Any]) -> None:
        """
        Add a video listener

        Args:
            cls: Listener category, support: init, frame
            listener: A function to receive frame np.ndarray
        """
        self.listeners[cls].append(listener)

    def remove_listener(self, cls: str, listener: Callable[..., Any]) -> None:
        """
        Remove a video listener

        Args:
            cls: Listener category, support: init, frame
            listener: A function to receive frame np.ndarray
        """
        self.listeners[cls].remove(listener)

    def __send_to_listeners(self, cls: str, *args, **kwargs) -> None:
        """
        Send event to listeners

        Args:
            cls: Listener type
            *args: Other arguments
            *kwargs: Other arguments
        """
        for fun in self.listeners[cls]:
            fun(*args, **kwargs)
