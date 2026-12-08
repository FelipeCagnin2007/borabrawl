from __future__ import annotations

import logging
import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np
from adbutils import AdbClient, AdbError

import scrcpy
from phone_secondary_attack import PrimaryCast, aimed_secondary_target, secondary_attack_timing
from utils import load_toml_as_dict
from window_controller import WindowController, resolve_brawl_stars_package

from .battery import parse_battery_dump
from .live_audio import silent_usb_audio


LOG = logging.getLogger(__name__)
BOT_WIDTH, BOT_HEIGHT = 960, 540
MANUAL_POINTER = 9
TOUCH_ACTIONS = {"down": scrcpy.ACTION_DOWN, "move": scrcpy.ACTION_MOVE, "up": scrcpy.ACTION_UP}


@dataclass(frozen=True)
class Frame:
    raw: np.ndarray
    game: np.ndarray | None
    timestamp: float
    number: int
    geometry: int
    ready_ns: int = 0
    video_timing: object | None = None


class UsbController(WindowController):
    """Reuse the bot's movement and gesture methods with a physical display."""

    inference_device = "cpu"
    selected_emulator = "Android USB"
    emulator_autorestart = False
    lobby_brawler_button = (180, 491)
    brawler_grid_scroll_x = 1110
    brawler_grid_vertical_scale = 16 / 19
    brawl_ball_vision = True
    attack_button = (1598, 656)
    super_button = (1332, 782)
    super_crop_area = (1284, 725, 1380, 839)
    idle_reload_button = (960, 970)
    replay_button = (1390, 995)
    replay_button_region = (1240, 940, 302, 114)
    FRAME_STALE_TIMEOUT = 15.0

    def __init__(self, serial, *, package=None):
        cfg = load_toml_as_dict("cfg/general_config.toml")
        self.brawl_stars_package = package or resolve_brawl_stars_package(cfg)
        self.connected_serial = serial
        self.adb = AdbClient(host="127.0.0.1", port=5037, socket_timeout=3)
        self.device = self.adb.device(serial)
        self.scrcpy_max_width = int(cfg.get("scrcpy_max_width", 960) or 960)
        self.scrcpy_max_fps = int(cfg.get("scrcpy_max_fps", 60) or 60)
        self.scrcpy_bitrate = int(cfg.get("scrcpy_bitrate", 3_000_000) or 3_000_000)
        self.scrcpy_restart_count = 0
        self.display_repair_count = 0
        self.app_restart_count = 0
        self.emulator_restart_count = 0
        self.brawler_power_level = None
        self.lobby_player = ""
        self.game_build = ""
        self.scrcpy_client = None
        self.width, self.height = BOT_WIDTH, BOT_HEIGHT
        self.width_ratio = self.height_ratio = self.scale_factor = 0.5
        # Start each movement on the resting thumb in the USB game view.
        self.joystick_x, self.joystick_y = 151, 408
        self.PID_JOYSTICK, self.PID_ATTACK = 1, 2
        self.re_apply_movement = True
        self.are_we_moving = False
        self.last_joystick_pos = (None, None)
        self.last_joystick_down_time = 0.0
        self._capture_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._input_lock = threading.RLock()
        self._frame_ready = threading.Event()
        self._frame = None
        self._frame_number = 0
        self._geometry = 0
        self._input_mode = "blocked"
        self._pointers = {}
        self.attack_down_ns = self.attack_up_ns = 0
        self._aim_ticket = None
        self._secondary_attack = None
        self._primary_cast = None
        self.display_state = "pending"
        self._display_original = None
        self._display_recorded = False
        self._brightness_original = None
        self._display_check_at = 0.0

    def usb_state(self):
        try:
            for info in self.adb.list(extended=True):
                if info.serial == self.connected_serial:
                    return info.state if info.state != "device" or "usb" in info.tags else "offline"
        except (OSError, AdbError):
            pass
        return "offline"

    def _shell(self, *args, timeout=4):
        return self.device.shell(list(args), timeout=timeout)

    def read_battery(self):
        try:
            return parse_battery_dump(self._shell("dumpsys", "battery", timeout=2))
        except (AdbError, OSError, TimeoutError):
            return None

    def _physical_display_power(self):
        output = self._shell("dumpsys", "SurfaceFlinger", "--displays", timeout=2)
        display = re.search(r"DisplayDevice\{[^\n]*\binternal\b[^\n]*\}\s*\n\s*powerMode=\w+\s*\((\d+)\)", output)
        return int(display[1]) if display else None

    def remember_display(self):
        if not self._display_recorded:
            try:
                self._display_original = self._physical_display_power()
            except (AdbError, OSError, TimeoutError):
                return
            self._display_recorded = self._display_original is not None

    def _video_after(self, number):
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and self.capturing:
            frame = self.latest()
            if frame and frame.number > number and frame.game is not None:
                if np.max(frame.game[::16, ::16]) > 16:
                    return True
            time.sleep(0.04)
        return False

    def ensure_display_dark(self):
        with self._capture_lock:
            frame = self.latest()
            if not self.capturing or not frame or frame.game is None:
                return False
            now = time.monotonic()
            if self.display_state in {"off", "minimum"} and now < self._display_check_at:
                return True
            self._display_check_at = now + 15
            self.remember_display()
            client = self.scrcpy_client
            if self.display_state != "minimum":
                try:
                    if self._physical_display_power() != scrcpy.POWER_MODE_OFF:
                        client.control.set_screen_power_mode(scrcpy.POWER_MODE_OFF)
                        if not self._video_after(frame.number):
                            raise RuntimeError("A imagem parou após apagar a tela.")
                    if self._physical_display_power() == scrcpy.POWER_MODE_OFF:
                        if self.display_state != "off":
                            LOG.info("Display físico apagado, com captura USB ativa")
                        self.display_state = "off"
                        return True
                except (AdbError, OSError, TimeoutError, RuntimeError):
                    LOG.warning("Tentando brilho mínimo após falha ao confirmar a tela apagada.")
            try:
                client.control.set_screen_power_mode(scrcpy.POWER_MODE_NORMAL)
                if self._brightness_original is None:
                    self._brightness_original = tuple(self._shell("settings", "get", "system", key).strip()
                                                      for key in ("screen_brightness_mode", "screen_brightness"))
                for key in ("screen_brightness_mode", "screen_brightness"):
                    if self._shell("settings", "get", "system", key).strip() != "0":
                        self._shell("settings", "put", "system", key, "0")
                if (self._shell("settings", "get", "system", "screen_brightness").strip() == "0"
                        and self._video_after(frame.number)):
                    self.display_state = "minimum"
                    return True
            except (AdbError, OSError, TimeoutError):
                LOG.warning("O brilho mínimo também ficou sem confirmação.")
            self.display_state = "pending"
            return False

    def restore_display(self):
        with self._capture_lock:
            if self._brightness_original:
                for key, value in zip(("screen_brightness_mode", "screen_brightness"), self._brightness_original):
                    if value == "null":
                        self._shell("settings", "delete", "system", key)
                    elif value.isdecimal():
                        self._shell("settings", "put", "system", key, value)
                self._brightness_original = None
            if self.capturing and self._display_original in {scrcpy.POWER_MODE_OFF, scrcpy.POWER_MODE_NORMAL}:
                self.scrcpy_client.control.set_screen_power_mode(self._display_original)
            elif self._display_original == scrcpy.POWER_MODE_NORMAL and self._physical_display_power() == scrcpy.POWER_MODE_OFF:
                self.wake()
            self._display_recorded = False
            self._display_original = None
            self.display_state = "pending"

    def read_game_build(self):
        try:
            package = self._shell("dumpsys", "package", self.brawl_stars_package)
        except (AdbError, OSError):
            return ""
        version = re.search(r"(?m)^\s*versionName=([\d.]+)\s*$", package)
        return version[1] if version else ""

    def ensure_silent(self):
        """Keep physical outputs silent, including while the live encoder captures media."""
        zen = self._shell("settings", "get", "global", "zen_mode").strip()
        volume = self._shell("cmd", "media_session", "volume", "--stream", "3", "--get")
        if zen == "2" and re.search(r"\bvolume is 0\b", volume):
            return
        if zen == "1" and silent_usb_audio(self._shell):
            return
        self._shell("cmd", "media_session", "volume", "--stream", "3", "--set", "0")
        self._shell("cmd", "notification", "set_dnd", "none")
        zen = self._shell("settings", "get", "global", "zen_mode").strip()
        volume = self._shell("cmd", "media_session", "volume", "--stream", "3", "--get")
        if zen != "2" or not re.search(r"\bvolume is 0\b", volume):
            raise RuntimeError("O Android ainda não confirmou o silêncio total e mídia em zero.")
        LOG.info("Silêncio total confirmado no Android")

    def wake(self):
        self._shell("input", "keyevent", "KEYCODE_WAKEUP")

    def is_locked(self):
        policy = self._shell("dumpsys", "window", "policy")
        return bool(re.search(r"\b(?:showing|mKeyguardShowing)=true\b", policy))

    def open_game(self):
        self.ensure_silent()
        LOG.info("Saídas físicas silenciadas antes de abrir o jogo")
        if self.is_locked():
            return False
        component = self._shell(
            "cmd", "package", "resolve-activity", "--brief",
            "-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER",
            "-p", self.brawl_stars_package,
        ).strip().splitlines()
        if not component or not component[-1].startswith(f"{self.brawl_stars_package}/"):
            raise RuntimeError("O Brawl Stars precisa estar instalado e habilitado no Samsung.")
        result = self._shell("am", "start", "-n", component[-1], timeout=6)
        if re.search(r"(?:Error|Exception|unable to resolve)", result, re.IGNORECASE):
            raise RuntimeError("O Android recusou a abertura do Brawl Stars.")
        LOG.info("Brawl Stars aberto no Android")
        return True

    def close_game(self):
        if self.usb_state() != "device":
            raise ConnectionError("O S10e está desconectado e não recebeu o comando de fechar o jogo.")
        result = self._shell("am", "force-stop", self.brawl_stars_package, timeout=5)
        if re.search(r"(?:Error|Exception)", result, re.IGNORECASE):
            raise RuntimeError("O Android recusou o fechamento do Brawl Stars.")
        if self._shell("pidof", self.brawl_stars_package).strip():
            raise RuntimeError("O Brawl Stars ainda está em execução no Android.")
        LOG.info("Brawl Stars fechado no Android")

    def is_brawl_stars_running(self):
        focus = self._shell("dumpsys", "activity", "activities")
        return any(
            self.brawl_stars_package + "/" in line for line in focus.splitlines()
            if "mResumedActivity:" in line or "topResumedActivity=" in line
        )

    def game_process_exists(self):
        # Foreground loss can be a popup or a system transition. pidof only
        # authorizes reopening an app that has actually exited.
        result = self._shell("pidof", self.brawl_stars_package, timeout=3)
        return any(part.isdecimal() for part in result.split())

    def is_game_visible(self):
        try:
            focus = self._shell("dumpsys", "window", "displays", timeout=2)
        except (AdbError, OSError):
            return False
        return any(self.brawl_stars_package + "/" in line for line in focus.splitlines()
                   if "mCurrentFocus=" in line)

    def start_brawl_stars_app(self, *, display_id=0):
        with self._input_lock:
            return self._input_mode == "bot" and self.open_game()

    def restart_brawl_stars(self):
        with self._input_lock:
            if self._input_mode != "bot":
                return False
            self.close_game()
            self.app_restart_count += 1
            return self.open_game()

    def restart_emulator_profile(self):
        return False

    def check_display_passive(self):
        return True

    def repair_display_after_match(self):
        return True

    @property
    def capturing(self):
        return self.scrcpy_client is not None and self.scrcpy_client.alive

    def capture_ready(self):
        with self._capture_lock:
            return self.capturing and self.latest() is not None

    def _receive(self, client, raw):
        if raw is None:
            return
        height, width = raw.shape[:2]
        game = cv2.resize(raw, (BOT_WIDTH, BOT_HEIGHT)) if width > height else None
        with self._frame_lock:
            if self.scrcpy_client is not client:
                return
            rotated = self._frame is not None and self._frame.raw.shape[:2] != raw.shape[:2]
            if rotated:
                self._geometry += 1
            self._frame_number += 1
            self._frame = Frame(raw, game, time.time(), self._frame_number, self._geometry,
                                time.monotonic_ns(), getattr(client, "last_video_timing", None))
            self._frame_ready.set()
        if rotated:
            with self._input_lock:
                self._release_pointers()

    def start_capture(self):
        with self._capture_lock:
            self.close()
            self._display_check_at = 0
            self.display_state = "pending"
            client = scrcpy.Client(
                device=self.device, max_width=self.scrcpy_max_width, max_fps=self.scrcpy_max_fps,
                bitrate=self.scrcpy_bitrate, stay_awake=True, session_id=secrets.randbits(31),
            )
            client.add_listener(scrcpy.EVENT_FRAME, lambda raw: self._receive(client, raw))
            client.add_listener(scrcpy.EVENT_DISCONNECT, self._frame_ready.set)
            self.scrcpy_client = client
            try:
                client.start(daemon_threaded=True)
                if not self._frame_ready.wait(5) or not self.capturing or self.latest() is None:
                    raise ConnectionError("O scrcpy não retornou vídeo do Samsung.")
            except Exception:
                self.close()
                raise

    def restart_scrcpy_client(self):
        with self._capture_lock:
            with self._input_lock:
                if self._input_mode != "bot":
                    return False
            try:
                self.start_capture()
            except (OSError, AdbError) as exc:
                LOG.warning("Falha ao recuperar a captura: %s", exc)
                return False
            self.scrcpy_restart_count += 1
            return True

    def reconnect_scrcpy(self, max_retries=3):
        return self.restart_scrcpy_client()

    def latest(self):
        with self._frame_lock:
            return self._frame

    def get_latest_frame(self):
        frame = self.latest()
        return (frame.game, frame.timestamp) if frame else (None, 0.0)

    def get_latest_frame_id(self):
        frame = self.latest()
        return frame.number if frame else 0

    def screenshot(self):
        return self.capture_frame().game

    def capture_frame(self):
        frame = self.latest()
        if not self.capturing or frame is None or frame.game is None:
            raise ConnectionError("O jogo precisa estar visível em paisagem.")
        return frame

    def read_trophy_result(self, screenshot, result):
        from phone_trophies import read_trophy_result

        frame = self.latest()
        reading = read_trophy_result(frame.raw if frame else screenshot, result)
        return replace(reading, frame=frame.raw) if reading is not None and frame is not None else reading

    @staticmethod
    def has_result_statistics(screenshot):
        from phone_trophies import result_shows_statistics

        return result_shows_statistics(screenshot)

    def read_lobby_trophies(self, screenshot):
        from phone_trophies import read_lobby_power_level, read_lobby_trophy_total
        from state_finder import is_in_lobby

        frame = self.latest()
        game_view = frame.game if frame else screenshot
        if game_view is None or not is_in_lobby(cv2.cvtColor(game_view, cv2.COLOR_RGB2BGR)):
            return None
        view = frame.raw if frame else screenshot
        if self.brawler_power_level is None:
            self.brawler_power_level = read_lobby_power_level(view)
            new_frame = self.latest() if frame and self.brawler_power_level is None else None
            if (new_frame and new_frame.number != frame.number and new_frame.game is not None
                    and is_in_lobby(cv2.cvtColor(new_frame.game, cv2.COLOR_RGB2BGR))):
                self.brawler_power_level = read_lobby_power_level(new_frame.raw)
        return read_lobby_trophy_total(view)

    def read_battle_statistics(self, screenshot):
        from phone_trophies import read_battle_statistics

        return read_battle_statistics(screenshot, self.lobby_player)

    def press(self, key, delay=0.02, touch_up=True, touch_down=True):
        if key in ("attack", "super"):
            x, y = self.attack_button if key == "attack" else self.super_button
            return self.click(x * self.width_ratio, y * self.height_ratio, delay, touch_up=touch_up, touch_down=touch_down)
        return super().press(key, delay, touch_up=touch_up, touch_down=touch_down)

    def _combat_points(self, angle, strength, super_button=False):
        x, y = self.super_button if super_button else self.attack_button
        origin = x * self.width_ratio, y * self.height_ratio
        radius = 110.0 * min(1, max(0.16, strength)) * self.width / BOT_WIDTH
        radians = math.radians(angle)
        return origin, (origin[0] + radius * math.cos(radians), origin[1] + radius * math.sin(radians))

    def configure_match_attack(self, mode, brawler, policy):
        self._secondary_attack = secondary_attack_timing(mode, brawler) if policy == "candidate" else None
        self._primary_cast = None

    def try_secondary_attack(self, view, frame_time, *, clear, walk=None, holding_ball=False, camera=(0, 0)):
        self.secondary_origin = None
        timing, primary = self._secondary_attack, self._primary_cast
        if timing is None or primary is None:
            return None
        elapsed = time.monotonic() - primary.started
        if holding_ball or elapsed > timing.latest:
            self._primary_cast = None
            return None
        if view is None or elapsed < timing.earliest or not 0 <= time.time() - frame_time <= 0.42:
            return None
        tile = self.width * 32.0 / BOT_WIDTH
        if primary.origin is None:
            origin = view.own.position
            nearest = min(view.enemies, key=lambda enemy: math.dist(origin, enemy.position), default=None)
            if (nearest is None or nearest.shield or math.dist(origin, nearest.position) > timing.target_reach * tile
                    or not clear(origin, nearest.position)):
                return None
            self._primary_cast = None
            self.secondary_origin = origin
            return nearest.position if self.press("attack") else None
        launch = tuple(point + shift - previous for point, shift, previous in zip(primary.origin, camera, primary.camera))
        gesture_time = .085
        if elapsed + gesture_time > timing.latest:
            return None
        angle = math.radians(primary.angle)
        distance = (elapsed + gesture_time) * timing.jar_speed * tile
        origin = (launch[0] + math.cos(angle) * distance, launch[1] + math.sin(angle) * distance)
        if not clear(launch, origin):
            return None
        target = aimed_secondary_target(origin, view.enemies, timing, tile, clear, gesture_time=gesture_time, walk=walk)
        if target is None:
            return None
        dx, dy = target[0] - origin[0], target[1] - origin[1]
        aimed = self.cast_combat(math.degrees(math.atan2(dy, dx)), follow_up=False)
        if aimed:
            self.secondary_origin = origin
        return target if aimed else None

    def cast_combat(self, angle, *, super_button=False, strength=1.0, tap=False, hold=False, settle_aim=False,
                    follow_up=True, follow_up_origin=None, camera=(0, 0)):
        secondary = self._secondary_attack if follow_up and not super_button and not hold else None
        if not follow_up:
            self._primary_cast = None
        if secondary and self._primary_cast is not None:
            if time.monotonic() - self._primary_cast.started <= secondary.latest:
                return False
            self._primary_cast = None
        if tap and not hold:
            sent = self.press("super" if super_button else "attack")
        else:
            start, finish = self._combat_points(angle, strength, super_button)
            # The game needs time to render the intended distance before release.
            aim_delay = 0.09 if settle_aim else 0.015
            sent = self.swipe(*start, *finish, duration=0.065, step_len=20, hold=aim_delay,
                              release=not hold, pointer_id=self.PID_ATTACK)
        if sent and secondary:
            self._primary_cast = PrimaryCast(time.monotonic(), angle, follow_up_origin, camera)
        elif sent and super_button:
            self._primary_cast = None
        return sent

    def reserve_aim(self, geometry):
        with self._input_lock:
            frame = self.latest()
            if (self._input_mode != "bot" or frame is None or frame.geometry != geometry
                    or self._aim_ticket is not None or self.PID_ATTACK in self._pointers):
                return None
            primary = self._primary_cast
            if self._secondary_attack and primary is not None:
                if time.monotonic() - primary.started <= self._secondary_attack.latest:
                    return None
                self._primary_cast = None
            self._aim_ticket = (object(), geometry)
            return self._aim_ticket

    def _aim_edge(self, ticket, point, action):
        with self._input_lock:
            if ticket is not self._aim_ticket or self._input_mode != "bot":
                return False
            frame = self.latest()
            if frame is None or frame.geometry != ticket[1] or frame.game is None:
                return False
            height, width = frame.raw.shape[:2]
            return self._touch(point[0] * width / BOT_WIDTH, point[1] * height / BOT_HEIGHT, action, self.PID_ATTACK)

    def cancel_aim(self, ticket=None):
        with self._input_lock:
            current = getattr(self, "_aim_ticket", None)
            if current is None or ticket is not None and ticket is not current:
                return
            self._aim_ticket = None
            client = self.scrcpy_client
            if self.PID_ATTACK not in self._pointers or client is None or not client.resolution:
                return
            center, _ = self._combat_points(0, 1)
            width, height = client.resolution
            x, y = center[0] * width / BOT_WIDTH, center[1] * height / BOT_HEIGHT
            if self._touch(x, y, scrcpy.ACTION_MOVE, self.PID_ATTACK):
                self._touch(x, y, scrcpy.ACTION_UP, self.PID_ATTACK)
            self._pointers.pop(self.PID_ATTACK, None)

    def revalidated_attack(self, ticket, angle, strength, settle, resolve):
        try:
            if resolve() is None:
                return None
            start, point = self._combat_points(angle, strength)
            if not self._aim_edge(ticket, start, scrcpy.ACTION_DOWN):
                return None
            down = self.attack_down_ns
            steps = max(1, int(math.dist(start, point) / 20))
            duration = .065 if settle else .035
            for i in range(1, steps + 1):
                time.sleep(duration / steps)
                step = tuple(a + (b - a) * i / steps for a, b in zip(start, point))
                if not self._aim_edge(ticket, step, scrcpy.ACTION_MOVE):
                    return None
            time.sleep(.09 if settle else .015)
            solved = resolve()
            if solved is None:
                return None
            _, aimed = self._combat_points(solved.angle, solved.strength)
            if math.dist(point, aimed) > 3:
                if not self._aim_edge(ticket, aimed, scrcpy.ACTION_MOVE):
                    return None
                time.sleep(.045 if settle else .015)
                solved = resolve()
                if solved is None:
                    return None
                _, recent = self._combat_points(solved.angle, solved.strength)
                if math.dist(aimed, recent) > (9 if settle else 12):
                    return None
                if not self._aim_edge(ticket, recent, scrcpy.ACTION_MOVE):
                    return None
                aimed = recent
            with self._input_lock:
                if not self._aim_edge(ticket, aimed, scrcpy.ACTION_UP):
                    return None
                up = self.attack_up_ns
                self._aim_ticket = None
                if self._secondary_attack is not None:
                    self._primary_cast = PrimaryCast(up / 1_000_000_000, solved.angle, solved.origin, solved.snapshot.camera)
                return solved, down, up
        finally:
            self.cancel_aim(ticket)

    def adjust_combat_aim(self, angle):
        _, finish = self._combat_points(angle, 1)
        return self.touch_move(*finish, pointer_id=self.PID_ATTACK)

    def release_combat_aim(self, *, angle=0, cancel=False):
        start, finish = self._combat_points(angle, 1)
        point = start if cancel else finish
        self.touch_move(*point, pointer_id=self.PID_ATTACK)
        return self.touch_up(*point, pointer_id=self.PID_ATTACK)

    def _touch(self, x, y, action, pointer):
        client = self.scrcpy_client
        if client is None or not client.alive or not client.resolution:
            return False
        if action != scrcpy.ACTION_DOWN and pointer not in self._pointers:
            return False
        width, height = client.resolution
        point = (min(width - 1, max(0, int(x))), min(height - 1, max(0, int(y))))
        try:
            client.control.touch(*point, action, pointer)
        except OSError:
            return False
        if pointer == self.PID_ATTACK:
            if action == scrcpy.ACTION_DOWN:
                self.attack_down_ns = time.monotonic_ns()
            elif action == scrcpy.ACTION_UP:
                self.attack_up_ns = time.monotonic_ns()
        if action == scrcpy.ACTION_UP:
            self._pointers.pop(pointer, None)
        else:
            self._pointers[pointer] = point
        return True

    def _send_scrcpy_touch(self, x, y, action, pointer_id=0, retry=True):
        with self._input_lock:
            frame = self.latest()
            if self._input_mode != "bot" or frame is None or frame.game is None:
                return False
            height, width = frame.raw.shape[:2]
            return self._touch(x * width / BOT_WIDTH, y * height / BOT_HEIGHT, action, pointer_id)

    def _adb_tap(self, x, y):
        return False

    def android_back(self):
        with self._input_lock:
            if self._input_mode != "bot" or not self.capturing:
                return False
            try:
                self.scrcpy_client.control.keycode(scrcpy.KEYCODE_BACK, scrcpy.ACTION_DOWN)
                self.scrcpy_client.control.keycode(scrcpy.KEYCODE_BACK, scrcpy.ACTION_UP)
            except OSError:
                return False
            return True

    def submit_lobby_search(self, text, *, replace=False):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .'&-]{0,31}", text):
            return False
        with self._input_lock:
            if self._input_mode != "bot" or not self.capturing:
                return False
            try:
                if replace:
                    self._shell("input", "keyevent", "KEYCODE_MOVE_END", *(["KEYCODE_DEL"] * 16), timeout=2.5)
                self._shell("input", "text", text.replace(" ", "%s"), timeout=1.8)
                self._shell("input", "keyevent", "KEYCODE_ENTER", timeout=1.5)
            except (OSError, AdbError):
                return False
        return True

    def submit_lobby_search_native(self, text):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .'&-]{0,31}", text):
            return False
        with self._input_lock:
            if self._input_mode != "bot" or not self.capturing:
                return False
            try:
                control = self.scrcpy_client.control
                control.text(text)
                control.keycode(scrcpy.KEYCODE_ENTER, scrcpy.ACTION_DOWN)
                control.keycode(scrcpy.KEYCODE_ENTER, scrcpy.ACTION_UP)
            except OSError:
                return False
        return True

    def manual_touch(self, action, x, y, geometry):
        with self._input_lock:
            frame = self.latest()
            if self._input_mode != "manual" or frame is None or geometry != frame.geometry:
                return False
            height, width = frame.raw.shape[:2]
            return self._touch(x * (width - 1), y * (height - 1), TOUCH_ACTIONS[action], MANUAL_POINTER)

    def release_manual(self):
        with self._input_lock:
            point = self._pointers.get(MANUAL_POINTER)
            if point is not None:
                self._touch(*point, scrcpy.ACTION_UP, MANUAL_POINTER)
                self._pointers.pop(MANUAL_POINTER, None)

    def _release_pointers(self):
        self.cancel_aim()
        for pointer, point in list(self._pointers.items()):
            self._touch(*point, scrcpy.ACTION_UP, pointer)
        self._pointers.clear()
        self.are_we_moving = False
        self.last_joystick_pos = (None, None)
        self.last_joystick_down_time = 0.0

    def release_movement(self):
        with self._input_lock:
            if self._input_mode == "bot":
                self._release_pointers()

    def set_input_mode(self, mode):
        with self._input_lock:
            if mode != self._input_mode:
                self._release_pointers()
                self._primary_cast = None
                self._input_mode = mode

    def close(self):
        with self._capture_lock:
            with self._input_lock:
                self._release_pointers()
                client, self.scrcpy_client = self.scrcpy_client, None
            if client:
                client.stop()
                thread = client.stream_loop_thread
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=1)
            with self._frame_lock:
                self._frame = None
                self._geometry += 1
                self._frame_ready.clear()
