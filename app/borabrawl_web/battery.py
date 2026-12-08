"""The Android battery reading and the operator's local live service."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess


LOW_BATTERY_PERCENT = 10
RESUME_BATTERY_PERCENT = 80
BATTERY_INTERVAL = 15


@dataclass(frozen=True)
class BatterySample:
    percent: int
    state: str
    plugged: bool


def read_ubuntu_battery(root=Path("/sys/class/power_supply")):
    try:
        supplies = sorted(root.iterdir())
    except OSError:
        return None
    for supply in supplies:
        try:
            if (supply / "type").read_text().strip() != "Battery":
                continue
            if (supply / "present").exists() and (supply / "present").read_text().strip() == "0":
                continue
            percent = int((supply / "capacity").read_text())
            state = (supply / "status").read_text().strip().lower().replace(" ", "-")
        except (OSError, ValueError):
            continue
        if 0 <= percent <= 100:
            return {"percent": percent, "state": state}
    return None


def parse_battery_dump(output):
    fields = {}
    for line in output.splitlines():
        key, separator, value = line.strip().partition(":")
        if separator:
            fields[key.casefold()] = value.strip().casefold()
    try:
        level, scale = int(fields["level"]), int(fields["scale"])
    except (ValueError, KeyError):
        return None
    if not 0 <= level <= scale or scale == 0 or fields.get("present") == "false":
        return None
    plugged = any(fields.get(f"{source} powered") == "true" for source in ("ac", "usb", "wireless", "dock"))
    state = {"2": "charging", "3": "discharging", "4": "not-charging", "5": "full"}.get(fields.get("status"), "unknown")
    return BatterySample(100 * level // scale, state, plugged)


@dataclass
class BatteryShutdown:
    pid: int
    last_video_at: float
    stopping: bool = False
    lobby_frames: int = 0
    last_frame: int | None = None
    requested_at: float = 0.0


class LiveService:
    name = "borabrawl-live.service"

    def start(self):
        from .live import LiveError, load_key

        config = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "borabrawl"
        try:
            load_key(config / "youtube-stream-key")
            subprocess.run(["systemctl", "--user", "start", "--no-block", self.name], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        except LiveError as exc:
            raise ValueError(str(exc)) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("O serviço da live não aceitou o pedido. Confira o journal do encoder.") from exc

    def inspect(self):
        try:
            output = subprocess.check_output(
                ["systemctl", "--user", "show", self.name, "-p", "MainPID", "-p", "ActiveState"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            )
            fields = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
            return fields["ActiveState"], int(fields["MainPID"])
        except (OSError, subprocess.SubprocessError, KeyError, ValueError):
            return None

    def stop(self):
        try:
            subprocess.run(["systemctl", "--user", "stop", "--no-block", self.name], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return False
        return True
