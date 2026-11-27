"""Verify the configured test room before sending a match launch."""

from dataclasses import dataclass
import re
import time

from circuit_policy import read_json
from phone_skins import label_key


GENERIC_LABELS = {"batalhaamistosa", "friendlybattle", "jogardenovo", "playagain",
                  "brawlstars", "salaprivada", "privateroom", "roomcode", "codigodasala"}


@dataclass(frozen=True)
class Marker:
    text: str
    region: tuple[float, float, float, float]

    @classmethod
    def read(cls, fields):
        text = fields.get("text")
        region = fields.get("region")
        key = label_key(text) if isinstance(text, str) else ""
        if (not 8 <= len(key) <= 64 or key in GENERIC_LABELS
                or not isinstance(region, list) or len(region) != 4
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in region)
                or not (region[2] - region[0] >= .04 and region[3] - region[1] >= .03)):
            raise ValueError("Identificador visual da sala inválido.")
        return cls(key, tuple(region))

    def visible(self, frame, read=None):
        if frame is None:
            return False
        if read is None:
            from utils import extract_text_strings

            read = extract_text_strings
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = self.region
        words = read(frame[round(y0 * height):round(y1 * height), round(x0 * width):round(x1 * width)])
        return self.text in {label_key(" ".join(words)), *(label_key(word) for word in words)}


@dataclass(frozen=True)
class CircuitVenue:
    name: str
    package: str
    build: str
    lobby: Marker
    result: Marker | None = None

    @classmethod
    def load(cls, path, *, name=None):
        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError("O manifesto da sala de teste está ausente ou inválido.")
        venue, package, build = (data.get(key) for key in ("venue", "package", "build"))
        if (not isinstance(venue, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{3,64}", venue)
                or name and venue != name
                or not isinstance(package, str) or not re.fullmatch(r"[A-Za-z]\w*(?:\.[A-Za-z]\w*)+", package)
                or not isinstance(build, str) or not re.fullmatch(r"\d+(?:\.\d+){1,4}", build)
                or not isinstance(data.get("lobby"), dict)
                or data.get("result") is not None and not isinstance(data["result"], dict)):
            raise ValueError("O manifesto precisa identificar a sala, o aplicativo e a versão de teste.")
        return cls(venue, package, build, Marker.read(data["lobby"]),
                   Marker.read(data["result"]) if data.get("result") else None)

    def matches_app(self, controller):
        return (controller.brawl_stars_package == self.package and controller.read_game_build() == self.build
                and controller.is_brawl_stars_running())

    def verified(self, controller, *, replay=False, read=None):
        marker = self.result if replay else self.lobby
        try:
            if marker is None or not self.matches_app(controller):
                return False
            first = controller.latest()
            if not first or first.game is None or not 0 <= time.time() - first.timestamp <= 2:
                return False
            if not marker.visible(first.raw, read):
                return False
            current = controller.latest()
            if (not current or current.geometry != first.geometry or current.game is None
                    or not 0 <= time.time() - current.timestamp <= 2):
                return False
            return current.number == first.number or marker.visible(current.raw, read)
        except (OSError, RuntimeError, ValueError):
            return False
