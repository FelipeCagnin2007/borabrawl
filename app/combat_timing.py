"""Host-side timings and independently observed ammo changes for Android combat."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import ceil
from statistics import median
import time


def quantiles(values):
    samples = sorted(values)
    return {"samples": len(samples), "p50": round(median(samples), 1),
            "p95": round(samples[ceil(len(samples) * .95) - 1], 1)} if samples else None


@dataclass(frozen=True)
class DecisionTiming:
    frame_id: int
    ready_ns: int
    decision_ns: int
    ammo: tuple | None


class CombatTiming:
    def __init__(self):
        self.stages = defaultdict(lambda: deque(maxlen=1200))
        self.gestures = defaultdict(lambda: defaultdict(lambda: deque(maxlen=512)))
        self.pending_ammo = None
        self.frame_id = 0
        self.started_ns = 0

    @staticmethod
    def _measure(samples, name, start, end):
        if start and end >= start:
            samples[name].append((end - start) / 1_000_000)

    def frame(self, frame, *, now_ns=None):
        ready = getattr(frame, "ready_ns", 0)
        if not ready or frame.number == self.frame_id:
            return
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        self.frame_id, self.started_ns = frame.number, now_ns
        self._measure(self.stages, "ready_to_inference_ms", ready, now_ns)
        video = getattr(frame, "video_timing", None)
        if video is not None:
            self.stages["relative_video_backlog_ms"].append(video.backlog_ms)
            self._measure(self.stages, "receive_to_decode_ms", video.received_ns, video.decoded_ns)
            self._measure(self.stages, "normalize_ms", video.decoded_ns, ready)

    def inference_done(self, frame, *, now_ns=None):
        if getattr(frame, "ready_ns", 0) and frame.number == self.frame_id:
            now_ns = time.monotonic_ns() if now_ns is None else now_ns
            self._measure(self.stages, "detectors_ms", self.started_ns, now_ns)

    def decision(self, frame, ammo, *, now_ns=None):
        ready = getattr(frame, "ready_ns", 0)
        if not ready:
            return None
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        self._measure(self.stages, "ready_to_decision_ms", ready, now_ns)
        return DecisionTiming(frame.number, ready, now_ns, ammo)

    def released(self, decision, kind, down_ns, up_ns, *, spend_ammo=False, aim_ready_ns=None):
        if decision is None or up_ns < decision.decision_ns:
            return
        samples = self.gestures[kind]
        self._measure(samples, "ready_to_release_ms", decision.ready_ns, up_ns)
        self._measure(samples, "decision_to_down_ms", decision.decision_ns, down_ns)
        self._measure(samples, "down_to_release_ms", down_ns, up_ns)
        self._measure(samples, "last_aim_to_release_ms", aim_ready_ns or decision.ready_ns, up_ns)
        if spend_ammo:
            # Only associate an HUD change while there is a single plausible release.
            if self.pending_ammo is not None or decision.ammo is None:
                self.pending_ammo = None
            else:
                self.pending_ammo = kind, up_ns, decision.ammo

    def observe_ammo(self, frame, ammo):
        if self.pending_ammo is None:
            return
        kind, released, before = self.pending_ammo
        ready = getattr(frame, "ready_ns", 0)
        if ready > released + 550_000_000:
            self.pending_ammo = None
        elif ready > released and ammo is not None and ammo[1] < before[0]:
            self._measure(self.gestures[kind], "release_to_ammo_change_ms", released, ready)
            self.pending_ammo = None

    def summary(self):
        return {"stages": {key: quantiles(values) for key, values in self.stages.items()},
                "gestures": {kind: {key: quantiles(values) for key, values in stages.items()}
                             for kind, stages in self.gestures.items()}}
