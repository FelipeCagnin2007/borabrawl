"""Run bounded simulator batches outside the phone and panel process."""

import os
from pathlib import Path
import shutil
import signal
from statistics import median
import subprocess
import sys
import threading
import time

from circuit_policy import read_json, save_json


GIB = 1024 ** 3
DEVICE_METRICS = ("fps", "processed_fps", "gesture_p95")


def _metric_medians(samples, minimum=1):
    result = {}
    for metric in DEVICE_METRICS:
        values = [row[metric] for row in samples if metric in row]
        if len(values) >= minimum:
            result[metric] = round(median(values), 1)
    return result


class CircuitTraining:
    def __init__(self, path, history, *, persistent=False, live_root=None):
        self.path = Path(path)
        self.history = Path(history)
        self._process = None
        self._persistent = persistent
        self._workers = 0
        self._lock = threading.Lock()
        self._next_run = 0.0
        self._phase = "waiting"
        self._closed = False
        self._paused_until = 0.0
        self._device_samples = {"with_training": [], "without_training": []}
        self._pressure = 0
        self._launches = 0
        self._disk_check_at = 0.0
        self._enough_disk = True
        self._monitor = read_json(self.path / "monitor.json", {})
        self._next_review_at = 0.0
        self._complete = (self.path / "certification.json").is_file()
        self._permit = None
        if live_root is not None:
            from .live_training import TrainingPermit

            self._permit = TrainingPermit(live_root)

    def _has_space(self):
        now = time.monotonic()
        if now >= self._disk_check_at:
            target = self.path.resolve()
            root = next(path for path in (target, *target.parents) if path.exists())
            self._enough_disk = shutil.disk_usage(root).free >= 5 * GIB
            if self._enough_disk:
                usage = 0
                for directory in (self.path, self.history.parent / "gameplay_replays"):
                    for path in directory.rglob("*"):
                        try:
                            if path.is_file():
                                usage += path.stat().st_size
                        except FileNotFoundError:
                            continue
                self._enough_disk = usage < 2 * GIB
            self._disk_check_at = now + 30
        return self._enough_disk

    def _signal(self, process, sig):
        try:
            if self._persistent:
                os.killpg(process.pid, sig)
            else:
                process.send_signal(sig)
        except ProcessLookupError:
            pass

    def _stop_process(self):
        process, self._process = self._process, None
        self._workers = 0
        if process is not None and process.poll() is None:
            self._signal(process, signal.SIGKILL if self._phase == "paused-live" else signal.SIGTERM)
            if self._phase in {"paused", "throttled"}:
                self._signal(process, signal.SIGCONT)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._signal(process, signal.SIGKILL)
                process.wait()

    def request(self, slot):
        with self._lock:
            save_json(self.path / "focus.json", {"mode": slot.mode, "brawler": slot.brawler})
            self._next_run = 0.0

    def checkpoint(self, *, phone, battery, phase, validation, venue, last_match, note):
        with self._lock:
            counters = {key: validation.get(key, 0) for key in ("done", "total")}
            key = {"phone": phone, "phase": phase, "last_match": last_match, "venue_ready": venue, **counters}
            now = time.time()
            previous = self._monitor.get("latest", {})
            changed = any(previous.get(field) != value for field, value in key.items())
            if not changed and now < self._next_review_at:
                return
            latest = {**key, "at": now, "battery": battery, "note": note}
            events = self._monitor.get("events", [])
            if changed:
                events = [*events[-199:], latest]
            self._monitor = {"latest": latest, "events": events}
            self._next_review_at = now + 1800
            save_json(self.path / "monitor.json", self._monitor)
            if phase == "complete" and not self._complete:
                from circuit_field import active_policy
                from circuit_policy import revision

                checks = [read_json(path) for path in sorted((self.path / "field_checks").glob("*.json"))]
                saved = read_json(self.path / "training.json", {})
                report = {"at": now, "validation": validation, "device_policy": revision(active_policy(self.path)),
                          "training": {name: saved.get(name) for name in ("arena", "cycle", "policy", "results")},
                          "field_checks": checks, "usb_benchmark": read_json(self.path / "usb_benchmark.json")}
                save_json(self.path / "certification.json", report)
                self._complete = True
            elif phase != "complete":
                self._complete = False

    def tick(self, *, playing=False, fps=None, processed_fps=None, p95=None, connected=True, complete=False,
             paused=False, phone_busy=False):
        with self._lock:
            if self._closed:
                return
            if self._permit is not None and not self._permit.acquire():
                self._pause_for_live()
                return
            if self._phase == "paused-live":
                self._phase = "paused" if self._process is not None or paused else "waiting"
            if complete or not self._has_space():
                self._stop_process()
                self._phase = "complete" if complete else "storage"
                return
            sample = {name: value for name, value in zip(DEVICE_METRICS, (fps, processed_fps, p95))
                      if type(value) in (int, float) and value > 0}
            if playing and sample:
                active = self._process is not None and self._phase == "training" and not paused
                group = self._device_samples["with_training" if active else "without_training"]
                group.append(sample)
                del group[:-120]
            if paused:
                if self._process is not None and self._phase not in {"paused", "throttled"}:
                    self._signal(self._process, signal.SIGSTOP)
                self._phase = "paused"
                return
            if self._phase == "paused" and self._process is not None:
                self._signal(self._process, signal.SIGCONT)
                self._phase = "training"
            if self._process is not None and (exit_code := self._process.poll()) is not None:
                self._process = None
                self._workers = 0
                self._phase = "waiting" if exit_code in {0, -15} else "error"
                self._next_run = time.monotonic() + (18 if exit_code == 0 else 45)
            if playing:
                active = self._process is not None and self._phase == "training"
                low = not connected or isinstance(fps, (int, float)) and 0 < fps < 36 or isinstance(p95, (int, float)) and p95 > 300
                baseline = _metric_medians(self._device_samples["without_training"], minimum=15) if active else {}
                low |= "fps" in sample and "fps" in baseline and fps < .95 * baseline["fps"]
                low |= ("processed_fps" in sample and "processed_fps" in baseline
                        and processed_fps < .85 * baseline["processed_fps"])
                low |= "gesture_p95" in sample and "gesture_p95" in baseline and p95 > 1.10 * baseline["gesture_p95"]
                self._pressure = self._pressure + 1 if low else 0
            else:
                self._pressure = 0
            if self._pressure >= 3:
                self._paused_until = time.monotonic() + 12
                if self._process is not None and self._phase != "throttled":
                    self._signal(self._process, signal.SIGSTOP)
                    self._phase = "throttled"
            if self._phase == "throttled" and self._process is not None:
                if not playing or time.monotonic() >= self._paused_until:
                    self._signal(self._process, signal.SIGCONT)
                    self._phase = "training"
                return
            workers = 1
            if self._persistent:
                benchmark = read_json(self.path / "worker_limits.json", {})
                cap = 1 if playing or phone_busy else 3
                limit = benchmark.get("playing" if playing else "idle", 1)
                if type(limit) is int:
                    workers = max(1, min(cap, limit))
                if self._process is not None and self._workers != workers:
                    self._stop_process()
            if self._process is not None or time.monotonic() < self._next_run:
                return
            if playing and self._pressure >= 3:
                return
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            command = [sys.executable, "-B", "-m", "tools.train_circuit", "--state-dir", str(self.path),
                       "--history", str(self.history), "--samples", "8"]
            # Reserve the fourth window for the independent experimental queue.
            if self._persistent:
                command.extend(("--cycles", "0", "--queue", "mixed", "--workers", str(workers)))
            elif self._launches % 4 == 3:
                command.extend(("--queue", "extras"))
            try:
                self._process = subprocess.Popen(command, env=env, start_new_session=True)
            except OSError:
                self._phase = "error"
                self._next_run = time.monotonic() + 45
            else:
                self._phase = "training"
                self._launches += 1
                self._workers = workers

    def _pause_for_live(self):
        from .live_training import group_stopped

        process = self._process
        if process is not None:
            self._signal(process, signal.SIGSTOP)
            if not group_stopped(process.pid):
                return
        self._phase = "paused-live"
        self._permit.release()

    def _runtime_status(self):
        impact = {key: {"samples": len(rows), **_metric_medians(rows)}
                  for key, rows in self._device_samples.items() if rows}
        return {"phase": self._phase, "workers": self._workers if self._phase == "training" else 0,
                "device_impact": impact}

    def runtime_status(self):
        with self._lock:
            return self._runtime_status()

    def status(self):
        with self._lock:
            saved = read_json(self.path / "training.json", {})
            accepted = saved.get("accepted") or {}
            extra = read_json(self.path / "extras" / "training.json", {})
            extra_details = {key: extra[key] for key in ("cycle", "focus", "simulations_per_hour") if key in extra}
            if extra.get("simulations_per_wall_hour") is not None:
                extra_details["simulations_per_hour"] = extra["simulations_per_wall_hour"]
            return {**self._runtime_status(), "cycle": saved.get("cycle", 0), "focus": saved.get("focus"),
                    "accepted": {key: accepted[key] for key in ("scope", "parameter", "value", "changes") if key in accepted},
                    "policy": saved.get("policy"), "observed": saved.get("observed"), "results": saved.get("results", []),
                    "replay_observations": saved.get("replay_observations"),
                    "arena": saved.get("arena"), "self_play": bool(saved.get("self_play")),
                    "field_offer": saved.get("field_offer"), "optimizer": saved.get("optimizer"),
                    "simulations_per_hour": saved.get("simulations_per_wall_hour", saved.get("simulations_per_hour")),
                    "usb_benchmark": read_json(self.path / "usb_benchmark.json"),
                    "monitor": self._monitor.get("latest"),
                    "extras": extra_details}

    def close(self):
        with self._lock:
            self._closed = True
            self._stop_process()
            if self._permit is not None:
                self._permit.release()
