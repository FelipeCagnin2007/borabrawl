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


class CircuitTraining:
    def __init__(self, path, history):
        self.path = Path(path)
        self.history = Path(history)
        self._process = None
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

    def _stop_process(self):
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            if self._phase == "throttled":
                process.send_signal(signal.SIGCONT)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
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

    def tick(self, *, playing=False, fps=None, p95=None, connected=True, complete=False):
        with self._lock:
            if self._closed:
                return
            if complete or not self._has_space():
                self._stop_process()
                self._phase = "complete" if complete else "storage"
                return
            if self._process is not None and (exit_code := self._process.poll()) is not None:
                self._process = None
                self._phase = "waiting" if exit_code in {0, -15} else "error"
                self._next_run = time.monotonic() + (18 if exit_code == 0 else 45)
            if playing:
                active = self._process is not None and self._phase == "training"
                group = self._device_samples["with_training" if active else "without_training"]
                if isinstance(fps, (int, float)) and fps > 0 and isinstance(p95, (int, float)):
                    group.append((round(fps, 1), int(p95)))
                    del group[:-120]
                low = not connected or isinstance(fps, (int, float)) and 0 < fps < 36 or isinstance(p95, (int, float)) and p95 > 300
                self._pressure = self._pressure + 1 if low else 0
            else:
                self._pressure = 0
            if self._pressure >= 3:
                self._paused_until = time.monotonic() + 12
                if self._process is not None and self._phase != "throttled":
                    self._process.send_signal(signal.SIGSTOP)
                    self._phase = "throttled"
            if self._phase == "throttled" and self._process is not None:
                if not playing or time.monotonic() >= self._paused_until:
                    self._process.send_signal(signal.SIGCONT)
                    self._phase = "training"
                return
            if self._process is not None or time.monotonic() < self._next_run:
                return
            if playing and self._pressure >= 3:
                return
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            command = [sys.executable, "-B", "-m", "tools.train_circuit", "--state-dir", str(self.path),
                       "--history", str(self.history), "--samples", "8"]
            # Reserve the fourth window for the independent experimental queue.
            if self._launches % 4 == 3:
                command.extend(("--queue", "extras"))
            try:
                self._process = subprocess.Popen(command, env=env, start_new_session=True)
            except OSError:
                self._phase = "error"
                self._next_run = time.monotonic() + 45
            else:
                self._phase = "training"
                self._launches += 1

    def status(self):
        with self._lock:
            saved = read_json(self.path / "training.json", {})
            accepted = saved.get("accepted") or {}
            extra = read_json(self.path / "extras" / "training.json", {})
            impact = {key: {"samples": len(rows), "fps": round(median(row[0] for row in rows), 1),
                            "gesture_p95": round(median(row[1] for row in rows), 1)}
                      for key, rows in self._device_samples.items() if rows}
            extra_details = {key: extra[key] for key in ("cycle", "focus", "simulations_per_hour") if key in extra}
            if extra.get("simulations_per_wall_hour") is not None:
                extra_details["simulations_per_hour"] = extra["simulations_per_wall_hour"]
            return {"phase": self._phase, "cycle": saved.get("cycle", 0), "focus": saved.get("focus"),
                    "accepted": {key: accepted[key] for key in ("scope", "parameter", "value", "changes") if key in accepted},
                    "policy": saved.get("policy"), "observed": saved.get("observed"), "results": saved.get("results", []),
                    "arena": saved.get("arena"), "self_play": bool(saved.get("self_play")),
                    "field_offer": saved.get("field_offer"), "optimizer": saved.get("optimizer"),
                    "simulations_per_hour": saved.get("simulations_per_wall_hour", saved.get("simulations_per_hour")),
                    "device_impact": impact,
                    "usb_benchmark": read_json(self.path / "usb_benchmark.json"),
                    "monitor": self._monitor.get("latest"),
                    "extras": extra_details}

    def close(self):
        with self._lock:
            self._closed = True
            self._stop_process()
