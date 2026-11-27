"""Run bounded simulator batches outside the phone and panel process."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from circuit_policy import read_json, save_json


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
        self._next_extra = False

    def request(self, slot):
        with self._lock:
            save_json(self.path / "focus.json", {"mode": slot.mode, "brawler": slot.brawler})
            self._next_run = 0.0

    def tick(self, *, playing=False, fps=None, p95=None, connected=True):
        with self._lock:
            if self._closed:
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
            if self._next_extra and not (self.path / "focus.json").is_file():
                command.extend(("--queue", "extras"))
            try:
                self._process = subprocess.Popen(command, env=env, start_new_session=True)
            except OSError:
                self._phase = "error"
                self._next_run = time.monotonic() + 45
            else:
                self._phase = "training"
                self._next_extra = not self._next_extra

    def status(self):
        with self._lock:
            saved = read_json(self.path / "training.json", {})
            accepted = saved.get("accepted") or {}
            extra = read_json(self.path / "extras" / "training.json", {})
            impact = {key: {"samples": len(rows), "fps": round(sum(row[0] for row in rows) / len(rows), 1),
                            "gesture_p95": round(sum(row[1] for row in rows) / len(rows), 1)}
                      for key, rows in self._device_samples.items() if rows}
            return {"phase": self._phase, "cycle": saved.get("cycle", 0), "focus": saved.get("focus"),
                    "accepted": {key: accepted[key] for key in ("scope", "parameter", "value") if key in accepted},
                    "policy": saved.get("policy"), "observed": saved.get("observed"), "results": saved.get("results", []),
                    "simulations_per_hour": saved.get("simulations_per_hour"), "device_impact": impact,
                    "extras": {key: extra[key] for key in ("cycle", "focus", "simulations_per_hour") if key in extra}}

    def close(self):
        with self._lock:
            self._closed = True
            process = self._process
            self._process = None
        if process is not None and process.poll() is None:
            process.terminate()
            process.send_signal(signal.SIGCONT)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
