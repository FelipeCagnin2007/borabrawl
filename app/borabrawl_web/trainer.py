"""Independent training service and its small local control protocol."""

import argparse
from datetime import datetime, timezone
import fcntl
import logging
import signal
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from circuit_field import active_policy
from circuit_policy import read_json, revision, save_json
from circuit_training_plan import load_plan

from .circuit_training import CircuitTraining


SERVICE = "borabrawl-training.service"
LOG = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 8


def get_round(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (path / "round.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        file = path / "round.json"
        saved = read_json(file)
        if saved is not None:
            return saved
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        saved = {"id": run_id, "created_at": time.time(), "reference": revision(active_policy(path))}
        save_json(file, saved)
        return saved


class TrainingClient:
    def __init__(self, path):
        self.path = Path(path)
        self.round = get_round(self.path)
        self._next_heartbeat = 0.0
        self._monitor = CircuitTraining(path, self.path.parent.parent / "logs/gameplay_matches.jsonl")

    def request(self, slot):
        self._monitor.request(slot)

    def checkpoint(self, **fields):
        self._monitor.checkpoint(**fields)

    def tick(self, **heartbeat):
        now = time.monotonic()
        if now >= self._next_heartbeat:
            self._next_heartbeat = now + 2
            save_json(self.path / "phone_health.json", {**heartbeat, "updated_at": time.time()})

    def command(self, action):
        if action in {"pause", "stop"}:
            save_json(self.path / "trainer_control.json", {"paused": action == "pause"})
        else:
            save_json(self.path / "trainer_control.json", {"paused": False})
        verb = "stop" if action == "stop" else "start"
        try:
            subprocess.run(["systemctl", "--user", verb, "--no-block", SERVICE], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Não foi possível controlar o serviço de treinamento.") from exc
        return self.status()

    def status(self):
        saved = read_json(self.path / "trainer_status.json", {})
        paused = read_json(self.path / "trainer_control.json", {}).get("paused") is True
        fresh = 0 <= time.time() - saved.get("updated_at", 0) < HEARTBEAT_SECONDS
        status = self._monitor.status()
        status.update(saved if fresh else {"phase": "paused" if paused else "stopped", "workers": 0})
        status["manually_paused"] = paused
        status.update(round=self.round, device_policy=revision(active_policy(self.path)))
        plan = load_plan(self.path)
        custom = read_json(self.path / "custom/training.json", {})
        results = custom.get("results", {})
        status["plan"] = plan
        status["custom"] = {
            "cycle": custom.get("cycle", 0), "focus": custom.get("focus"),
            "simulations_per_hour": custom.get("simulations_per_wall_hour"),
            "replay_observations": custom.get("replay_observations"),
            "optimizer": custom.get("optimizer"),
            "results": [{"mode": event["mode"], "brawler": brawler,
                         **results.get(f"{event['mode']}/{brawler}", {})}
                        for event in plan["events"] for brawler in event["brawlers"]],
        }
        from circuit_rules import EVENTS
        from mode_training import campaign, directory, roster

        if mode_run := campaign(self.path):
            folder = directory(self.path)
            simulation = read_json(folder / "simulation.json", {}) or {}
            device = read_json(folder / "device.json", {}) or {}
            status["all_modes"] = {**device, "id": mode_run["id"], "simulated": len(simulation.get("coverage", {})),
                                   "simulation_total": simulation.get("total") or len(EVENTS) * len(roster(self.path)), "model": simulation.get("model"),
                                   "simulation_rate": simulation.get("simulations_per_hour"),
                                   "focus": simulation.get("focus"), "simulations": simulation.get("matches", 0)}
        status["device_versions"] = sorted(path.stem for path in (self.path / "device_versions").glob("*.json")
                                           if path.stem != status["device_policy"])
        version = status.get("field_offer")
        if version:
            offer = read_json(self.path / "field_offers" / f"{version}.json", {})
            focus = offer.get("focus", {})
            checks = offer.get("confirmation", {}).get(f"{focus.get('mode')}/{focus.get('brawler')}", ())
            if checks:
                status["offer_detail"] = {"version": version, "focus": focus,
                                          "samples": sum(row["reference"]["trials"] for row in checks),
                                          "wins_before": sum(row["reference"]["wins"] for row in checks),
                                          "wins_after": sum(row["candidate"]["wins"] for row in checks)}
        checks = list((self.path / "field_checks").glob("*.json"))
        if checks:
            newest = max(checks, key=lambda path: path.stat().st_mtime)
            status["last_field_check"] = read_json(newest)
        return status

    def close(self):
        (self.path / "phone_health.json").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Treinador independente do BoraBrawl")
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    state = args.state_dir / "data/circuit"
    get_round(state)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    trainer = CircuitTraining(state, args.state_dir / "logs/gameplay_matches.jsonl", persistent=True,
                              live_root=args.state_dir.parent)
    try:
        while not stop.is_set():
            raw = read_json(state / "phone_health.json", {})
            health = raw if 0 <= time.time() - raw.get("updated_at", 0) < HEARTBEAT_SECONDS else {}
            paused = read_json(state / "trainer_control.json", {}).get("paused") is True
            trainer.tick(playing=bool(health.get("playing")),
                         fps=health.get("fps"), processed_fps=health.get("processed_fps"), p95=health.get("p95"),
                         connected=health.get("connected", True), paused=paused, phone_busy=health.get("phone_busy", False))
            status = trainer.runtime_status()
            save_json(state / "trainer_status.json", {**status, "updated_at": time.time()})
            stop.wait(2)
    finally:
        trainer.close()
        (state / "trainer_status.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
