"""Benchmark equivalent full episodes with fixed slots, seeds, and latency."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
import json
from multiprocessing import get_context
from statistics import median
from time import perf_counter

from circuit_arena import ARENA_VERSION, simulate_match
from circuit_campaign import SLOTS
from circuit_policy import DEFAULT, revision
from tools.train_circuit import simulate_batch


def direct(seeds, pool=None):
    settings = {"heldout": True, "frame_delay_ms": 125}
    return [revision(asdict(outcome)) for slot in SLOTS
            for outcome in simulate_batch(slot.mode, slot.brawler, DEFAULT, seeds, settings, pool=pool)]


def _gym_job():
    import gymnasium as gym

    class EpisodeJob(gym.Env):
        metadata = {"render_modes": []}
        action_space = gym.spaces.MultiDiscrete((len(SLOTS), 1 << 48))
        observation_space = gym.spaces.Discrete(1)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return 0, {}

        def step(self, action):
            index, seed = map(int, action)
            slot = SLOTS[index]
            result = simulate_match(slot.mode, slot.brawler, DEFAULT, seed, heldout=True, frame_delay_ms=125)
            return 0, float(result.score), False, False, {"outcome": revision(asdict(result))}

    return EpisodeJob()


def vector(seeds, workers):
    import numpy as np
    from gymnasium.vector import AsyncVectorEnv

    jobs = [(index, seed) for index in range(len(SLOTS)) for seed in seeds]
    result = []
    with closing(AsyncVectorEnv([_gym_job] * workers, context="spawn")) as arena:
        arena.reset()
        for start in range(0, len(jobs), workers):
            batch = jobs[start:start + workers]
            padded = batch + [batch[-1]] * (workers - len(batch))
            _, _, _, _, info = arena.step(np.asarray(padded, dtype=np.int64))
            result.extend(str(item) for item in info["outcome"][:len(batch)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8, choices=range(4, 33))
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--vector", action="store_true")
    args = parser.parse_args()
    seeds = range(20_301_009, 20_301_009 + args.seeds)
    variants = {"serial": direct}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        variants["pool"] = lambda items: direct(items, pool)
        if args.vector:
            variants["gymnasium"] = lambda items: vector(items, args.workers)
        expected = None
        results = {}
        for name, run in variants.items():
            durations = []
            for _ in range(args.repeats):
                started = perf_counter()
                outcomes = run(seeds)
                durations.append(perf_counter() - started)
                if expected is None:
                    expected = outcomes
                if outcomes != expected:
                    raise RuntimeError(f"Resultados diferem no modo {name}.")
            results[name] = {"episodes": len(expected), "median_seconds": round(median(durations), 3),
                             "episodes_per_hour": round(len(expected) * 3600 / median(durations))}
    print(json.dumps({"arena": ARENA_VERSION, "workers": args.workers, "seeds": list(seeds),
                      "outcomes": revision(expected), "results": results}, indent=2))


if __name__ == "__main__":
    main()
