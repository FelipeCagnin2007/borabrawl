"""Export private or synthetic circuit episodes as a local Minari dataset."""

import argparse
import json
import os
from pathlib import Path

from circuit_campaign import SLOTS
from circuit_arena import ARENA_VERSION, simulate_match
from circuit_episodes import ACTION_SIZE, INFO_DEFAULTS, OBSERVATION_SIZE, EpisodeRecorder
from circuit_policy import DEFAULT, read_json


def export_minari(episodes, name, directory):
    os.environ["MINARI_DATASETS_PATH"] = str(directory.resolve())
    import gymnasium as gym
    import minari
    from minari.data_collector import EpisodeBuffer
    import numpy as np

    buffers = []
    for index, episode in enumerate(episodes):
        size = len(episode["observations"])
        if episode.get("schema") not in {1, 2} or size != len(episode["actions"]) + 1:
            raise ValueError("Episódio incompatível com o formato do circuito.")
        info = episode["infos"]
        if any(len(values) != size for values in info.values()):
            raise ValueError("A telemetria do episódio precisa acompanhar todas as observações.")
        # Minari writes episode options as HDF5 attributes, which cannot hold
        # nested nullable loadouts. A JSON attribute preserves the real metadata.
        options = {"metadata_json": json.dumps(episode["metadata"], ensure_ascii=False, sort_keys=True)}
        buffers.append(EpisodeBuffer(id=index, options=options, observations=np.asarray(
            episode["observations"], dtype=np.float32), actions=np.asarray(episode["actions"], dtype=np.float32),
            rewards=episode["rewards"], terminations=episode["terminations"], truncations=episode["truncations"],
            infos={key: np.asarray(info.get(key, [default] * size), dtype=np.float32)
                   for key, default in INFO_DEFAULTS.items()}))
    return minari.create_dataset_from_buffers(name, buffer=buffers,
                                              observation_space=gym.spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,)),
                                              action_space=gym.spaces.Box(-np.inf, np.inf, (ACTION_SIZE,)),
                                              description="Observações e ações do circuito tático BoraBrawl.",
                                              data_format="hdf5", algorithm_name="circuit-tactical")


def main():
    parser = argparse.ArgumentParser(description="Exporta episódios do BoraBrawl para Minari local")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--directory", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episodes", type=Path)
    source.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        episodes = []
        for index, slot in enumerate(SLOTS):
            seed = 7811 + index
            recorder = EpisodeRecorder()
            outcome = simulate_match(slot.mode, slot.brawler, DEFAULT, seed, recorder=recorder)
            episode = recorder.payload({"source": "simulation", "mode": slot.mode, "brawler": slot.brawler,
                                        "seed": seed, "arena": ARENA_VERSION},
                                       won=outcome.won, confirmed=True)
            if episode:
                episodes.append(episode)
    else:
        episodes = [read_json(path) for path in sorted(args.episodes.glob("*.json"))]
    if not episodes:
        parser.error("Nenhum episódio disponível para exportar.")
    try:
        dataset = export_minari(episodes, args.dataset, args.directory)
    except ImportError:
        parser.error("Instale as dependências opcionais de treino de linux/requirements-training.txt.")
    print(f"{dataset.total_episodes} episódios · {dataset.total_steps} decisões · {args.directory}")


if __name__ == "__main__":
    main()
