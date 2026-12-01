"""Gymnasium environment that switches to a procedural map on reset.

    map_seeds=None        -> a brand-new map every episode
    map_seeds=[42]        -> always map 42 (optimise one map)
    map_seeds=[3, 17, 42] -> pick one of these maps each episode

Rebuilding the simulation for a new map takes about 0.4 s; staying on the same map
reuses it. ``info["map_seed"]`` and ``info["map_id"]`` tell which map was used, and
``python -m flymaze.procedural_maps --seed N --output DIR`` exports it as JSON.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.utils import seeding
from numpy.typing import NDArray

from flymaze.custom_map_runtime import make_map_definition
from flymaze.custom_maps import GridMapSpec
from flymaze.env import FlyMazeEnv
from flymaze.maps import MAPS
from flymaze.procedural_maps import GeneratorConfig, Shape, generate_map, load_exclusions

SEED_LIMIT = 2**31 - 1


class ProceduralMazeEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """FlyMazeEnv on a procedural map that can change on every reset."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        map_seeds: Sequence[int] | None = None,
        exclude_dirs: Sequence[str | Path] = (),
        log_path: str | Path | None = None,
        seed: int | None = None,
        **env_kwargs: Any,
    ) -> None:
        super().__init__()
        if map_seeds is not None and len(map_seeds) == 0:
            raise ValueError("map_seeds must be None or a non-empty list")
        self.config = config or GeneratorConfig()
        self.map_seeds = None if map_seeds is None else [int(s) for s in map_seeds]
        self._exclude: set[Shape] = load_exclusions(exclude_dirs)
        self._log_path = Path(log_path) if log_path else None
        self._env_kwargs = env_kwargs
        self._env: FlyMazeEnv | None = None
        self._map_seed: int | None = None
        self._map_id: str | None = None
        self._episode = 0
        self.np_random, _ = seeding.np_random(seed)
        self._switch_map(self._next_map_seed())
        assert self._env is not None
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    @property
    def map_seed(self) -> int | None:
        return self._map_seed

    @property
    def map_id(self) -> str | None:
        return self._map_id

    def set_config(self, config: GeneratorConfig) -> None:
        """Change difficulty from the next new map on (curriculum learning)."""

        self.config = config

    def _next_map_seed(self) -> int:
        if self.map_seeds is not None:
            return int(self.np_random.choice(self.map_seeds))
        return int(self.np_random.integers(0, SEED_LIMIT))

    def _switch_map(self, map_seed: int) -> None:
        if map_seed == self._map_seed and self._env is not None:
            return
        data = generate_map(map_seed, self.config, self._exclude)
        spec = GridMapSpec.from_dict(data)
        if self._env is not None:
            self._env.close()
        if self._map_id is not None and self._map_id != spec.map_id:
            MAPS.pop(self._map_id, None)
        MAPS[spec.map_id] = make_map_definition(spec)
        self._env = FlyMazeEnv(spec.map_id, **self._env_kwargs)
        self._map_seed = map_seed
        self._map_id = spec.map_id

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        if seed is not None:
            self.np_random, _ = seeding.np_random(seed)
        options = options or {}
        map_seed = options.get("map_seed")
        self._switch_map(int(map_seed) if map_seed is not None else self._next_map_seed())
        assert self._env is not None
        episode_seed = int(self.np_random.integers(0, SEED_LIMIT))
        observation, info = self._env.reset(seed=episode_seed)
        info = {**info, "map_seed": self._map_seed, "map_id": self._map_id}
        self._episode += 1
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a") as log:
                record = {
                    "episode": self._episode,
                    "map_seed": self._map_seed,
                    "episode_seed": episode_seed,
                    "config": asdict(self.config),
                }
                log.write(json.dumps(record) + "\n")
        return observation, info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        assert self._env is not None
        observation, reward, terminated, truncated, info = self._env.step(action)
        info = {**info, "map_seed": self._map_seed, "map_id": self._map_id}
        return observation, float(reward), terminated, truncated, info

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        if self._map_id is not None:
            MAPS.pop(self._map_id, None)
            self._map_id = None
            self._map_seed = None
