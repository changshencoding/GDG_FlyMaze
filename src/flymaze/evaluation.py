"""Shared episode evaluation for Starter Kit Agents and PPO models."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from flymaze.env import FlyMazeEnv


class PredictAgent(Protocol):
    def predict(self, observation: NDArray[np.float32]) -> NDArray[np.float32]: ...


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    map_id: str
    seed: int
    success: bool
    success_role: str | None
    fallen: bool
    truncated: bool
    steps: int
    total_reward: float
    final_route_distance_mm: float
    wall_contact_steps: int
    scorecard: dict[str, Any] = field(default_factory=dict)


def run_episode(
    env: FlyMazeEnv,
    agent: PredictAgent,
    seed: int,
    stop_requested: Callable[[], bool] | None = None,
    *,
    progress_every: int = 0,
) -> EpisodeResult:
    reset_method = getattr(agent, "reset", None)
    if callable(reset_method):
        reset_method()
    observation, reset_info = env.reset(seed=seed)
    total_reward = 0.0
    wall_contact_steps = 0
    terminated = False
    truncated = False
    info = reset_info
    while not (terminated or truncated):
        if stop_requested is not None and stop_requested():
            break
        action = agent.predict(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        if progress_every and info["episode_steps"] % progress_every == 0:
            metrics = env.scorecard("manual_stop")["metrics"]
            print(
                f"step={metrics['steps']} xy_mm={metrics['final_xy_mm']} "
                f"progress={metrics['progress_percent']}% "
                f"wall_steps={metrics['wall_contact_steps']} "
                f"spin_s={metrics['spin']['total_seconds']} "
                f"stall_s={metrics['stall']['total_seconds']}",
                file=sys.stderr,
                flush=True,
            )
        total_reward += reward
        wall_contact_steps += int(bool(info.get("wall_contact", False)))
    return EpisodeResult(
        map_id=str(info["map_id"]),
        seed=seed,
        success=bool(info.get("success", False)),
        success_role=(None if info.get("success_role") is None else str(info["success_role"])),
        fallen=bool(info.get("fallen", False)),
        truncated=truncated,
        steps=int(info.get("episode_steps", 0)),
        total_reward=float(total_reward),
        final_route_distance_mm=float(info["route_distance_mm"]),
        wall_contact_steps=wall_contact_steps,
        scorecard=info["scorecard"] if terminated or truncated else env.scorecard("manual_stop"),
    )


def evaluate_agent(
    map_id: str,
    agent: PredictAgent,
    seeds: tuple[int, ...],
    *,
    use_map_timeout: bool = False,
    progress_every: int = 0,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, object]:
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    if not seeds:
        raise ValueError("at least one seed is required")
    env = FlyMazeEnv(map_id, use_map_timeout=use_map_timeout)
    try:
        results = []
        for seed in seeds:
            results.append(
                run_episode(env, agent, seed, stop_requested, progress_every=progress_every)
            )
            if stop_requested is not None and stop_requested():
                break
    finally:
        env.close()
    scores = [r.scorecard["total"] for r in results if r.scorecard["total"] is not None]
    return {
        "scored_episode_count": len(scores),
        "mean_score": float(np.mean(scores)) if scores else None,
        "manual_stop_count": sum(r.scorecard["outcome"] == "manual_stop" for r in results),
        "map_id": map_id,
        "seeds": list(seeds),
        "episode_count": len(results),
        "success_count": sum(result.success for result in results),
        "fallen_count": sum(result.fallen for result in results),
        "mean_steps": float(np.mean([result.steps for result in results])),
        "mean_total_reward": float(np.mean([result.total_reward for result in results])),
        "results": [asdict(result) for result in results],
    }
