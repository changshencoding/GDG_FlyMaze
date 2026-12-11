import numpy as np
import pytest

from flymaze.env import FlyMazeEnv


@pytest.mark.integration
def test_environment_reset_step_and_reuse() -> None:
    env = FlyMazeEnv("test_straight_unknown")
    try:
        observation, info = env.reset(seed=0)
        assert observation.shape == (7,)
        assert env.observation_space.contains(observation)
        assert info["map_id"] == "test_straight_unknown"
        next_observation, reward, terminated, truncated, step_info = env.step(
            np.asarray([1.0, 0.0], dtype=np.float32)
        )
        assert env.observation_space.contains(next_observation)
        assert np.isfinite(reward)
        assert not (terminated and truncated)
        assert step_info["episode_steps"] == 1
        reset_observation, _ = env.reset(seed=0)
        assert env.observation_space.contains(reset_observation)
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize("historical_timeout", [False, True, None])
def test_timeout_modes_preserve_training_default(historical_timeout: bool | None) -> None:
    from dataclasses import replace

    env = FlyMazeEnv("test_straight_unknown") if historical_timeout is None else FlyMazeEnv(
        "test_straight_unknown", use_map_timeout=historical_timeout
    )
    expected_timeout = historical_timeout is not False
    env.map_definition = replace(env.map_definition, timeout_seconds=0.1)
    try:
        env.reset(seed=0)
        _, _, terminated, truncated, info = env.step(np.asarray([1.0, 0.0], dtype=np.float32))
        assert not terminated
        assert truncated == expected_timeout
        card = info["scorecard"] if truncated else env.scorecard("manual_stop")
        assert card["outcome"] == ("timeout" if truncated else "manual_stop")
        assert card["total"] is None
        assert card["metrics"]["steps"] == 1
    finally:
        env.close()
