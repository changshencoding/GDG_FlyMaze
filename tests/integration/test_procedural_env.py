import numpy as np
import pytest

from flymaze.maps import MAPS
from flymaze.procedural_env import ProceduralMazeEnv


@pytest.mark.integration
def test_new_map_on_reset_and_reproducible_with_seed() -> None:
    env = ProceduralMazeEnv(seed=0)
    try:
        observation, info = env.reset(seed=11)
        assert observation.shape == (7,)
        assert env.observation_space.contains(observation)
        first = info["map_seed"]
        _, info = env.reset()
        assert info["map_seed"] != first
        _, info = env.reset(seed=11)
        assert info["map_seed"] == first
        _, reward, terminated, truncated, step_info = env.step(
            np.asarray([1.0, 0.0], dtype=np.float32)
        )
        assert np.isfinite(reward)
        assert not (terminated and truncated)
        assert step_info["map_seed"] == first
    finally:
        env.close()


@pytest.mark.integration
def test_fixed_map_seeds_keep_the_same_map(tmp_path) -> None:
    log = tmp_path / "maps.jsonl"
    env = ProceduralMazeEnv(map_seeds=[42], log_path=log, seed=0)
    try:
        ids = {env.reset()[1]["map_id"] for _ in range(3)}
        assert ids == {"custom_proc_42"}
        assert len(log.read_text().splitlines()) == 3
    finally:
        env.close()
    assert "custom_proc_42" not in MAPS


@pytest.mark.integration
def test_map_seed_option_overrides_the_choice() -> None:
    env = ProceduralMazeEnv(map_seeds=[1, 2, 3], seed=0)
    try:
        _, info = env.reset(options={"map_seed": 99})
        assert info["map_id"] == "custom_proc_99"
    finally:
        env.close()
