# ruff: noqa: RUF001  (Chinese output uses full-width punctuation)
import json
from dataclasses import replace
from pathlib import Path

import pytest

from flymaze.custom_maps import GridMapSpec
from flymaze.procedural_maps import (
    GeneratorConfig,
    describe,
    generate_map,
    load_exclusions,
    main,
    render_ascii,
    shape_key,
)


def test_same_seed_gives_the_same_map() -> None:
    assert generate_map(123) == generate_map(123)
    assert generate_map(123) != generate_map(124)


def test_every_generated_map_passes_the_map_editor_rules() -> None:
    config = GeneratorConfig()
    for seed in range(200):
        data = generate_map(seed, config)
        spec = GridMapSpec.from_dict(data)
        info = describe(data)
        assert spec.map_id == f"custom_proc_{seed}"
        assert config.min_route_cells * 10 <= info["route_mm"] <= config.max_route_cells * 10
        assert info["turns"] >= config.min_turns
        assert data["timeout_seconds"] >= info["route_mm"] / config.mm_per_second


def test_loop_probability_controls_loops() -> None:
    never = replace(GeneratorConfig(), loop_probability=0.0)
    always = replace(GeneratorConfig(), loop_probability=1.0)
    assert all(describe(generate_map(s, never))["loops"] == 0 for s in range(50))
    assert sum(describe(generate_map(s, always))["loops"] > 0 for s in range(50)) >= 25


def test_no_dead_ends_and_no_loops_gives_a_single_corridor() -> None:
    plain = replace(GeneratorConfig(), loop_probability=0.0, max_dead_ends=0)
    for seed in range(30):
        assert describe(generate_map(seed, plain))["off_route_cells"] == 0


def test_shape_key_ignores_rotation_and_mirroring() -> None:
    cells = [[0, 0], [1, 0], [2, 0], [2, 1]]
    rotated = [[0, 2], [0, 1], [0, 0], [1, 0]]
    mirrored = [[2, 0], [1, 0], [0, 0], [0, 1]]
    key = shape_key(cells, [0, 0], [2, 1])
    assert shape_key(rotated, [0, 2], [1, 0]) == key
    assert shape_key(mirrored, [2, 0], [0, 1]) == key


def test_excluded_shapes_are_never_generated(tmp_path: Path) -> None:
    first = generate_map(7)
    (tmp_path / "held_out.json").write_text(json.dumps(first))
    exclude = load_exclusions([tmp_path])
    second = generate_map(7, exclude=exclude)
    assert shape_key(second["cells"], second["start"], second["food"]) not in exclude


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        GeneratorConfig(min_route_cells=10, max_route_cells=5)
    with pytest.raises(ValueError):
        GeneratorConfig(loop_probability=1.5)
    with pytest.raises(ValueError):
        GeneratorConfig(max_size=20)


def test_render_ascii_marks_start_and_food() -> None:
    text = render_ascii(generate_map(3))
    assert text.count("S") == 1
    assert text.count("F") == 1


def test_command_line_writes_valid_json(tmp_path: Path) -> None:
    assert main(["--seed", "5", "--count", "3", "--output", str(tmp_path)]) == 0
    files = sorted(tmp_path.glob("*.json"))
    assert [f.name for f in files] == [
        "custom_proc_5.json", "custom_proc_6.json", "custom_proc_7.json"
    ]
    for path in files:
        GridMapSpec.from_dict(json.loads(path.read_text()))


def test_batch_seed_is_deterministic_and_writes_preview(tmp_path: Path) -> None:
    assert main(["--seed", "5000", "--count", "40", "--output", str(tmp_path)]) == 0
    batch_map = json.loads((tmp_path / "custom_proc_5026.json").read_text())
    solo_map = generate_map(5026)
    assert batch_map == solo_map
    preview = (tmp_path / "PREVIEW.txt").read_text(encoding="utf-8")
    assert preview.count("custom_proc_") >= 40


def test_preview_covers_every_map_in_the_folder(tmp_path: Path) -> None:
    assert main(["--seed", "0", "--count", "2", "--output", str(tmp_path)]) == 0
    assert main(["--seed", "2", "--count", "3", "--output", str(tmp_path)]) == 0
    preview = (tmp_path / "PREVIEW.txt").read_text(encoding="utf-8")
    assert "共 5 張" in preview
    for seed in range(5):
        assert f"custom_proc_{seed} " in preview


def test_generated_maps_pass_the_map_editor_check(tmp_path: Path) -> None:
    from flymaze.custom_maps import read_grid_map

    assert main(["--seed", "100", "--count", "20", "--output", str(tmp_path)]) == 0
    for path in tmp_path.glob("*.json"):
        assert read_grid_map(path).map_id == path.stem
