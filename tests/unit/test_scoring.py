import pytest

from flymaze.maps import TRAIN_L_LEFT
from flymaze.scoring import EpisodeScorer
from flymaze.topology import MazeEdge, MazeNode, MazeTopology, NodeKind


def test_first_dead_end_return_and_repeat_entry_are_different():
    graph = MazeTopology(
        (
            MazeNode("s", 0, 0, NodeKind.START),
            MazeNode("j", 5, 0),
            MazeNode("d", 5, 5),
            MazeNode("f", 15, 0, NodeKind.FOOD),
        ),
        (MazeEdge("s", "j"), MazeEdge("j", "d"), MazeEdge("j", "f")),
    )
    score = EpisodeScorer(graph, (0, 0), 0)
    for x, y in [(5, 0), (5, 5), (5, 0), (5, 5), (5, 0), (15, 0)]:
        score.observe((x, y), 0, False)
    card = score.report("success")
    raw = card["metrics"]
    assert raw["path_length_mm"] == 35
    assert raw["necessary_return_mm"] == 5
    assert raw["necessary_return_count"] == 1
    assert raw["avoidable_revisit_mm"] == 10
    assert raw["avoidable_revisit_count"] == 2
    assert card["total"] == round(sum(v for v in card["points"].values() if v is not None), 2)


def test_stop_fall_and_wall_events():
    score = EpisodeScorer(TRAIN_L_LEFT.topology, (0, 0), 0)
    for wall in [True, True, True, False, True, True]:
        score.observe((10, 0), 0, wall)
    raw = score.report("manual_stop")
    assert raw["grade"] is None and raw["total"] is None
    assert raw["metrics"]["wall_contact_events"] == 2
    assert raw["metrics"]["wall_contact_steps"] == 5
    fallen = score.report("fallen")
    assert fallen["total"] == pytest.approx(40 * 10 / 28, abs=0.01)
    assert fallen["points"]["efficiency"] is None
    assert fallen["grade"] == "F"


def test_motion_distinguishes_spin_from_idle_and_turning_while_walking():
    from math import pi

    score = EpisodeScorer(TRAIN_L_LEFT.topology, (0, 0), 0)
    for i in range(20):
        score.observe((0, 0), (i + 1) * pi / 4, False)
    for _ in range(24):
        score.observe((0, 0), 5 * pi, False)
    raw = score.report("manual_stop")["metrics"]
    assert raw["spin"]["count"] == raw["stall"]["count"] == 1
    assert raw["spin"]["total_seconds"] > 0
    assert raw["stall"]["total_seconds"] > 0
    assert raw["spin"]["total_seconds"] + raw["stall"]["total_seconds"] <= 4.4
    walking = EpisodeScorer(TRAIN_L_LEFT.topology, (0, 0), 0)
    for x in range(1, 11):
        walking.observe((x, 0), 0, False)
    for y in range(1, 11):
        walking.observe((10, y), pi / 2, False)
    assert walking.report("success")["metrics"]["spin"]["count"] == 0


def test_plain_walk_has_full_score_and_fallen_progress_follows_corridor():
    score = EpisodeScorer(TRAIN_L_LEFT.topology, (0, 0), 0)
    for x in range(1, 11):
        score.observe((x, 0), 0, False)
    assert score.report("fallen")["metrics"]["remaining_walkable_mm"] == 18
    for y in range(1, 19):
        score.observe((10, y), 0, False)
    card = score.report("success")
    assert card["total"] == 100
    assert card["grade"] == "A"
    assert card["metrics"]["revisit_count"] == 0
    assert score.report("timeout")["total"] is None
