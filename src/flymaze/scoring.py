"""Single-episode evaluation, independent of PPO observations and training rewards."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import atan2, cos, degrees, dist, sin
from typing import Any

from flymaze.config import APPROVED_DECISION_INTERVAL_SECONDS as DT
from flymaze.scoring_route import Point, RouteTrack
from flymaze.topology import MazeTopology


@dataclass(frozen=True)
class ScoringRules:
    """Version 1 working thresholds. Calibrate on training-map trajectories."""

    section_mm: float = 1.0
    section_hysteresis_mm: float = 0.2
    motion_window_steps: int = 10
    confined_diameter_mm: float = 1.0
    spin_yaw_degrees: float = 150.0
    stall_yaw_degrees: float = 25.0
    wall_cost_per_step: float = 0.1
    motion_cost_per_second: float = 0.5
    grade_a: float = 90
    grade_b: float = 80
    grade_c: float = 70


RULES = ScoringRules()


class MotionEvents:
    """Classify confined motion in a trailing window; credit onset on first detection."""

    def __init__(self, xy: Point, yaw: float, rules: ScoringRules) -> None:
        self.rules = rules
        self.samples = deque([(xy, yaw)], maxlen=rules.motion_window_steps + 1)
        self.events: dict[str, list[list[int]]] = {"spin": [], "stall": []}
        self.last_end = 0
        self.last_kind: str | None = None

    def update(self, xy: Point, yaw: float, step: int) -> None:
        self.samples.append((xy, yaw))
        if len(self.samples) != self.samples.maxlen:
            return

        points, angles = zip(*self.samples, strict=True)
        xs, ys = zip(*points, strict=True)
        confined = dist((min(xs), min(ys)), (max(xs), max(ys))) <= self.rules.confined_diameter_mm
        turn = [degrees(atan2(sin(b - a), cos(b - a))) for a, b in pairwise(angles)]
        kind = None
        if confined and abs(sum(turn)) >= self.rules.spin_yaw_degrees:
            kind = "spin"
        elif confined and sum(map(abs, turn)) <= self.rules.stall_yaw_degrees:
            kind = "stall"
        if kind is None:
            self.last_kind = None
            return
        if kind == self.last_kind:
            self.events[kind][-1][1] = step
        else:
            self.events[kind].append(
                [max(self.last_end, step - self.rules.motion_window_steps), step]
            )
        self.last_end, self.last_kind = step, kind

    def summary(self, kind: str) -> dict[str, Any]:
        durations = [round((end - start) * DT, 3) for start, end in self.events[kind]]
        return {
            "count": len(durations),
            "durations_seconds": durations,
            "total_seconds": round(sum(durations), 3),
        }


class EpisodeScorer:
    def __init__(
        self, topology: MazeTopology, xy: Point, yaw: float, rules: ScoringRules = RULES
    ) -> None:
        self.rules = rules
        self.route = RouteTrack(topology, xy, rules.section_mm, rules.section_hysteresis_mm)
        self.motion = MotionEvents(xy, yaw, rules)
        self.xy = xy
        self.steps = self.wall_steps = self.wall_events = 0
        self.in_contact = False
        self.walked = 0.0

    def observe(self, xy: Point, yaw: float, wall: bool) -> None:
        self.steps += 1
        self.walked += dist(self.xy, xy)
        self.xy = xy
        self.wall_steps += int(wall)
        self.wall_events += int(wall and not self.in_contact)
        self.in_contact = wall
        self.route.update(xy)
        self.motion.update(xy, yaw, self.steps)

    def report(self, outcome: str) -> dict[str, Any]:
        if outcome not in {"success", "fallen", "manual_stop", "timeout"}:
            raise ValueError(f"unknown episode outcome {outcome}")
        route = self.route
        progress = (
            max(0.0, min(1.0, 1 - route.remaining / route.reference)) if route.reference else 1.0
        )
        achieved_mm = route.reference if outcome == "success" else route.reference * progress
        efficiency = min(1.0, achieved_mm / self.walked) if self.walked else None
        fraction = route.lengths["avoidable"] / route.travel if route.travel else 0.0
        spin, stall = self.motion.summary("spin"), self.motion.summary("stall")
        points: dict[str, float | None] = dict.fromkeys(
            ("food", "efficiency", "avoid_revisits", "wall", "motion", "fall_progress")
        )
        grade = None
        if outcome == "success":
            points.update(
                food=60.0,
                efficiency=17.5 * (efficiency if efficiency is not None else 1.0),
                avoid_revisits=17.5 * (1 - fraction),
                wall=max(0.0, 2.5 - self.rules.wall_cost_per_step * self.wall_steps),
                motion=max(
                    0.0,
                    2.5
                    - self.rules.motion_cost_per_second
                    * (spin["total_seconds"] + stall["total_seconds"]),
                ),
            )
        elif outcome == "fallen":
            points["fall_progress"] = 40.0 * progress
            grade = "F"
        points = {key: None if value is None else round(value, 2) for key, value in points.items()}
        total = (
            round(sum(v for v in points.values() if v is not None), 2)
            if outcome in {"success", "fallen"}
            else None
        )
        if outcome == "success" and total is not None:
            grade = next(
                (
                    label
                    for cutoff, label in [
                        (self.rules.grade_a, "A"),
                        (self.rules.grade_b, "B"),
                        (self.rules.grade_c, "C"),
                    ]
                    if total >= cutoff
                ),
                "D",
            )
        return {
            "version": 1,
            "outcome": outcome,
            "total": total,
            "grade": grade,
            "points": points,
            "rules": asdict(self.rules),
            "metrics": {
                "steps": self.steps,
                "elapsed_seconds": round(self.steps * DT, 3),
                "final_xy_mm": list(self.xy),
                "remaining_walkable_mm": round(route.remaining, 4),
                "progress_percent": round(progress * 100, 2),
                "reference_length_mm": round(route.reference, 4),
                "path_length_mm": round(self.walked, 4),
                "efficiency_percent": None if efficiency is None else round(efficiency * 100, 2),
                "mapped_travel_mm": round(route.travel, 4),
                "revisit_count": sum(route.counts.values()),
                "necessary_return_count": route.counts["necessary"],
                "necessary_return_mm": round(route.lengths["necessary"], 4),
                "avoidable_revisit_count": route.counts["avoidable"],
                "avoidable_revisit_mm": round(route.lengths["avoidable"], 4),
                "avoidable_revisit_percent": round(fraction * 100, 2),
                "wall_contact_events": self.wall_events,
                "wall_contact_steps": self.wall_steps,
                "spin": spin,
                "stall": stall,
            },
        }
