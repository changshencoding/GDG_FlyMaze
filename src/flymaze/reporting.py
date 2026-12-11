"""Terminal summaries and complete JSON files for evaluation and visual review."""

# Chinese labels use full-width punctuation.
# ruff: noqa: RUF001
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from flymaze.custom_map_runtime import MAP_SOURCES

OUTCOMES = {"success": "成功", "fallen": "翻覆", "manual_stop": "人工中止", "timeout": "逾時"}
MAP_NAMES = {"custom_race_a": "地圖 A", "custom_raceb": "地圖 B"}


def _episode_summary(episode: dict[str, Any], show_seed: bool) -> str:
    card = episode["scorecard"]
    metrics = card["metrics"]
    points = card["points"]
    outcome = card["outcome"]
    fallen = bool(episode.get("fallen", outcome == "fallen"))
    name = MAP_NAMES.get(episode["map_id"], episode["map_id"])
    if show_seed:
        name += f" (seed {episode['seed']})"
    result = "不計分"
    if outcome == "success":
        result = f"總分 {card['total']:g}/100（食物 {points['food']:g}/60）｜等級 {card['grade']}"
    elif outcome == "fallen":
        result = f"進度分 {card['total']:g}/40｜等級 {card['grade']}"

    efficiency = metrics["efficiency_percent"]
    efficiency_text = "尚無位移" if efficiency is None else f"{efficiency:.1f}%"
    route = (
        f"路程：走了 {metrics['path_length_mm']:.1f} mm，位置進度 "
        f"{metrics['progress_percent']:.1f}%，路程效率 {efficiency_text}"
    )
    repeats = (
        f"重走：可避免 {metrics['avoidable_revisit_count']} 次，"
        f"必要折返 {metrics['necessary_return_count']} 次"
    )
    wall = (
        f"碰牆：{metrics['wall_contact_events']} 次，"
        f"共 {metrics['wall_contact_steps']} 個決策步碰到牆"
    )

    def motion_line(label: str, event: dict[str, Any]) -> str:
        line = f"{label}：{event['count']} 次"
        if event["count"]:
            line += (
                f"，共 {event['total_seconds']:g} 秒，"
                f"最久一次 {max(event['durations_seconds']):g} 秒"
            )
        return line

    stall = motion_line("停滯", metrics["stall"])
    if outcome == "success":
        route += f"｜{points['efficiency']:g}/17.5 分"
        repeats += f"｜{points['avoid_revisits']:g}/17.5 分"
        wall += f"｜{points['wall']:g}/2.5 分"
        stall += f"｜自轉與停滯合計 {points['motion']:g}/2.5 分"

    return "\n".join(
        [
            f"{name}｜{OUTCOMES[outcome]}｜{result}｜模擬 {metrics['elapsed_seconds']:g} 秒",
            f"是否翻覆：{'是' if fallen else '否'}",
            route,
            repeats,
            wall,
            motion_line("自轉", metrics["spin"]),
            stall,
        ]
    )


def publish_episode_report(report: dict[str, Any], output: Path | None) -> None:
    """Save the original report before displaying a summary of each completed run."""
    source = MAP_SOURCES.get(report["map_id"])
    if source is not None:
        report = {**report, "map_source": source}
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = Path("artifacts/reports") / f"{report['map_id']}-{stamp}-{uuid4().hex[:12]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "report.json"
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output)
    episodes = report.get("results", [report])
    print("\n\n".join(_episode_summary(e, len(episodes) > 1) for e in episodes))
    print(f"完整 JSON：{output.resolve()}")
