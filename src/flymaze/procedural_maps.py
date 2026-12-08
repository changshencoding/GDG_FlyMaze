"""Procedural maze generator: the same seed always gives the same map.

Maps are one-cell-wide corridors with a main route, optional dead-end branches, and an
optional loop (a detour that runs parallel to a straight stretch of the route).

Every map is checked with the map editor's own rules before it is kept (see
``_normalise``): ``GridMapSpec.from_dict`` in ``custom_maps.py`` is the same check that
``python -m flymaze.map_editor --check`` runs. A map that breaks any rule is thrown away.

Command line:
    uv run python -m flymaze.procedural_maps --seed 1 --count 5 --preview
    uv run python -m flymaze.procedural_maps --seed 1 --count 5 --output maps/preview
"""

# ruff: noqa: RUF001, RUF003  (Chinese output uses full-width punctuation)

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from flymaze.custom_maps import GridMapSpec

Cell = tuple[int, int]
Shape = frozenset[tuple[int, int, str]]
STEPS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
CELL_MM = 10


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Difficulty knobs. Lengths count corridor cells (1 cell = 10 mm)."""

    min_route_cells: int = 6  # 最短路線最少 6 格（60 mm）
    max_route_cells: int = 14  # 最多 14 格（140 mm）
    min_turns: int = 2
    max_dead_ends: int = 3
    min_dead_end_cells: int = 1
    max_dead_end_cells: int = 4
    loop_probability: float = 0.3
    max_size: int = 12  # 地圖最大 12×12（地圖編輯器的限制）
    mm_per_second: float = 7.0  # 時限 = 路線 ÷ 7 + 2 秒
    extra_seconds: float = 2.0
    max_attempts: int = 5000

    def __post_init__(self) -> None:
        if not 2 <= self.min_route_cells <= self.max_route_cells:
            raise ValueError("need 2 <= min_route_cells <= max_route_cells")
        if not 0 <= self.min_dead_end_cells <= self.max_dead_end_cells:
            raise ValueError("need 0 <= min_dead_end_cells <= max_dead_end_cells")
        if self.max_dead_ends < 0 or self.min_turns < 0:
            raise ValueError("max_dead_ends and min_turns must be >= 0")
        if not 0.0 <= self.loop_probability <= 1.0:
            raise ValueError("loop_probability must be between 0 and 1")
        if not 3 <= self.max_size <= 12:
            raise ValueError("max_size must be 3-12 (map editor limit)")
        if self.mm_per_second <= 0:
            raise ValueError("mm_per_second must be positive")


def _neighbors(cell: Cell) -> list[Cell]:
    return [(cell[0] + dx, cell[1] + dy) for dx, dy in STEPS]


def _inside(cell: Cell, size: int) -> bool:
    return 0 <= cell[0] < size and 0 <= cell[1] < size


def _touches_only(cell: Cell, allowed: set[Cell], cells: set[Cell]) -> bool:
    return all(n in allowed or n not in cells for n in _neighbors(cell))


def _grow(
    rng: random.Random, origin: Cell, first: Cell, length: int, cells: set[Cell], size: int,
    max_run: int,
) -> list[Cell] | None:
    """Add a corridor of ``length`` cells starting at ``first`` (next to ``origin``)."""

    direction = (first[0] - origin[0], first[1] - origin[1])
    current = origin
    run_left = rng.randint(1, max_run)
    added: list[Cell] = []
    while len(added) < length:
        if run_left == 0:
            back = (-direction[0], -direction[1])
            direction = rng.choice([d for d in STEPS if d not in (direction, back)])
            run_left = rng.randint(1, max_run)
        nxt = (current[0] + direction[0], current[1] + direction[1])
        if nxt in cells or not _inside(nxt, size) or not _touches_only(nxt, {current}, cells):
            return None
        cells.add(nxt)
        added.append(nxt)
        current = nxt
        run_left -= 1
    return added


def _turns(route: Sequence[Cell]) -> int:
    return sum(
        1
        for a, b, c in zip(route, route[1:], route[2:])
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1])
    )


def _add_loop(rng: random.Random, route: list[Cell], cells: set[Cell], size: int) -> bool:
    """Add a detour parallel to a straight stretch of the route (two ways to go)."""

    stretches = []
    for i in range(len(route) - 2):
        d = (route[i + 1][0] - route[i][0], route[i + 1][1] - route[i][1])
        j = i + 1
        while j + 1 < len(route) and (
            route[j + 1][0] - route[j][0], route[j + 1][1] - route[j][1]
        ) == d:
            j += 1
        if j - i >= 2:
            stretches.append((i, j, d))
    rng.shuffle(stretches)
    for i, j, d in stretches:
        for p in rng.sample([(-d[1], d[0]), (d[1], -d[0])], 2):
            a, b = route[i], route[j]
            detour = [(a[0] + p[0], a[1] + p[1])]
            detour += [(route[k][0] + 2 * p[0], route[k][1] + 2 * p[1]) for k in range(i, j + 1)]
            detour.append((b[0] + p[0], b[1] + p[1]))
            if any(c in cells or not _inside(c, size) for c in detour):
                continue
            new = set(detour)
            ends = {detour[0]: {a}, detour[-1]: {b}}
            if all(_touches_only(c, ends.get(c, set()) | new, cells) for c in detour):
                cells.update(detour)
                return True
    return False


def _attempt(rng: random.Random, config: GeneratorConfig) -> dict[str, Any] | None:
    size = config.max_size
    start = (0, rng.randint(0, size - 1))
    cells: set[Cell] = {start}
    length = rng.randint(config.min_route_cells, config.max_route_cells)
    main = _grow(rng, start, (1, start[1]), length, cells, size, 4)
    if main is None:
        return None
    route = [start, *main]
    if _turns(route) < config.min_turns:
        return None
    if rng.random() < config.loop_probability:
        _add_loop(rng, route, cells, size)
    for _ in range(rng.randint(0, config.max_dead_ends)):
        anchor = rng.choice(route[1:-1]) if len(route) > 2 else route[0]
        options = [
            n for n in _neighbors(anchor)
            if n not in cells and _inside(n, size) and _touches_only(n, {anchor}, cells)
        ]
        if not options or config.max_dead_end_cells == 0:
            continue
        trial = set(cells)
        branch_length = rng.randint(max(1, config.min_dead_end_cells), config.max_dead_end_cells)
        if _grow(rng, anchor, rng.choice(options), branch_length, trial, size, 2) is not None:
            cells = trial
    return _normalise(cells, start, route[-1], config)


def _normalise(
    cells: set[Cell], start: Cell, food: Cell, config: GeneratorConfig
) -> dict[str, Any] | None:
    min_x = min(c[0] for c in cells)
    min_y = min(c[1] for c in cells)
    shifted = sorted((x - min_x, y - min_y) for x, y in cells)
    width = max(3, max(c[0] for c in shifted) + 1)
    height = max(3, max(c[1] for c in shifted) + 1)
    if width > 12 or height > 12:
        return None
    data: dict[str, Any] = {
        "version": 1,
        "map_id": "custom_proc_pending",
        "width": width,
        "height": height,
        "cell_size_mm": float(CELL_MM),
        "start": [start[0] - min_x, start[1] - min_y],
        "food": [food[0] - min_x, food[1] - min_y],
        "cells": [list(c) for c in shifted],
        "timeout_seconds": 1.0,
    }
    # 合法性檢查：GridMapSpec.from_dict 就是地圖編輯器 `map_editor --check` 用的同一套規則
    # （custom_maps.py）。不合規則的地圖在這裡會丟出 ValueError，直接丟掉、重新產生。
    try:
        spec = GridMapSpec.from_dict(data)
    except ValueError:
        return None
    route_mm = (len(spec.shortest_path()) - 1) * CELL_MM
    timeout = math.ceil(route_mm / config.mm_per_second + config.extra_seconds)
    data["timeout_seconds"] = float(min(300, timeout))
    return data


def shape_key(cells: Iterable[Sequence[int]], start: Sequence[int], food: Sequence[int]) -> Shape:
    """Canonical shape: identical for rotated or mirrored copies of one map."""

    marks = {(int(c[0]), int(c[1])): "o" for c in cells}
    marks[(int(start[0]), int(start[1]))] = "S"
    marks[(int(food[0]), int(food[1]))] = "F"
    variants = []
    for flip in (False, True):
        for rotation in range(4):
            points = []
            for (x, y), mark in marks.items():
                if flip:
                    x = -x
                for _ in range(rotation):
                    x, y = -y, x
                points.append((x, y, mark))
            min_x = min(p[0] for p in points)
            min_y = min(p[1] for p in points)
            variants.append(frozenset((x - min_x, y - min_y, m) for x, y, m in points))
    return min(variants, key=sorted)


def load_exclusions(directories: Iterable[str | Path]) -> set[Shape]:
    """Shapes of every map JSON in the given folders (never generated)."""

    shapes: set[Shape] = set()
    for directory in directories:
        for path in sorted(Path(directory).glob("*.json")):
            raw = json.loads(path.read_text())
            shapes.add(shape_key(raw["cells"], raw["start"], raw["food"]))
    return shapes


def generate_map(
    seed: int,
    config: GeneratorConfig = GeneratorConfig(),
    exclude: set[Shape] | frozenset[Shape] = frozenset(),
) -> dict[str, Any]:
    """Return a valid map dict; the same (seed, config, exclude) always gives the same map."""

    if seed < 0:
        raise ValueError("seed must be >= 0")
    rng = random.Random(seed)
    for _ in range(config.max_attempts):
        data = _attempt(rng, config)
        if data is None or shape_key(data["cells"], data["start"], data["food"]) in exclude:
            continue
        data["map_id"] = f"custom_proc_{seed}"
        return data
    raise RuntimeError(f"no valid map for seed={seed} after {config.max_attempts} attempts")


def describe(data: dict[str, Any]) -> dict[str, int]:
    """Numbers that describe one map (used by the preview and the batch summary)."""

    spec = GridMapSpec.from_dict(data)
    route = spec.shortest_path()
    edges = sum(
        1 for x, y in spec.cells for n in ((x + 1, y), (x, y + 1)) if n in spec.cells
    )
    tips = sum(
        1 for c in spec.cells
        if c not in (spec.start, spec.food) and sum(n in spec.cells for n in _neighbors(c)) == 1
    )
    return {
        "route_mm": (len(route) - 1) * CELL_MM,
        "turns": _turns(route),
        "off_route_cells": len(spec.cells) - len(route),
        "dead_ends": tips,
        "loops": edges - len(spec.cells) + 1,
    }


ARROWS = {(1, 0): "→", (-1, 0): "←", (0, 1): "↑", (0, -1): "↓"}
LEGEND = "圖例：S 起點　F 食物　→↑←↓ 最短路線　○ 其他走廊（死路或繞路）　██ 牆"


def render_ascii(data: dict[str, Any]) -> str:
    """Draw the map: S start, F food, arrows = shortest route, ○ other corridor, ██ wall."""

    spec = GridMapSpec.from_dict(data)
    route = spec.shortest_path()
    step_of = {a: ARROWS[(b[0] - a[0], b[1] - a[1])] for a, b in pairwise(route)}
    rows = []
    for y in range(spec.height - 1, -1, -1):
        marks = []
        for x in range(spec.width):
            cell = (x, y)
            marks.append(
                "S " if cell == spec.start else "F " if cell == spec.food
                else step_of[cell] + " " if cell in step_of
                else "○ " if cell in spec.cells else "██"
            )
        rows.append(f"{y:>4}  " + " ".join(marks))
    rows.append("  y↑  " + " ".join(f"{x:<2}" for x in range(spec.width)) + " x→")
    return "\n".join(rows)


def headline(data: dict[str, Any]) -> str:
    info = describe(data)
    return (
        f"{data['map_id']}  路線 {info['route_mm']} mm｜轉彎 {info['turns']}｜"
        f"死路 {info['dead_ends']}｜環狀 {info['loops']}｜"
        f"大小 {data['width']}×{data['height']}｜時限 {data['timeout_seconds']:.0f} 秒"
    )


def summarize_batch(maps: Sequence[dict[str, Any]]) -> str:
    """Batch overview: ranges, a route-length histogram and duplicate shapes."""

    if not maps:
        return "（沒有地圖）"
    infos = [describe(m) for m in maps]

    def span(key: str) -> str:
        values = [i[key] for i in infos]
        return f"{min(values)}～{max(values)}（平均 {sum(values) / len(values):.1f}）"

    lines = [
        f"共 {len(maps)} 張地圖",
        f"  路線長度 mm：{span('route_mm')}",
        f"  轉彎數　　：{span('turns')}",
        f"  死路數　　：{span('dead_ends')}",
        f"  有環狀路線：{sum(i['loops'] > 0 for i in infos)} 張",
        "  路線長度分布（每 20 mm 一格，# 越多代表越多張）：",
    ]
    buckets: dict[int, int] = {}
    for i in infos:
        buckets[i["route_mm"] // 20 * 20] = buckets.get(i["route_mm"] // 20 * 20, 0) + 1
    for low in range(min(buckets), max(buckets) + 20, 20):
        count = buckets.get(low, 0)
        lines.append(f"    {low:>3}–{low + 19:<3} mm {'#' * count}{' ' if count else ''}{count}")
    seen: dict[Shape, str] = {}
    duplicates = []
    for m in maps:
        key = shape_key(m["cells"], m["start"], m["food"])
        if key in seen:
            duplicates.append(f"{m['map_id']} = {seen[key]}")
        else:
            seen[key] = m["map_id"]
    lines.append(
        "  轉向或鏡像後相同的地圖：沒有" if not duplicates
        else "  轉向或鏡像後相同的地圖：" + "、".join(duplicates)
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate procedural FlyMaze maps")
    parser.add_argument("--seed", type=int, default=0, help="first map seed")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", help="folder for JSON files (omit to only preview)")
    parser.add_argument("--preview", action="store_true", help="print each map as text")
    parser.add_argument("--exclude-dir", action="append", default=[],
                        help="never generate a map shaped like one in this folder")
    defaults = GeneratorConfig()
    parser.add_argument("--min-route-mm", type=int, default=defaults.min_route_cells * CELL_MM)
    parser.add_argument("--max-route-mm", type=int, default=defaults.max_route_cells * CELL_MM)
    parser.add_argument("--min-turns", type=int, default=defaults.min_turns)
    parser.add_argument("--max-dead-ends", type=int, default=defaults.max_dead_ends)
    parser.add_argument("--max-dead-end-mm", type=int,
                        default=defaults.max_dead_end_cells * CELL_MM)
    parser.add_argument("--loop-probability", type=float, default=defaults.loop_probability)
    return parser


def config_from_args(args: argparse.Namespace) -> GeneratorConfig:
    return replace(
        GeneratorConfig(),
        min_route_cells=args.min_route_mm // CELL_MM,
        max_route_cells=args.max_route_mm // CELL_MM,
        min_turns=args.min_turns,
        max_dead_ends=args.max_dead_ends,
        max_dead_end_cells=args.max_dead_end_mm // CELL_MM,
        loop_probability=args.loop_probability,
    )


def write_overview(folder: Path) -> Path:
    """Draw every map JSON in ``folder`` into ``folder/PREVIEW.txt`` (rebuilt each time)."""

    maps = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    pictures = [headline(m) + "\n" + render_ascii(m) for m in maps]
    overview = folder / "PREVIEW.txt"
    overview.write_text(
        f"{folder} 裡全部的地圖（共 {len(maps)} 張）\n{LEGEND}\n\n"
        + "\n\n".join(pictures) + "\n\n" + summarize_batch(maps) + "\n",
        encoding="utf-8",
    )
    return overview


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    exclude = load_exclusions(args.exclude_dir)
    output = Path(args.output) if args.output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    maps = []
    for seed in range(args.seed, args.seed + args.count):
        data = generate_map(seed, config, exclude)
        maps.append(data)
        if args.preview:
            print(headline(data) + "\n" + render_ascii(data) + "\n")
        else:
            print(headline(data))
        if output:
            (output / f"{data['map_id']}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(("" if args.preview else "\n") + "這次產生的地圖：" + summarize_batch(maps))
    if args.preview:
        print("\n" + LEGEND)
    if output:
        overview = write_overview(output)
        print(f"\n已存到 {output}/。資料夾裡全部地圖的圖：{overview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
