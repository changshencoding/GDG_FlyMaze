"""Match thorax samples to connected corridor centerlines and count repeated passages."""

from __future__ import annotations

from heapq import heappop, heappush
from itertools import pairwise
from math import ceil, dist, hypot, inf

from flymaze.topology import MazeTopology

Point = tuple[float, float]


class RouteTrack:
    """Measure graph travel in short undirected sections, independent of the reward route."""

    def __init__(
        self, topology: MazeTopology, start: Point, section_mm: float, margin_mm: float
    ) -> None:
        locations = {n.node_id: (n.x_mm, n.y_mm) for n in topology.nodes}
        self.graph: dict[Point, dict[Point, float]] = {}
        self.segments: list[tuple[Point, Point, list[Point]]] = []
        self.margin = margin_mm
        for edge in topology.edges:
            a, b = locations[edge.node_a], locations[edge.node_b]
            count = ceil(dist(a, b) / section_mm)
            marks = (
                [a]
                + [
                    (a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count)
                    for i in range(1, count)
                ]
                + [b]
            )
            self.segments.append((a, b, marks))
            for u, v in pairwise(marks):
                weight = dist(u, v)
                self.graph.setdefault(u, {})[v] = weight
                self.graph.setdefault(v, {})[u] = weight

        self.food = locations[topology.food.node_id]
        self.to_food, _ = self._distances(self.food)
        self.segment: int | None = None
        self.current, self.remaining = self._match(start)
        self.reference = self.remaining
        self.first_exits: dict[tuple[Point, Point], Point] = {}
        self.leaf_zone: dict[Point, Point] = {}
        for leaf, links in self.graph.items():
            if len(links) != 1 or leaf in (self.food, locations[topology.start.node_id]):
                continue
            node, previous = leaf, None
            while True:
                toward_exit = next(p for p in self.graph[node] if p != previous)
                self.first_exits[node, toward_exit] = leaf
                # Entering the terminal half-cell qualifies the first return.
                if dist(leaf, node) < 5 and len(self.graph[node]) <= 2:
                    self.leaf_zone[node] = leaf
                previous, node = node, toward_exit
                if len(self.graph[node]) != 2 or node in (
                    self.food,
                    locations[topology.start.node_id],
                ):
                    break

        self.visited_leaves: set[Point] = set()
        self.active_leaf: Point | None = None
        self.seen: set[frozenset[Point]] = set()
        self.previous_edge: tuple[Point, Point] | None = None
        self.kind = ""
        self.travel = 0.0
        self.lengths = {"necessary": 0.0, "avoidable": 0.0}
        self.counts = {"necessary": 0, "avoidable": 0}

    def _distances(
        self, source: Point, stop: Point | None = None
    ) -> tuple[dict[Point, float], dict[Point, Point]]:
        distances = {source: 0.0}
        parent: dict[Point, Point] = {}
        queue = [(0.0, source)]
        while queue:
            distance, node = heappop(queue)
            if node == stop:
                break
            if distance != distances[node]:
                continue
            for neighbor, length in self.graph[node].items():
                cost = distance + length
                if cost < distances.get(neighbor, inf):
                    distances[neighbor] = cost
                    parent[neighbor] = node
                    heappush(queue, (cost, neighbor))
        return distances, parent

    def _match(self, point: Point) -> tuple[Point, float]:
        candidates = []
        for i, (a, b, _) in enumerate(self.segments):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = hypot(dx, dy)
            along = max(
                0.0, min(length, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length)
            )
            projected = (a[0] + dx * along / length, a[1] + dy * along / length)
            lateral = dist(point, projected)
            candidates.append((lateral, i != self.segment, i, along, length))
        lateral, _, index, along, length = min(candidates)
        a, b, marks = self.segments[index]
        target = marks[round(along / length * (len(marks) - 1))]
        # A small hysteresis at section boundaries suppresses gait-induced toggling.
        if self.segment is not None and self.current in self.graph[target]:
            if dist(point, self.current) <= dist(point, target) + self.margin:
                target = self.current
        self.segment = index
        remaining = lateral + min(along + self.to_food[a], length - along + self.to_food[b])
        return target, remaining

    def update(self, point: Point) -> None:
        target, self.remaining = self._match(point)
        if target == self.current:
            return
        if target in self.graph[self.current]:
            self._cross(self.current, target)
        else:
            _, parent = self._distances(self.current, target)
            path = [target]
            while path[-1] != self.current:
                path.append(parent[path[-1]])
            for u, v in pairwise(reversed(path)):
                self._cross(u, v)
        self.current = target

    def _cross(self, u: Point, v: Point) -> None:
        edge = frozenset((u, v))
        exit_leaf = self.first_exits.get((u, v))
        arrival_leaf = self.leaf_zone.get(v)
        if arrival_leaf is not None and arrival_leaf not in self.visited_leaves:
            self.active_leaf = arrival_leaf
            self.visited_leaves.add(arrival_leaf)
        reversing = self.previous_edge == (v, u)
        if self.kind == "necessary" and exit_leaf != self.active_leaf:
            self.active_leaf = None
        kind = "new"
        length = self.graph[u][v]
        if edge in self.seen:
            kind = (
                "necessary"
                if exit_leaf is not None and exit_leaf == self.active_leaf
                else "avoidable"
            )
            self.lengths[kind] += length
            if kind != self.kind or reversing:
                self.counts[kind] += 1
        self.seen.add(edge)
        self.travel += length
        self.previous_edge = (u, v)
        self.kind = kind
