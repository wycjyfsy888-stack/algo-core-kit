"""2D occupancy-grid A* path planner with unified `plan(grid, start, goal, seed)` interface."""

from __future__ import annotations

import heapq
import math
import time
from typing import Sequence

import numpy as np

from .base import (
    PlanResult,
    Point2D,
    compute_path_metrics,
    is_segment_collision_free,
    validate_grid_and_endpoints,
)

_SQRT2 = math.sqrt(2.0)

_MOVES_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (1, 1, _SQRT2),
)

_MOVES_4: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
)


def _octile_heuristic(r: int, c: int, gr: int, gc: int) -> float:
    dr = abs(r - gr)
    dc = abs(c - gc)
    return (dr + dc) + (_SQRT2 - 2.0) * min(dr, dc)


def _manhattan_heuristic(r: int, c: int, gr: int, gc: int) -> float:
    return float(abs(r - gr) + abs(c - gc))


class AStarPlanner:
    """Deterministic 2D grid A* planner preventing diagonal obstacle corner-cutting."""

    def __init__(self, allow_diagonal: bool = True) -> None:
        self.allow_diagonal = allow_diagonal

    def plan(
        self,
        grid: np.ndarray | Sequence[Sequence[int]],
        start: Sequence[float],
        goal: Sequence[float],
        seed: int | None = None,
    ) -> PlanResult:
        """Plan a collision-free shortest grid path from `start` to `goal`.

        Args:
            grid: 2D occupancy array (`0` = free, non-zero = obstacle).
            start: `(row, col)` start coordinate.
            goal: `(row, col)` goal coordinate.
            seed: Accepted for unified planner signature compatibility (A* is deterministic).

        Returns:
            `PlanResult(path, length, smoothness, elapsed_time)`.
        """
        _ = seed  # Unified interface parameter; A* search order is deterministic.
        t0 = time.perf_counter()
        occ, s_pt, g_pt = validate_grid_and_endpoints(grid, start, goal)

        if math.hypot(g_pt[0] - s_pt[0], g_pt[1] - s_pt[1]) < 1e-12:
            elapsed = time.perf_counter() - t0
            return PlanResult([s_pt], 0.0, 0.0, elapsed)

        h, w = occ.shape
        sr, sc = int(round(s_pt[0])), int(round(s_pt[1]))
        gr, gc = int(round(g_pt[0])), int(round(g_pt[1]))

        if occ[sr, sc] != 0 or not is_segment_collision_free(occ, s_pt, (float(sr), float(sc)), margin=0.0):
            raise ValueError(f"`start` {s_pt} cannot connect cleanly to nearest grid cell {(sr, sc)}.")
        if occ[gr, gc] != 0 or not is_segment_collision_free(occ, (float(gr), float(gc)), g_pt, margin=0.0):
            raise ValueError(f"`goal` {g_pt} cannot connect cleanly to nearest grid cell {(gr, gc)}.")

        moves = _MOVES_8 if self.allow_diagonal else _MOVES_4
        heuristic = _octile_heuristic if self.allow_diagonal else _manhattan_heuristic

        g_score = np.full((h, w), np.inf, dtype=np.float64)
        closed = np.zeros((h, w), dtype=bool)
        parent_r = np.full((h, w), -1, dtype=np.int32)
        parent_c = np.full((h, w), -1, dtype=np.int32)

        g_score[sr, sc] = 0.0
        h0 = heuristic(sr, sc, gr, gc)
        counter = 0
        open_heap: list[tuple[float, float, int, int, int]] = [(h0, h0, counter, sr, sc)]

        found = False
        while open_heap:
            _, _, _, r, c = heapq.heappop(open_heap)
            if closed[r, c]:
                continue
            closed[r, c] = True

            if r == gr and c == gc:
                found = True
                break

            base_g = g_score[r, c]
            for dr, dc, step_cost in moves:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= h or nc < 0 or nc >= w:
                    continue
                if closed[nr, nc] or occ[nr, nc] != 0:
                    continue
                # Prevent diagonal corner-cutting adjacent to obstacle cells
                if dr != 0 and dc != 0:
                    if occ[r + dr, c] != 0 or occ[r, c + dc] != 0:
                        continue

                tentative_g = base_g + step_cost
                if tentative_g + 1e-12 < g_score[nr, nc]:
                    g_score[nr, nc] = tentative_g
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    h_val = heuristic(nr, nc, gr, gc)
                    counter += 1
                    heapq.heappush(open_heap, (tentative_g + h_val, h_val, counter, nr, nc))

        if not found:
            elapsed = time.perf_counter() - t0
            return PlanResult([], float("inf"), float("inf"), elapsed)

        grid_path: list[Point2D] = []
        cr, cc = gr, gc
        while cr != -1 and cc != -1:
            grid_path.append((float(cr), float(cc)))
            pr, pc = int(parent_r[cr, cc]), int(parent_c[cr, cc])
            cr, cc = pr, pc
        grid_path.reverse()

        # Ensure exact user start/goal coordinates at boundaries if fractional inputs were supplied
        if grid_path[0] != s_pt:
            grid_path.insert(0, s_pt)
        if grid_path[-1] != g_pt:
            grid_path.append(g_pt)

        length, smoothness = compute_path_metrics(grid_path)
        elapsed = time.perf_counter() - t0
        return PlanResult(grid_path, length, smoothness, elapsed)


def plan(
    grid: np.ndarray | Sequence[Sequence[int]],
    start: Sequence[float],
    goal: Sequence[float],
    seed: int | None = None,
    *,
    allow_diagonal: bool = True,
) -> PlanResult:
    """Functional unified entry point for 2D grid A* planning."""
    return AStarPlanner(allow_diagonal=allow_diagonal).plan(grid, start, goal, seed=seed)
