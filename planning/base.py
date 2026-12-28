"""Shared result types, geometry, collision detection, and path metrics for 2D grid planning."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

Point2D = tuple[float, float]


class PlanResult(NamedTuple):
    """Unified output of a 2D grid path planner.

    Supports both tuple unpacking (`path, length, smoothness, elapsed_time = plan(...)`)
    and named attribute access (`result.path`, `result.length`, etc.).

    Attributes:
        path: Ordered list of `(row, col)` waypoints from `start` to `goal`. Empty if no path found.
        length: Total Euclidean length of the polyline path (`inf` if no path found).
        smoothness: Cumulative turning deflection angle in radians (`0.0` = straight line, smaller = smoother).
        elapsed_time: Wall-clock planning time in seconds.
    """

    path: list[Point2D]
    length: float
    smoothness: float
    elapsed_time: float

    def to_dict(self) -> dict[str, object]:
        """Convert result into a plain dictionary."""
        return {
            "path": list(self.path),
            "length": self.length,
            "smoothness": self.smoothness,
            "elapsed_time": self.elapsed_time,
        }


def validate_grid_and_endpoints(
    grid: np.ndarray | Sequence[Sequence[int]],
    start: Sequence[float],
    goal: Sequence[float],
) -> tuple[np.ndarray, Point2D, Point2D]:
    """Validate 2D occupancy grid and `(row, col)` start/goal coordinates.

    Grid convention:
        - 2D array of shape `(H, W)` where `0` is free space and non-zero (`1`) is an obstacle.
        - Cell `(r, c)` is centered at `(r, c)` and spans `[r - 0.5, r + 0.5] x [c - 0.5, c + 0.5]`.
    """
    arr = np.asarray(grid)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"`grid` must be a non-empty 2D array, got shape {arr.shape}.")

    occ = (arr != 0).astype(np.uint8, copy=False)
    if len(start) != 2 or len(goal) != 2:
        raise ValueError("`start` and `goal` must each be 2-element `(row, col)` coordinates.")

    s_pt: Point2D = (float(start[0]), float(start[1]))
    g_pt: Point2D = (float(goal[0]), float(goal[1]))

    if not is_point_collision_free(occ, s_pt, margin=1e-9):
        raise ValueError(f"`start` {s_pt} is out of bounds or collides with an obstacle.")
    if not is_point_collision_free(occ, g_pt, margin=1e-9):
        raise ValueError(f"`goal` {g_pt} is out of bounds or collides with an obstacle.")

    return occ, s_pt, g_pt


def is_point_collision_free(
    occ_grid: np.ndarray,
    point: Point2D,
    margin: float = 0.0,
) -> bool:
    """Check whether continuous coordinate `(row, col)` lies in bounds and outside all obstacle cells.

    Each obstacle cell `(ir, ic)` occupies `[ir - 0.5, ir + 0.5] x [ic - 0.5, ic + 0.5]`,
    inflated by `margin`.
    """
    h, w = occ_grid.shape
    r, c = point
    if not (math.isfinite(r) and math.isfinite(c)):
        return False
    if r < 0.0 or r > h - 1.0 or c < 0.0 or c > w - 1.0:
        return False

    half = 0.5 + margin
    r_min = max(0, int(math.floor(r - half)))
    r_max = min(h - 1, int(math.ceil(r + half)))
    c_min = max(0, int(math.floor(c - half)))
    c_max = min(w - 1, int(math.ceil(c + half)))

    for ir in range(r_min, r_max + 1):
        if abs(r - ir) <= half:
            for ic in range(c_min, c_max + 1):
                if occ_grid[ir, ic] != 0 and abs(c - ic) <= half:
                    return False
    return True


def is_segment_collision_free(
    occ_grid: np.ndarray,
    p1: Point2D,
    p2: Point2D,
    margin: float = 1e-4,
) -> bool:
    """Exact Liang-Barsky segment-vs-AABB collision test against all obstacle cells in `occ_grid`.

    Guarantees zero missed corner collisions without discretization tunneling.
    """
    h, w = occ_grid.shape
    r1, c1 = p1
    r2, c2 = p2

    if r1 < 0.0 or r1 > h - 1.0 or c1 < 0.0 or c1 > w - 1.0:
        return False
    if r2 < 0.0 or r2 > h - 1.0 or c2 < 0.0 or c2 > w - 1.0:
        return False

    half = 0.5 + margin
    r_min = max(0, int(math.floor(min(r1, r2) - half)))
    r_max = min(h - 1, int(math.ceil(max(r1, r2) + half)))
    c_min = max(0, int(math.floor(min(c1, c2) - half)))
    c_max = min(w - 1, int(math.ceil(max(c1, c2) + half)))

    sub = occ_grid[r_min : r_max + 1, c_min : c_max + 1]
    if not sub.any():
        return True

    dr = r2 - r1
    dc = c2 - c1
    abs_dr_small = abs(dr) < 1e-12
    abs_dc_small = abs(dc) < 1e-12
    inv_dr = 0.0 if abs_dr_small else (1.0 / dr)
    inv_dc = 0.0 if abs_dc_small else (1.0 / dc)

    for ir in range(r_min, r_max + 1):
        if abs_dr_small:
            if r1 < ir - half or r1 > ir + half:
                continue
            tr_enter, tr_exit = 0.0, 1.0
        else:
            t1 = (ir - half - r1) * inv_dr
            t2 = (ir + half - r1) * inv_dr
            tr_enter = t1 if t1 < t2 else t2
            tr_exit = t2 if t1 < t2 else t1
            if tr_enter > 1.0 or tr_exit < 0.0:
                continue

        row_occ = occ_grid[ir]
        for ic in range(c_min, c_max + 1):
            if row_occ[ic] == 0:
                continue
            if abs_dc_small:
                if c1 < ic - half or c1 > ic + half:
                    continue
                tc_enter, tc_exit = 0.0, 1.0
            else:
                t3 = (ic - half - c1) * inv_dc
                t4 = (ic + half - c1) * inv_dc
                tc_enter = t3 if t3 < t4 else t4
                tc_exit = t4 if t3 < t4 else t3

            t_en = tr_enter if tr_enter > tc_enter else tc_enter
            if t_en < 0.0:
                t_en = 0.0
            t_ex = tr_exit if tr_exit < tc_exit else tc_exit
            if t_ex > 1.0:
                t_ex = 1.0
            if t_en <= t_ex:
                return False
    return True


def is_path_collision_free(
    grid: np.ndarray | Sequence[Sequence[int]],
    path: Sequence[Point2D],
    margin: float = 0.0,
) -> bool:
    """Verify that an entire polyline path is non-empty and collision-free on `grid`."""
    if not path:
        return False
    occ = (np.asarray(grid) != 0).astype(np.uint8, copy=False)
    if len(path) == 1:
        return is_point_collision_free(occ, path[0], margin=margin)
    for i in range(len(path) - 1):
        if not is_segment_collision_free(occ, path[i], path[i + 1], margin=margin):
            return False
    return True


def compute_path_metrics(path: Sequence[Point2D]) -> tuple[float, float]:
    """Compute `(total_length, turning_angle_smoothness)` for an ordered list of 2D waypoints.

    - `total_length`: Sum of Euclidean segment lengths (`0.0` for 1-point path, `inf` for empty path).
    - `turning_angle_smoothness`: Sum of interior deflection angles in radians (`0.0` for straight line;
      smaller values indicate smoother trajectories).
    """
    if not path:
        return float("inf"), float("inf")
    if len(path) == 1:
        return 0.0, 0.0

    pts = np.asarray(path, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    total_length = float(np.sum(seg_lengths))

    # Filter out any near-zero duplicate steps before computing turning angles
    non_zero = seg_lengths > 1e-12
    valid_vecs = diffs[non_zero]
    valid_lens = seg_lengths[non_zero]

    if len(valid_vecs) <= 1:
        return total_length, 0.0

    cross = np.abs(
        valid_vecs[:-1, 0] * valid_vecs[1:, 1] - valid_vecs[:-1, 1] * valid_vecs[1:, 0]
    )
    dots = np.sum(valid_vecs[:-1] * valid_vecs[1:], axis=1)
    angles = np.arctan2(cross, dots)
    smoothness = float(np.sum(angles))
    return total_length, smoothness
