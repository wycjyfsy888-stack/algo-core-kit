"""2D occupancy-grid Informed RRT* path planner with unified `plan(grid, start, goal, seed)` interface."""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from .base import (
    PlanResult,
    Point2D,
    compute_path_metrics,
    is_point_collision_free,
    is_segment_collision_free,
    validate_grid_and_endpoints,
)


def _shortcut_path(
    occ_grid: np.ndarray,
    path: list[Point2D],
    margin: float,
) -> list[Point2D]:
    """Deterministic line-of-sight pruning to remove redundant RRT zig-zag vertices."""
    if len(path) <= 2:
        return list(path)

    pruned: list[Point2D] = [path[0]]
    idx = 0
    n = len(path)
    while idx < n - 1:
        next_idx = idx + 1
        # Test farthest reachable vertex directly visible without collision
        for cand in range(n - 1, idx + 1, -1):
            if is_segment_collision_free(occ_grid, path[idx], path[cand], margin=margin):
                next_idx = cand
                break
        pruned.append(path[next_idx])
        idx = next_idx
    return pruned


class RRTStarPlanner:
    """Asymptotically optimal 2D grid RRT* planner with free-space and informed ellipsoidal sampling."""

    def __init__(
        self,
        max_iter: int = 2500,
        step_size: float = 2.0,
        goal_sample_rate: float = 0.10,
        rewire_radius: float | None = None,
        safety_margin: float = 0.02,
        smooth_path: bool = True,
    ) -> None:
        if max_iter < 10:
            raise ValueError("`max_iter` must be at least 10.")
        if step_size <= 0.0:
            raise ValueError("`step_size` must be positive.")
        if not (0.0 <= goal_sample_rate <= 1.0):
            raise ValueError("`goal_sample_rate` must lie in [0, 1].")
        self.max_iter = max_iter
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.rewire_radius = rewire_radius
        self.safety_margin = safety_margin
        self.smooth_path = smooth_path

    def _sample_point(
        self,
        rng: np.random.Generator,
        free_cells: np.ndarray,
        h: int,
        w: int,
        s_arr: np.ndarray,
        g_arr: np.ndarray,
        c_min: float,
        ellipse_center: np.ndarray,
        ellipse_rot: np.ndarray,
        c_best: float,
    ) -> np.ndarray:
        if rng.random() < self.goal_sample_rate:
            return g_arr.copy()

        # Informed RRT* ellipsoidal sampling once an initial solution exists
        if math.isfinite(c_best) and c_best > c_min + 1e-9 and rng.random() < 0.50:
            r1 = 0.5 * c_best
            r2 = 0.5 * math.sqrt(max(c_best * c_best - c_min * c_min, 0.0))
            angle = rng.uniform(0.0, 2.0 * math.pi)
            radius = math.sqrt(rng.random())
            unit_ball = np.array([radius * math.cos(angle) * r1, radius * math.sin(angle) * r2])
            cand = ellipse_center + ellipse_rot @ unit_ball
            if 0.0 <= cand[0] <= h - 1.0 and 0.0 <= cand[1] <= w - 1.0:
                return cand

        # Uniform continuous sampling over free cells
        cell_idx = int(rng.integers(0, len(free_cells)))
        base = free_cells[cell_idx]
        jitter = rng.uniform(-0.48, 0.48, size=2)
        sample = base + jitter
        sample[0] = np.clip(sample[0], 0.0, float(h - 1))
        sample[1] = np.clip(sample[1], 0.0, float(w - 1))
        return sample

    def plan(
        self,
        grid: np.ndarray | Sequence[Sequence[int]],
        start: Sequence[float],
        goal: Sequence[float],
        seed: int | None = None,
    ) -> PlanResult:
        """Plan a collision-free continuous path on a 2D occupancy grid using RRT*.

        Args:
            grid: 2D occupancy array (`0` = free, non-zero = obstacle).
            start: `(row, col)` start coordinate.
            goal: `(row, col)` goal coordinate.
            seed: Optional integer seed for exact reproducibility.

        Returns:
            `PlanResult(path, length, smoothness, elapsed_time)`.
        """
        t0 = time.perf_counter()
        occ, s_pt, g_pt = validate_grid_and_endpoints(grid, start, goal)

        c_min = math.hypot(g_pt[0] - s_pt[0], g_pt[1] - s_pt[1])
        if c_min < 1e-12:
            elapsed = time.perf_counter() - t0
            return PlanResult([s_pt], 0.0, 0.0, elapsed)

        # Adapt effective collision margin if start or goal starts exactly on a narrow corridor boundary
        eff_margin = self.safety_margin
        if not (
            is_point_collision_free(occ, s_pt, margin=eff_margin)
            and is_point_collision_free(occ, g_pt, margin=eff_margin)
        ):
            eff_margin = 1e-4

        rng = np.random.default_rng(seed)
        h, w = occ.shape
        free_cells = np.argwhere(occ == 0).astype(np.float64)

        s_arr = np.array(s_pt, dtype=np.float64)
        g_arr = np.array(g_pt, dtype=np.float64)

        # Precompute Informed RRT* ellipse frame
        ellipse_center = 0.5 * (s_arr + g_arr)
        dir_vec = (g_arr - s_arr) / c_min
        ellipse_rot = np.array([[dir_vec[0], -dir_vec[1]], [dir_vec[1], dir_vec[0]]], dtype=np.float64)

        max_nodes = self.max_iter * 3 + 4
        coords = np.empty((max_nodes, 2), dtype=np.float64)
        parents = np.full(max_nodes, -1, dtype=np.int32)
        costs = np.zeros(max_nodes, dtype=np.float64)
        children: list[list[int]] = [[] for _ in range(max_nodes)]

        coords[0] = s_arr
        n_nodes = 1

        # Map tree node index -> direct collision-free Euclidean distance to goal
        goal_connectors: dict[int, float] = {}
        goal_connect_radius = max(self.step_size * 1.5, 2.5)
        if c_min <= goal_connect_radius and is_segment_collision_free(occ, s_pt, g_pt, margin=eff_margin):
            goal_connectors[0] = c_min

        free_area = float(max(len(free_cells), 1))
        gamma_rrt = 2.5 * math.sqrt(free_area)
        r_cap = self.rewire_radius if self.rewire_radius is not None else max(self.step_size * 2.5, 3.5)
        fallback_ranks = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

        def current_best_goal() -> tuple[int, float]:
            best_idx = -1
            best_c = float("inf")
            for idx, d_goal in goal_connectors.items():
                total = float(costs[idx]) + d_goal
                if total < best_c:
                    best_c = total
                    best_idx = idx
            return best_idx, best_c

        def steer_towards(src_arr: np.ndarray, target_arr: np.ndarray) -> tuple[np.ndarray, Point2D, float] | None:
            vec = target_arr - src_arr
            dist = math.hypot(float(vec[0]), float(vec[1]))
            if dist < 1e-9:
                return None
            if dist > self.step_size:
                nxt_arr = src_arr + vec * (self.step_size / dist)
            else:
                nxt_arr = target_arr
            nxt_pt: Point2D = (float(nxt_arr[0]), float(nxt_arr[1]))
            if not is_point_collision_free(occ, nxt_pt, margin=eff_margin):
                return None
            src_pt: Point2D = (float(src_arr[0]), float(src_arr[1]))
            if not is_segment_collision_free(occ, src_pt, nxt_pt, margin=eff_margin):
                return None
            return nxt_arr, nxt_pt, dist

        for _ in range(self.max_iter):
            if n_nodes >= max_nodes - 3:
                break

            _, c_best = current_best_goal()
            sample = self._sample_point(
                rng,
                free_cells,
                h,
                w,
                s_arr,
                g_arr,
                c_min,
                ellipse_center,
                ellipse_rot,
                c_best,
            )

            diffs = coords[:n_nodes] - sample
            dists_sq = diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1]
            nearest_idx = int(np.argmin(dists_sq))
            steered = steer_towards(coords[nearest_idx], sample)

            # Escape across-wall Voronoi traps during initial exploration by probing strided neighbor ranks
            if steered is None and not goal_connectors and n_nodes > 1:
                sorted_nodes = np.argsort(dists_sq)
                for rank in fallback_ranks:
                    if rank >= n_nodes:
                        break
                    cand_idx = int(sorted_nodes[rank])
                    steered = steer_towards(coords[cand_idx], sample)
                    if steered is not None:
                        nearest_idx = cand_idx
                        break

            if steered is None:
                continue

            # Allow up to 3 consecutive steps in open corridors before initial solution, 1 step during refinement
            max_chain = 3 if not goal_connectors else 1
            active_from_idx = nearest_idx
            for chain_step in range(max_chain):
                if chain_step > 0:
                    if n_nodes >= max_nodes - 1:
                        break
                    steered = steer_towards(coords[active_from_idx], sample)
                    if steered is None:
                        break

                new_arr, new_pt, rem_dist = steered

                if self.rewire_radius is not None:
                    rad = self.rewire_radius
                else:
                    rad = min(
                        r_cap,
                        max(self.step_size * 1.25, gamma_rrt * math.sqrt(math.log(n_nodes + 1) / (n_nodes + 1))),
                    )

                ndiffs = coords[:n_nodes] - new_arr
                ndists_sq = ndiffs[:, 0] * ndiffs[:, 0] + ndiffs[:, 1] * ndiffs[:, 1]
                near_indices = np.flatnonzero(ndists_sq <= rad * rad)
                if len(near_indices) == 0:
                    src_pt_cur = coords[active_from_idx]
                    near_indices = np.array([active_from_idx], dtype=np.intp)
                    near_dists = np.array([math.hypot(new_pt[0] - src_pt_cur[0], new_pt[1] - src_pt_cur[1])])
                else:
                    near_dists = np.sqrt(ndists_sq[near_indices])

                cand_costs = costs[near_indices] + near_dists
                order = np.argsort(cand_costs)

                chosen_parent = -1
                chosen_cost = float("inf")
                for pos in order:
                    nbr_idx = int(near_indices[pos])
                    if near_dists[pos] < 1e-6:
                        chosen_parent = -2
                        break
                    nbr_pt: Point2D = (float(coords[nbr_idx, 0]), float(coords[nbr_idx, 1]))
                    if is_segment_collision_free(occ, nbr_pt, new_pt, margin=eff_margin):
                        chosen_parent = nbr_idx
                        chosen_cost = float(cand_costs[pos])
                        break

                if chosen_parent < 0:
                    break

                new_idx = n_nodes
                coords[new_idx] = new_arr
                parents[new_idx] = chosen_parent
                costs[new_idx] = chosen_cost
                children[chosen_parent].append(new_idx)
                n_nodes += 1
                active_from_idx = new_idx

                # Rewire existing neighbors if routing through `new_idx` strictly lowers their cost
                for pos in range(len(near_indices)):
                    nbr_idx = int(near_indices[pos])
                    if nbr_idx == chosen_parent:
                        continue
                    edge_len = float(near_dists[pos])
                    potential_cost = chosen_cost + edge_len
                    if potential_cost + 1e-9 < costs[nbr_idx]:
                        nbr_pt = (float(coords[nbr_idx, 0]), float(coords[nbr_idx, 1]))
                        if is_segment_collision_free(occ, new_pt, nbr_pt, margin=eff_margin):
                            old_parent = int(parents[nbr_idx])
                            if old_parent >= 0:
                                children[old_parent].remove(nbr_idx)
                            parents[nbr_idx] = new_idx
                            children[new_idx].append(nbr_idx)
                            delta = float(costs[nbr_idx]) - potential_cost

                            stack = [nbr_idx]
                            while stack:
                                curr = stack.pop()
                                costs[curr] -= delta
                                stack.extend(children[curr])

                d_goal = math.hypot(g_pt[0] - new_pt[0], g_pt[1] - new_pt[1])
                if d_goal <= goal_connect_radius:
                    if is_segment_collision_free(occ, new_pt, g_pt, margin=eff_margin):
                        goal_connectors[new_idx] = d_goal

                if rem_dist <= self.step_size + 1e-9:
                    break

        best_goal_parent, _ = current_best_goal()
        if best_goal_parent < 0:
            elapsed = time.perf_counter() - t0
            return PlanResult([], float("inf"), float("inf"), elapsed)

        raw_path: list[Point2D] = []
        if math.hypot(
            coords[best_goal_parent, 0] - g_pt[0],
            coords[best_goal_parent, 1] - g_pt[1],
        ) > 1e-9:
            raw_path.append(g_pt)

        curr_idx = best_goal_parent
        while curr_idx >= 0:
            raw_path.append((float(coords[curr_idx, 0]), float(coords[curr_idx, 1])))
            curr_idx = int(parents[curr_idx])
        raw_path.reverse()

        # Guarantee exact endpoint tuples
        raw_path[0] = s_pt
        raw_path[-1] = g_pt

        final_path = _shortcut_path(occ, raw_path, margin=eff_margin) if self.smooth_path else raw_path
        final_path[0] = s_pt
        final_path[-1] = g_pt

        length, smoothness = compute_path_metrics(final_path)
        elapsed = time.perf_counter() - t0
        return PlanResult(final_path, length, smoothness, elapsed)


def plan(
    grid: np.ndarray | Sequence[Sequence[int]],
    start: Sequence[float],
    goal: Sequence[float],
    seed: int | None = None,
    *,
    max_iter: int = 2500,
    step_size: float = 2.0,
    goal_sample_rate: float = 0.10,
    rewire_radius: float | None = None,
    smooth_path: bool = True,
) -> PlanResult:
    """Functional unified entry point for 2D grid RRT* planning."""
    planner = RRTStarPlanner(
        max_iter=max_iter,
        step_size=step_size,
        goal_sample_rate=goal_sample_rate,
        rewire_radius=rewire_radius,
        smooth_path=smooth_path,
    )
    return planner.plan(grid, start, goal, seed=seed)
