"""Comprehensive pytest unit tests for `algo-core-kit` planning, optimization, and benchmarks."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks import (
    get_benchmark_functions,
    get_benchmark_maps,
    rastrigin,
    rosenbrock,
    run_all_benchmarks,
)
from optimization import ParticleSwarmOptimizer, SimulatedAnnealing, pso, sa
from planning import AStarPlanner, RRTStarPlanner, astar, is_path_collision_free, rrt_star
from planning.base import Point2D


def _assert_dense_zero_collision(grid: np.ndarray, path: list[Point2D]) -> None:
    """Independent dense-sampling + geometric zero-collision assertion for planned polylines."""
    assert len(path) >= 1, "Planned path must not be empty."
    assert is_path_collision_free(grid, path, margin=0.0), "Exact slab intersection detected an obstacle collision."

    h, w = grid.shape
    for r, c in path:
        assert 0.0 <= r <= h - 1.0 and 0.0 <= c <= w - 1.0, f"Waypoint {(r, c)} out of grid bounds."
        ir, ic = int(math.floor(r + 0.5)), int(math.floor(c + 0.5))
        assert grid[ir, ic] == 0, f"Waypoint {(r, c)} falls inside obstacle cell {(ir, ic)}."

    for idx in range(len(path) - 1):
        p1 = np.asarray(path[idx], dtype=np.float64)
        p2 = np.asarray(path[idx + 1], dtype=np.float64)
        seg_len = float(np.linalg.norm(p2 - p1))
        n_samples = max(100, int(math.ceil(seg_len * 200.0)) + 1)
        ts = np.linspace(0.0, 1.0, n_samples)
        pts = p1[None, :] + ts[:, None] * (p2 - p1)[None, :]

        for sr, sc in pts:
            assert 0.0 <= sr <= h - 1.0 and 0.0 <= sc <= w - 1.0
            ir = int(math.floor(float(sr) + 0.5))
            ic = int(math.floor(float(sc) + 0.5))
            assert grid[ir, ic] == 0, (
                f"Segment {path[idx]} -> {path[idx + 1]} collided at sample {(float(sr), float(sc))} "
                f"(cell {(ir, ic)})."
            )


@pytest.mark.parametrize("bmap", get_benchmark_maps(), ids=lambda m: m.name)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_planners_zero_collision_and_endpoints_on_benchmark_maps(bmap, seed: int) -> None:
    """Assert both A* and RRT* produce zero-collision paths with exact start/goal endpoints."""
    planners = [
        ("A*", lambda: astar.plan(bmap.grid, bmap.start, bmap.goal, seed=seed)),
        ("RRT*", lambda: rrt_star.plan(bmap.grid, bmap.start, bmap.goal, seed=seed, max_iter=3000)),
    ]

    for alg_name, run_fn in planners:
        res = run_fn()
        path, length, smoothness, elapsed = res

        assert len(path) >= 2, f"{alg_name} failed to find a path on {bmap.name} (seed={seed})."
        assert path[0] == (float(bmap.start[0]), float(bmap.start[1])), f"{alg_name} start mismatch."
        assert path[-1] == (float(bmap.goal[0]), float(bmap.goal[1])), f"{alg_name} goal mismatch."

        _assert_dense_zero_collision(bmap.grid, path)

        pts = np.asarray(path, dtype=np.float64)
        expected_len = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
        assert length == pytest.approx(expected_len, rel=1e-9, abs=1e-9)
        assert smoothness >= 0.0 and math.isfinite(smoothness)
        assert elapsed >= 0.0 and math.isfinite(elapsed)


def test_planners_prevent_diagonal_corner_cutting_and_handle_edge_cases() -> None:
    """Assert planners never squeeze diagonally through pinched obstacle corners and handle edge cases."""
    # Diagonal pinch: (1, 2) and (2, 1) are both blocked; path from (1, 1) to (2, 2) must detour around.
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[1, 2] = 1
    grid[2, 1] = 1

    res_astar = AStarPlanner().plan(grid, (1, 1), (2, 2), seed=7)
    res_rrt = RRTStarPlanner(max_iter=1500, step_size=1.2).plan(grid, (1, 1), (2, 2), seed=7)

    for res in (res_astar, res_rrt):
        assert len(res.path) >= 3
        assert res.path[0] == (1.0, 1.0)
        assert res.path[-1] == (2.0, 2.0)
        _assert_dense_zero_collision(grid, res.path)
        assert res.length > math.sqrt(2.0) + 0.5  # Strictly longer than illegal diagonal shortcut

    # Straight obstacle-free line should have 0 turning angle smoothness
    empty = np.zeros((10, 10), dtype=np.uint8)
    straight_res = astar.plan(empty, (1, 1), (8, 8), seed=0)
    assert straight_res.smoothness == pytest.approx(0.0, abs=1e-9)

    # Trivial start == goal
    same_res = rrt_star.plan(empty, (4, 4), (4, 4), seed=0)
    assert same_res.path == [(4.0, 4.0)]
    assert same_res.length == 0.0
    assert same_res.smoothness == 0.0

    # Unreachable goal sealed inside walls
    sealed = np.zeros((7, 7), dtype=np.uint8)
    sealed[4:7, 4] = 1
    sealed[4, 4:7] = 1
    no_astar = astar.plan(sealed, (0, 0), (5, 5), seed=0)
    no_rrt = rrt_star.plan(sealed, (0, 0), (5, 5), seed=0, max_iter=300)
    assert no_astar.path == [] and math.isinf(no_astar.length)
    assert no_rrt.path == [] and math.isinf(no_rrt.length)

    # Invalid endpoints on obstacles or out of bounds raise ValueError
    with pytest.raises(ValueError):
        astar.plan(grid, (1, 2), (4, 4), seed=0)
    with pytest.raises(ValueError):
        rrt_star.plan(grid, (-1, 0), (4, 4), seed=0)


@pytest.mark.parametrize("bfunc", get_benchmark_functions(dim=2), ids=lambda f: f.name)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_optimizers_stable_convergence_on_classic_functions(bfunc, seed: int) -> None:
    """Assert SA and PSO reliably converge near global optimum on Rosenbrock and Rastrigin."""
    lower = np.array([b[0] for b in bfunc.bounds], dtype=np.float64)
    upper = np.array([b[1] for b in bfunc.bounds], dtype=np.float64)

    solvers = [
        ("SA", lambda: sa.solve(bfunc.func, bfunc.bounds, seed=seed)),
        ("PSO", lambda: pso.solve(bfunc.func, bfunc.bounds, seed=seed)),
    ]

    for alg_name, run_fn in solvers:
        res = run_fn()
        best_x, best_val, history = res

        assert isinstance(best_x, np.ndarray) and best_x.shape == (2,)
        assert np.all(best_x >= lower - 1e-12) and np.all(best_x <= upper + 1e-12)
        assert best_val == pytest.approx(bfunc.func(best_x), rel=1e-12, abs=1e-12)

        assert len(history) == 300
        diffs = np.diff(np.asarray(history, dtype=np.float64))
        assert np.all(diffs <= 1e-12), f"{alg_name} convergence history must be non-increasing."
        assert history[-1] == pytest.approx(best_val, rel=1e-12, abs=1e-12)

        assert best_val < 1e-2, (
            f"{alg_name} failed to converge tightly on {bfunc.name} (seed={seed}): best_val={best_val}"
        )
        assert float(np.linalg.norm(best_x - bfunc.optimum_x)) < 0.1, (
            f"{alg_name} solution {best_x} too far from global optimum {bfunc.optimum_x} on {bfunc.name}."
        )


def test_higher_dimensional_optimization_and_bounds_validation() -> None:
    """Verify optimizers work on 4D test functions and reject malformed bounds."""
    bounds_4d = [(-3.0, 3.0)] * 4
    res_pso = ParticleSwarmOptimizer(n_particles=60, max_iter=350).solve(rastrigin, bounds_4d, seed=11)
    res_sa = SimulatedAnnealing(max_iter=350, steps_per_temp=30).solve(rosenbrock, bounds_4d, seed=11)

    assert res_pso.best_x.shape == (4,) and res_pso.best_val < 1.5
    assert res_sa.best_x.shape == (4,) and res_sa.best_val < 0.5

    with pytest.raises(ValueError):
        sa.solve(rosenbrock, [(2.0, -2.0), (-1.0, 1.0)], seed=0)
    with pytest.raises(ValueError):
        pso.solve(rastrigin, [], seed=0)


def test_exact_seed_reproducibility_and_global_rng_isolation() -> None:
    """Assert identical seeds produce bit-for-bit identical outputs without mutating global RNG."""
    bmap = get_benchmark_maps()[1]
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]

    np.random.seed(999)
    expected_global_draw = np.random.RandomState(999).rand(5)

    a1 = astar.plan(bmap.grid, bmap.start, bmap.goal, seed=2026)
    a2 = astar.plan(bmap.grid, bmap.start, bmap.goal, seed=2026)
    assert a1.path == a2.path
    assert a1.length == a2.length
    assert a1.smoothness == a2.smoothness

    r1 = rrt_star.plan(bmap.grid, bmap.start, bmap.goal, seed=2026, max_iter=1500)
    r2 = rrt_star.plan(bmap.grid, bmap.start, bmap.goal, seed=2026, max_iter=1500)
    assert r1.path == r2.path
    assert r1.length == r2.length
    assert r1.smoothness == r2.smoothness

    s1 = sa.solve(rastrigin, bounds, seed=2026)
    s2 = sa.solve(rastrigin, bounds, seed=2026)
    assert np.array_equal(s1.best_x, s2.best_x)
    assert s1.best_val == s2.best_val
    assert s1.history == s2.history

    p1 = pso.solve(rosenbrock, [(-5.0, 5.0), (-5.0, 5.0)], seed=2026)
    p2 = pso.solve(rosenbrock, [(-5.0, 5.0), (-5.0, 5.0)], seed=2026)
    assert np.array_equal(p1.best_x, p2.best_x)
    assert p1.best_val == p2.best_val
    assert p1.history == p2.history

    actual_global_draw = np.random.rand(5)
    assert np.array_equal(actual_global_draw, expected_global_draw)


def test_benchmark_runner_exports_valid_csvs(tmp_path: Path) -> None:
    """Verify `run_all_benchmarks` produces well-formed CSVs for summary and convergence curves."""
    paths = run_all_benchmarks(
        output_dir=tmp_path,
        seeds=[0, 1],
        dim=2,
        rrt_max_iter=2500,
        opt_max_iter=120,
        verbose=False,
    )
    assert set(paths.keys()) == {
        "planning_summary",
        "planning_runs",
        "optimization_summary",
        "optimization_runs",
        "optimization_convergence",
        "optimization_convergence_seeds",
    }

    for key, csv_path in paths.items():
        assert csv_path.exists(), f"Missing exported CSV: {key}"
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) > 0, f"CSV {key} should contain data rows."

    with paths["planning_summary"].open("r", encoding="utf-8", newline="") as fh:
        plan_rows = list(csv.DictReader(fh))
    assert len(plan_rows) == 6  # 3 maps x 2 algorithms
    for row in plan_rows:
        assert float(row["success_rate"]) == 1.0
