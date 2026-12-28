"""Multi-seed benchmark runner exporting standard CSV tables for planning and optimization."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

# Ensure project root is importable when running `python benchmarks/run_bench.py` directly
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from optimization import ParticleSwarmOptimizer, SimulatedAnnealing  # noqa: E402
from planning import AStarPlanner, RRTStarPlanner, is_path_collision_free  # noqa: E402
from planning.base import Point2D  # noqa: E402


@dataclass(frozen=True)
class BenchmarkMap:
    """Fixed 2D occupancy-grid benchmark scenario."""

    name: str
    complexity: str
    grid: np.ndarray
    start: Point2D
    goal: Point2D

    @property
    def obstacle_ratio(self) -> float:
        return float(np.mean(self.grid != 0))


@dataclass(frozen=True)
class BenchmarkFunction:
    """Continuous black-box optimization test function specification."""

    name: str
    func: Callable[[np.ndarray], float]
    bounds: list[tuple[float, float]]
    optimum_x: np.ndarray
    optimum_val: float


def rosenbrock(x: np.ndarray | Sequence[float]) -> float:
    """Classic Rosenbrock ('banana valley') function. Global minimum `f(1, ..., 1) = 0`."""
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2))


def rastrigin(x: np.ndarray | Sequence[float]) -> float:
    """Classic Rastrigin multimodal function. Global minimum `f(0, ..., 0) = 0`."""
    arr = np.asarray(x, dtype=np.float64)
    dim = arr.size
    return float(10.0 * dim + np.sum(arr ** 2 - 10.0 * np.cos(2.0 * np.pi * arr)))


def get_benchmark_maps() -> list[BenchmarkMap]:
    """Return 3 deterministic 2D grid maps of escalating topological complexity."""
    # 1. Low complexity: 30x30 sparse rectangular obstacles
    g_simple = np.zeros((30, 30), dtype=np.uint8)
    g_simple[6:12, 8:14] = 1
    g_simple[14:21, 13:19] = 1
    g_simple[9:15, 21:26] = 1

    # 2. Medium complexity: 35x35 alternating S-baffle walls and scattered pillars
    g_medium = np.zeros((35, 35), dtype=np.uint8)
    g_medium[0:24, 9:11] = 1
    g_medium[11:35, 18:20] = 1
    g_medium[0:25, 26:28] = 1
    g_medium[16:19, 3:6] = 1
    g_medium[27:30, 13:16] = 1
    g_medium[5:8, 22:24] = 1

    # 3. High complexity: 40x40 multi-chamber labyrinth with dead-ends & narrow passages
    g_complex = np.zeros((40, 40), dtype=np.uint8)
    # Chamber divider 1 (doorway on right cols 34..39)
    g_complex[8:10, 0:34] = 1
    g_complex[3:6, 16:21] = 1
    g_complex[0:5, 27:29] = 1
    # Chamber divider 2 (doorway on left cols 0..5)
    g_complex[17:19, 6:40] = 1
    g_complex[10:15, 23:25] = 1
    g_complex[12:17, 13:15] = 1
    # Chamber divider 3 (doorway in middle cols 20..25)
    g_complex[26:28, 0:20] = 1
    g_complex[26:28, 26:40] = 1
    g_complex[19:24, 14:16] = 1
    # Bottom weaving baffles leading to (37, 37)
    g_complex[28:36, 27:29] = 1
    g_complex[32:40, 33:35] = 1

    return [
        BenchmarkMap(
            name="map1_sparse_blocks",
            complexity="low",
            grid=g_simple,
            start=(2.0, 2.0),
            goal=(27.0, 27.0),
        ),
        BenchmarkMap(
            name="map2_slalom_baffles",
            complexity="medium",
            grid=g_medium,
            start=(2.0, 2.0),
            goal=(32.0, 32.0),
        ),
        BenchmarkMap(
            name="map3_chamber_labyrinth",
            complexity="high",
            grid=g_complex,
            start=(2.0, 2.0),
            goal=(37.0, 37.0),
        ),
    ]


def get_benchmark_functions(dim: int = 2) -> list[BenchmarkFunction]:
    """Return classic Rosenbrock and Rastrigin benchmark specifications."""
    if dim < 2:
        raise ValueError("`dim` must be >= 2 for Rosenbrock benchmark.")
    return [
        BenchmarkFunction(
            name="Rosenbrock",
            func=rosenbrock,
            bounds=[(-5.0, 5.0)] * dim,
            optimum_x=np.ones(dim, dtype=np.float64),
            optimum_val=0.0,
        ),
        BenchmarkFunction(
            name="Rastrigin",
            func=rastrigin,
            bounds=[(-5.12, 5.12)] * dim,
            optimum_x=np.zeros(dim, dtype=np.float64),
            optimum_val=0.0,
        ),
    ]


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_all_benchmarks(
    output_dir: str | Path | None = None,
    seeds: Sequence[int] = tuple(range(10)),
    dim: int = 2,
    rrt_max_iter: int = 3000,
    opt_max_iter: int = 300,
    verbose: bool = True,
) -> dict[str, Path]:
    """Execute multi-seed planning and optimization benchmarks and export standard CSVs.

    Returns:
        Mapping from dataset key to generated CSV file `Path`.
    """
    out_dir = Path(output_dir) if output_dir is not None else (_PROJECT_ROOT / "benchmarks" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    maps = get_benchmark_maps()
    planners = {
        "A*": AStarPlanner(allow_diagonal=True),
        "RRT*": RRTStarPlanner(max_iter=rrt_max_iter, step_size=2.0, goal_sample_rate=0.10),
    }

    planning_run_rows: list[dict[str, object]] = []
    planning_summary_rows: list[dict[str, object]] = []

    for bmap in maps:
        h, w = bmap.grid.shape
        shape_str = f"{h}x{w}"
        obs_ratio = round(bmap.obstacle_ratio, 4)

        for alg_name, planner in planners.items():
            lengths: list[float] = []
            smooths: list[float] = []
            times_ms: list[float] = []
            waypoints_counts: list[int] = []
            successes = 0

            for seed in seeds:
                res = planner.plan(bmap.grid, bmap.start, bmap.goal, seed=seed)
                ok = len(res.path) > 0 and is_path_collision_free(bmap.grid, res.path, margin=0.0)
                t_ms = res.elapsed_time * 1000.0
                times_ms.append(t_ms)
                if ok:
                    successes += 1
                    lengths.append(res.length)
                    smooths.append(res.smoothness)
                    waypoints_counts.append(len(res.path))

                planning_run_rows.append(
                    {
                        "map_name": bmap.name,
                        "complexity": bmap.complexity,
                        "grid_shape": shape_str,
                        "obstacle_ratio": f"{obs_ratio:.4f}",
                        "algorithm": alg_name,
                        "seed": seed,
                        "success": int(ok),
                        "num_waypoints": len(res.path),
                        "path_length": f"{res.length:.6f}" if ok else "",
                        "smoothness_rad": f"{res.smoothness:.6f}" if ok else "",
                        "elapsed_ms": f"{t_ms:.4f}",
                    }
                )

            n_runs = len(seeds)
            succ_rate = successes / max(1, n_runs)
            planning_summary_rows.append(
                {
                    "map_name": bmap.name,
                    "complexity": bmap.complexity,
                    "grid_shape": shape_str,
                    "obstacle_ratio": f"{obs_ratio:.4f}",
                    "algorithm": alg_name,
                    "n_seeds": n_runs,
                    "success_rate": f"{succ_rate:.4f}",
                    "length_mean": f"{float(np.mean(lengths)):.6f}" if lengths else "",
                    "length_std": f"{float(np.std(lengths)):.6f}" if lengths else "",
                    "smoothness_mean": f"{float(np.mean(smooths)):.6f}" if smooths else "",
                    "smoothness_std": f"{float(np.std(smooths)):.6f}" if smooths else "",
                    "waypoints_mean": f"{float(np.mean(waypoints_counts)):.2f}" if waypoints_counts else "",
                    "elapsed_ms_mean": f"{float(np.mean(times_ms)):.4f}",
                    "elapsed_ms_std": f"{float(np.std(times_ms)):.4f}",
                }
            )

    funcs = get_benchmark_functions(dim=dim)
    optimizers = {
        "SA": SimulatedAnnealing(max_iter=opt_max_iter, steps_per_temp=25),
        "PSO": ParticleSwarmOptimizer(n_particles=50, max_iter=opt_max_iter),
    }

    opt_run_rows: list[dict[str, object]] = []
    opt_summary_rows: list[dict[str, object]] = []
    opt_conv_summary_rows: list[dict[str, object]] = []
    opt_conv_seed_rows: list[dict[str, object]] = []

    for bfunc in funcs:
        for alg_name, optimizer in optimizers.items():
            best_vals: list[float] = []
            l2_errors: list[float] = []
            times_ms = []
            histories: list[list[float]] = []

            for seed in seeds:
                t0 = time.perf_counter()
                res = optimizer.solve(bfunc.func, bfunc.bounds, seed=seed)
                t_ms = (time.perf_counter() - t0) * 1000.0

                l2_err = float(np.linalg.norm(res.best_x - bfunc.optimum_x))
                best_vals.append(res.best_val)
                l2_errors.append(l2_err)
                times_ms.append(t_ms)
                histories.append(res.history)

                opt_run_rows.append(
                    {
                        "function": bfunc.name,
                        "dimension": dim,
                        "algorithm": alg_name,
                        "seed": seed,
                        "best_val": f"{res.best_val:.10e}",
                        "l2_error_to_opt": f"{l2_err:.10e}",
                        "elapsed_ms": f"{t_ms:.4f}",
                        "best_x": json.dumps([round(float(v), 8) for v in res.best_x]),
                    }
                )

                for gen_idx, h_val in enumerate(res.history, start=1):
                    opt_conv_seed_rows.append(
                        {
                            "function": bfunc.name,
                            "dimension": dim,
                            "algorithm": alg_name,
                            "seed": seed,
                            "generation": gen_idx,
                            "best_val": f"{h_val:.10e}",
                        }
                    )

            vals_arr = np.asarray(best_vals, dtype=np.float64)
            hist_matrix = np.asarray(histories, dtype=np.float64)  # shape: (n_seeds, max_iter)

            opt_summary_rows.append(
                {
                    "function": bfunc.name,
                    "dimension": dim,
                    "algorithm": alg_name,
                    "n_seeds": len(seeds),
                    "best_val_mean": f"{float(np.mean(vals_arr)):.10e}",
                    "best_val_std": f"{float(np.std(vals_arr)):.10e}",
                    "best_val_min": f"{float(np.min(vals_arr)):.10e}",
                    "best_val_median": f"{float(np.median(vals_arr)):.10e}",
                    "best_val_max": f"{float(np.max(vals_arr)):.10e}",
                    "l2_error_mean": f"{float(np.mean(l2_errors)):.10e}",
                    "elapsed_ms_mean": f"{float(np.mean(times_ms)):.4f}",
                    "elapsed_ms_std": f"{float(np.std(times_ms)):.4f}",
                }
            )

            for gen_idx in range(hist_matrix.shape[1]):
                col = hist_matrix[:, gen_idx]
                opt_conv_summary_rows.append(
                    {
                        "function": bfunc.name,
                        "dimension": dim,
                        "algorithm": alg_name,
                        "generation": gen_idx + 1,
                        "best_val_mean": f"{float(np.mean(col)):.10e}",
                        "best_val_std": f"{float(np.std(col)):.10e}",
                        "best_val_min": f"{float(np.min(col)):.10e}",
                        "best_val_median": f"{float(np.median(col)):.10e}",
                        "best_val_max": f"{float(np.max(col)):.10e}",
                    }
                )

    paths = {
        "planning_summary": out_dir / "planning_summary.csv",
        "planning_runs": out_dir / "planning_runs.csv",
        "optimization_summary": out_dir / "optimization_summary.csv",
        "optimization_runs": out_dir / "optimization_runs.csv",
        "optimization_convergence": out_dir / "optimization_convergence.csv",
        "optimization_convergence_seeds": out_dir / "optimization_convergence_seeds.csv",
    }

    _write_csv(paths["planning_summary"], list(planning_summary_rows[0].keys()), planning_summary_rows)
    _write_csv(paths["planning_runs"], list(planning_run_rows[0].keys()), planning_run_rows)
    _write_csv(paths["optimization_summary"], list(opt_summary_rows[0].keys()), opt_summary_rows)
    _write_csv(paths["optimization_runs"], list(opt_run_rows[0].keys()), opt_run_rows)
    _write_csv(
        paths["optimization_convergence"],
        list(opt_conv_summary_rows[0].keys()),
        opt_conv_summary_rows,
    )
    _write_csv(
        paths["optimization_convergence_seeds"],
        list(opt_conv_seed_rows[0].keys()),
        opt_conv_seed_rows,
    )

    if verbose:
        print("=== Path Planning Benchmark Summary ===")
        for row in planning_summary_rows:
            print(
                f"  [{row['map_name']:<22} | {row['algorithm']:<4}] "
                f"succ={row['success_rate']} | len={row['length_mean']} ± {row['length_std']} | "
                f"smooth={row['smoothness_mean']} rad | time={row['elapsed_ms_mean']} ms"
            )
        print("\n=== Optimization Benchmark Summary ===")
        for row in opt_summary_rows:
            print(
                f"  [{row['function']:<10} (D={row['dimension']}) | {row['algorithm']:<3}] "
                f"mean={row['best_val_mean']} | median={row['best_val_median']} | "
                f"L2_err={row['l2_error_mean']} | time={row['elapsed_ms_mean']} ms"
            )
        print("\nExported CSV files:")
        for key, csv_path in paths.items():
            print(f"  - {key}: {csv_path}")

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed benchmarks for algo-core-kit.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "benchmarks" / "results",
        help="Directory to write CSV benchmark tables.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Number of consecutive integer seeds (0 .. num_seeds-1) to run.",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=2,
        help="Dimensionality for Rosenbrock and Rastrigin benchmark functions.",
    )
    args = parser.parse_args()
    run_all_benchmarks(
        output_dir=args.output_dir,
        seeds=list(range(args.num_seeds)),
        dim=args.dim,
        verbose=True,
    )


if __name__ == "__main__":
    main()
