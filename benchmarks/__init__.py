"""Automated benchmark suite for `algo-core-kit` planners and optimizers."""

from __future__ import annotations

from .run_bench import (
    BenchmarkFunction,
    BenchmarkMap,
    get_benchmark_functions,
    get_benchmark_maps,
    rastrigin,
    rosenbrock,
    run_all_benchmarks,
)

__all__ = [
    "BenchmarkMap",
    "BenchmarkFunction",
    "get_benchmark_maps",
    "get_benchmark_functions",
    "rosenbrock",
    "rastrigin",
    "run_all_benchmarks",
]
