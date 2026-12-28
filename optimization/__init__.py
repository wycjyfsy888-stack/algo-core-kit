"""Unified continuous black-box optimization package (`SA` and `PSO`)."""

from __future__ import annotations

from . import pso, sa
from .base import ObjectiveFunc, OptimizeResult, validate_bounds
from .pso import ParticleSwarmOptimizer
from .pso import solve as solve_pso
from .sa import SimulatedAnnealing
from .sa import solve as solve_sa

__all__ = [
    "SimulatedAnnealing",
    "ParticleSwarmOptimizer",
    "OptimizeResult",
    "ObjectiveFunc",
    "sa",
    "pso",
    "solve_sa",
    "solve_pso",
    "validate_bounds",
]
