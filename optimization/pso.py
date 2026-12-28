"""Particle Swarm Optimization (PSO) continuous black-box optimizer."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import ObjectiveFunc, OptimizeResult, reflect_into_bounds, validate_bounds


class ParticleSwarmOptimizer:
    """General-purpose continuous Particle Swarm Optimizer (minimization) with linear inertia decay."""

    def __init__(
        self,
        n_particles: int = 50,
        max_iter: int = 300,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 1.8,
        c2: float = 1.8,
    ) -> None:
        if n_particles < 2:
            raise ValueError("`n_particles` must be at least 2.")
        if max_iter < 1:
            raise ValueError("`max_iter` must be at least 1.")
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2

    def solve(
        self,
        func: ObjectiveFunc,
        bounds: Sequence[Sequence[float]] | np.ndarray,
        seed: int | None = None,
    ) -> OptimizeResult:
        """Minimize `func(x)` subject to `bounds` using Particle Swarm Optimization.

        Args:
            func: Objective function mapping 1D `np.ndarray` -> `float`.
            bounds: Sequence of `(low, high)` bounds per dimension.
            seed: Optional integer seed for exact reproducibility.

        Returns:
            `OptimizeResult(best_x, best_val, history)`.
        """
        lower, upper, span = validate_bounds(bounds)
        dim = len(lower)
        rng = np.random.default_rng(seed)

        v_max = np.where(span > 0.0, 0.25 * span, 0.0)

        positions = rng.uniform(lower, upper, size=(self.n_particles, dim))
        velocities = rng.uniform(-v_max, v_max, size=(self.n_particles, dim))

        pbest_pos = positions.copy()
        pbest_val = np.array([float(func(p)) for p in positions], dtype=np.float64)

        best_idx = int(np.argmin(pbest_val))
        gbest_pos = pbest_pos[best_idx].copy()
        gbest_val = float(pbest_val[best_idx])

        history: list[float] = []

        for gen in range(self.max_iter):
            progress = gen / max(1, self.max_iter - 1)
            w = self.w_max - (self.w_max - self.w_min) * progress

            r1 = rng.random(size=(self.n_particles, dim))
            r2 = rng.random(size=(self.n_particles, dim))

            velocities = (
                w * velocities
                + self.c1 * r1 * (pbest_pos - positions)
                + self.c2 * r2 * (gbest_pos - positions)
            )
            velocities = np.clip(velocities, -v_max, v_max)
            next_positions = positions + velocities

            # Damped boundary reflection so boundary-hitting particles stay active
            hit_low = next_positions < lower
            hit_high = next_positions > upper
            hit_any = hit_low | hit_high
            if np.any(hit_any):
                velocities = np.where(hit_any, -0.5 * velocities, velocities)
                for i in range(self.n_particles):
                    if np.any(hit_any[i]):
                        next_positions[i] = reflect_into_bounds(next_positions[i], lower, upper)

            positions = np.clip(next_positions, lower, upper)

            for i in range(self.n_particles):
                val = float(func(positions[i]))
                if val < pbest_val[i]:
                    pbest_val[i] = val
                    pbest_pos[i] = positions[i].copy()
                    if val < gbest_val:
                        gbest_val = val
                        gbest_pos = positions[i].copy()

            # Elitist multi-scale local probe around global leader
            probe_scale = span * (0.05 * ((1e-5 / 0.05) ** progress))
            probe = reflect_into_bounds(
                gbest_pos + rng.normal(0.0, 1.0, size=dim) * probe_scale,
                lower,
                upper,
            )
            probe_val = float(func(probe))
            if probe_val < gbest_val:
                gbest_val = probe_val
                gbest_pos = probe

            history.append(float(gbest_val))

        return OptimizeResult(best_x=gbest_pos, best_val=float(gbest_val), history=history)


def solve(
    func: ObjectiveFunc,
    bounds: Sequence[Sequence[float]] | np.ndarray,
    seed: int | None = None,
    *,
    n_particles: int = 50,
    max_iter: int = 300,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 1.8,
    c2: float = 1.8,
) -> OptimizeResult:
    """Functional unified entry point for Particle Swarm Optimization."""
    optimizer = ParticleSwarmOptimizer(
        n_particles=n_particles,
        max_iter=max_iter,
        w_max=w_max,
        w_min=w_min,
        c1=c1,
        c2=c2,
    )
    return optimizer.solve(func, bounds, seed=seed)
