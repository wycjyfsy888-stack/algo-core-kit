"""Adaptive Simulated Annealing (SA) continuous black-box optimizer."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .base import ObjectiveFunc, OptimizeResult, reflect_into_bounds, validate_bounds


class SimulatedAnnealing:
    """General-purpose continuous Simulated Annealing (minimization) with multi-scale & directional proposals."""

    def __init__(
        self,
        max_iter: int = 300,
        steps_per_temp: int = 25,
        initial_temp: float = 15.0,
        final_temp: float = 1e-5,
    ) -> None:
        if max_iter < 1:
            raise ValueError("`max_iter` must be at least 1.")
        if steps_per_temp < 1:
            raise ValueError("`steps_per_temp` must be at least 1.")
        if initial_temp <= 0.0 or final_temp <= 0.0:
            raise ValueError("Temperatures must be strictly positive.")
        if final_temp > initial_temp:
            raise ValueError("`final_temp` must not exceed `initial_temp`.")

        self.max_iter = max_iter
        self.steps_per_temp = steps_per_temp
        self.initial_temp = initial_temp
        self.final_temp = final_temp

    def solve(
        self,
        func: ObjectiveFunc,
        bounds: Sequence[Sequence[float]] | np.ndarray,
        seed: int | None = None,
    ) -> OptimizeResult:
        """Minimize `func(x)` subject to `bounds` using Simulated Annealing.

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

        x_curr = rng.uniform(lower, upper)
        curr_val = float(func(x_curr))
        best_x = x_curr.copy()
        best_val = curr_val

        history: list[float] = []
        adapt_scale = 1.0
        momentum = np.zeros(dim, dtype=np.float64)

        temp_ratio = self.final_temp / self.initial_temp
        step_ratio_start = 0.35
        step_ratio_end = 5e-5
        step_decay = step_ratio_end / step_ratio_start

        for gen in range(self.max_iter):
            progress = gen / max(1, self.max_iter - 1)
            temp = self.initial_temp * (temp_ratio ** progress)
            base_sigma = span * (step_ratio_start * (step_decay ** progress)) * adapt_scale

            # Periodically re-anchor to the best discovered basin during mid/late cooling
            if progress > 0.40 and (gen % 12 == 0 or curr_val > best_val + max(temp, 1e-6)):
                x_curr = best_x.copy()
                curr_val = best_val

            accepted = 0
            for step_idx in range(self.steps_per_temp):
                mode_selector = step_idx % 4
                if mode_selector == 0:
                    # Full-vector Gaussian perturbation
                    cand = x_curr + rng.normal(0.0, 1.0, size=dim) * base_sigma
                elif mode_selector == 1:
                    # Coordinate-wise Szu-Hartley Cauchy jump (escapes multimodal local wells)
                    cand = x_curr.copy()
                    coord = int(rng.integers(0, dim))
                    if progress < 0.75:
                        cauchy_scale = max(base_sigma[coord], 0.18 * span[coord] * (1.0 - progress))
                        cauchy_draw = float(np.clip(rng.standard_cauchy(), -4.0, 4.0))
                        cand[coord] += cauchy_draw * cauchy_scale
                    else:
                        cand[coord] += float(rng.normal(0.0, 1.0)) * base_sigma[coord] * 0.5
                elif mode_selector == 2 and np.linalg.norm(momentum) > 1e-14:
                    # Directional valley-following proposal using recent accepted displacement
                    step_gain = float(rng.normal(0.85, 0.45))
                    cand = x_curr + step_gain * momentum + rng.normal(0.0, 0.25, size=dim) * base_sigma
                else:
                    # Fine local isotropic probe around current state
                    cand = x_curr + rng.normal(0.0, 0.35, size=dim) * base_sigma

                cand = reflect_into_bounds(cand, lower, upper)
                cand_val = float(func(cand))
                delta = cand_val - curr_val

                if delta <= 0.0:
                    accept = True
                else:
                    exponent = -delta / max(temp, 1e-15)
                    accept = (exponent > -60.0) and (rng.random() < math.exp(exponent))

                if accept:
                    displacement = cand - x_curr
                    if delta < 0.0:
                        momentum = 0.7 * momentum + 0.3 * displacement
                    x_curr = cand
                    curr_val = cand_val
                    accepted += 1

                    if cand_val < best_val:
                        best_val = cand_val
                        best_x = cand.copy()

            acc_rate = accepted / self.steps_per_temp
            if acc_rate > 0.35:
                adapt_scale = min(2.5, adapt_scale * 1.10)
            elif acc_rate < 0.15:
                adapt_scale = max(0.15, adapt_scale * 0.90)

            history.append(float(best_val))

        return OptimizeResult(best_x=best_x, best_val=float(best_val), history=history)


def solve(
    func: ObjectiveFunc,
    bounds: Sequence[Sequence[float]] | np.ndarray,
    seed: int | None = None,
    *,
    max_iter: int = 300,
    steps_per_temp: int = 25,
    initial_temp: float = 15.0,
    final_temp: float = 1e-5,
) -> OptimizeResult:
    """Functional unified entry point for Simulated Annealing optimization."""
    optimizer = SimulatedAnnealing(
        max_iter=max_iter,
        steps_per_temp=steps_per_temp,
        initial_temp=initial_temp,
        final_temp=final_temp,
    )
    return optimizer.solve(func, bounds, seed=seed)
