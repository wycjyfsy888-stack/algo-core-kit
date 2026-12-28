"""Shared result structures and bound helpers for general black-box optimization."""

from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

import numpy as np

ObjectiveFunc = Callable[[np.ndarray], float]


class OptimizeResult(NamedTuple):
    """Unified output of a continuous black-box optimizer (minimization).

    Supports both tuple unpacking (`best_x, best_val, history = solve(...)`)
    and named attribute access (`result.best_x`, `result.best_val`, `result.history`).

    Attributes:
        best_x: 1D `np.ndarray` of optimal decision variables found within `bounds`.
        best_val: Minimum scalar objective value `func(best_x)`.
        history: Monotonically non-increasing best-so-far objective value per generation.
    """

    best_x: np.ndarray
    best_val: float
    history: list[float]

    def to_dict(self) -> dict[str, object]:
        """Convert result into a plain serializable dictionary."""
        return {
            "best_x": self.best_x.tolist(),
            "best_val": self.best_val,
            "history": list(self.history),
        }


def validate_bounds(bounds: Sequence[Sequence[float]] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate `(D, 2)` variable bounds and return `(lower, upper, span)` arrays."""
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 2:
        raise ValueError(f"`bounds` must have shape (D, 2) with D >= 1, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("All bound values in `bounds` must be finite.")

    lower = arr[:, 0].copy()
    upper = arr[:, 1].copy()
    if np.any(lower > upper):
        raise ValueError("Each dimension in `bounds` must satisfy `lower <= upper`.")

    span = upper - lower
    return lower, upper, span


def reflect_into_bounds(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Reflect out-of-bounds coordinates back inside `[lower, upper]` and clip safely."""
    out = x.copy()
    span = upper - lower
    active = span > 0.0
    if np.any(active):
        shifted = (out[active] - lower[active]) % (2.0 * span[active])
        reflected = np.where(shifted > span[active], 2.0 * span[active] - shifted, shifted)
        out[active] = lower[active] + reflected
    return np.clip(out, lower, upper)
