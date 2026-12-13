"""Input validation helpers for the authoritative statistical kernel."""

from __future__ import annotations

import numpy as np


def validate_aligned_1d(a: np.ndarray, b: np.ndarray, name_a: str = "a", name_b: str = "b") -> tuple[np.ndarray, np.ndarray]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError(f"{name_a} and {name_b} must be 1D arrays.")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"{name_a} ({arr_a.shape}) and {name_b} ({arr_b.shape}) must have matching shapes.")
    return arr_a, arr_b
