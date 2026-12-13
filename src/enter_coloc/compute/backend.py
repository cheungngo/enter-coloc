"""Unified ComputeBackend protocol, precision policies, and threshold-aware FP64 recomputation (Plan Section 22)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np
from scipy.special import logsumexp as _scipy_lse


class PrecisionMode(str, Enum):
    """Explicit numerical precision policy separating reference and accelerated paths."""

    CPU_FP64_REFERENCE = "CPU_FP64_REFERENCE"
    GPU_FP64 = "GPU_FP64"
    GPU_FP32_VALIDATED = "GPU_FP32_VALIDATED"
    MIXED_PRECISION_EXPERIMENTAL = "MIXED_PRECISION_EXPERIMENTAL"


class ParityKind(str, Enum):
    """Separates distinct numerical parity claims across backends."""

    NUMERICAL_PARITY = "numerical_parity"
    TOLERANCE_PARITY = "tolerance_parity"
    DECISION_PARITY = "decision_parity"
    BITWISE_PARITY = "bitwise_parity"


class ComputeBackend(Protocol):
    """Unified compute backend contract."""

    name: str
    precision_mode: PrecisionMode

    def logsumexp(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        ...

    def normalize_posterior(self, logits: np.ndarray, axis: int = -1) -> np.ndarray:
        ...

    def synchronize(self) -> None:
        ...

    def memory_stats(self) -> dict[str, Any]:
        ...


class NumpyFP64Backend:
    """Authoritative CPU FP64 statistical reference backend."""

    name: str = "numpy_cpu_fp64"
    precision_mode: PrecisionMode = PrecisionMode.CPU_FP64_REFERENCE

    def logsumexp(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.asarray(_scipy_lse(np.asarray(x, dtype=np.float64), axis=axis), dtype=np.float64)

    def normalize_posterior(self, logits: np.ndarray, axis: int = -1) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        denom = _scipy_lse(arr, axis=axis, keepdims=True)
        return np.exp(arr - denom)

    def synchronize(self) -> None:
        return None

    def memory_stats(self) -> dict[str, Any]:
        return {"backend": self.name, "device": "cpu", "allocated_bytes": None}


@dataclass(frozen=True)
class ThresholdRecomputationRecord:
    """Audit record for threshold-aware FP64 reference recomputation (Plan Section 22.3)."""

    initial_posterior: float
    initial_backend: str
    threshold: float
    numerical_uncertainty_band: float
    recomputed_fp64: bool
    final_posterior: float
    final_backend: str
    abs_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_posterior": float(self.initial_posterior),
            "initial_backend": self.initial_backend,
            "threshold": float(self.threshold),
            "numerical_uncertainty_band": float(self.numerical_uncertainty_band),
            "recomputed_fp64": bool(self.recomputed_fp64),
            "final_posterior": float(self.final_posterior),
            "final_backend": self.final_backend,
            "abs_diff": float(self.abs_diff),
        }


def threshold_aware_recompute(
    initial_posterior: float,
    *,
    initial_backend: str,
    threshold: float,
    numerical_uncertainty_band: float,
    fp64_reference_fn: Callable[[], float],
) -> ThresholdRecomputationRecord:
    """Recompute using the FP64 CPU reference backend whenever an accelerated posterior sits within the boundary band."""
    if abs(float(initial_posterior) - float(threshold)) <= float(numerical_uncertainty_band):
        ref_val = float(fp64_reference_fn())
        return ThresholdRecomputationRecord(
            initial_posterior=float(initial_posterior),
            initial_backend=initial_backend,
            threshold=float(threshold),
            numerical_uncertainty_band=float(numerical_uncertainty_band),
            recomputed_fp64=True,
            final_posterior=ref_val,
            final_backend=PrecisionMode.CPU_FP64_REFERENCE.value,
            abs_diff=abs(ref_val - float(initial_posterior)),
        )
    return ThresholdRecomputationRecord(
        initial_posterior=float(initial_posterior),
        initial_backend=initial_backend,
        threshold=float(threshold),
        numerical_uncertainty_band=float(numerical_uncertainty_band),
        recomputed_fp64=False,
        final_posterior=float(initial_posterior),
        final_backend=initial_backend,
        abs_diff=0.0,
    )
