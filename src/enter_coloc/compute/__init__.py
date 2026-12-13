"""Compute backend, precision policy, and memory-planning subpackage."""

from enter_coloc.compute.backend import (
    ComputeBackend,
    NumpyFP64Backend,
    ParityKind,
    PrecisionMode,
    ThresholdRecomputationRecord,
    threshold_aware_recompute,
)
from enter_coloc.compute.memory import (
    ExecutionMemoryPlan,
    estimate_ld_memory_bytes,
    plan_execution_chunks,
)

__all__ = [
    "ComputeBackend",
    "ExecutionMemoryPlan",
    "NumpyFP64Backend",
    "ParityKind",
    "PrecisionMode",
    "ThresholdRecomputationRecord",
    "estimate_ld_memory_bytes",
    "plan_execution_chunks",
    "threshold_aware_recompute",
]
