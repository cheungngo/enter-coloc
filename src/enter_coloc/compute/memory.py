"""Memory-aware execution planning for dense LD matrices and batched loci (Plan Section 23)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def estimate_ld_memory_bytes(n_snps: int, *, dtype_bytes: int = 8, working_factor: float = 3.0) -> int:
    """Estimate bytes required for one dense LD matrix plus decomposition working buffers."""
    m = max(int(n_snps), 0)
    return int(math.ceil(working_factor * dtype_bytes * m * m))


@dataclass(frozen=True)
class ExecutionMemoryPlan:
    """Memory-aware batching and chunking plan."""

    n_loci: int
    n_snps_per_locus: int
    n_traits: int
    budget_bytes: int
    estimated_bytes_per_locus: int
    recommended_batch_size: int
    n_chunks: int
    streaming_required: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_loci": int(self.n_loci),
            "n_snps_per_locus": int(self.n_snps_per_locus),
            "n_traits": int(self.n_traits),
            "budget_bytes": int(self.budget_bytes),
            "estimated_bytes_per_locus": int(self.estimated_bytes_per_locus),
            "recommended_batch_size": int(self.recommended_batch_size),
            "n_chunks": int(self.n_chunks),
            "streaming_required": bool(self.streaming_required),
            "warnings": list(self.warnings),
        }


def plan_execution_chunks(
    *,
    n_loci: int,
    n_snps_per_locus: int,
    n_traits: int = 2,
    memory_budget_mb: float = 1024.0,
    dtype_bytes: int = 8,
) -> ExecutionMemoryPlan:
    """Compute a memory-bounded chunking plan preventing OOM on large dense LD loci."""
    budget_bytes = max(int(memory_budget_mb * 1024 * 1024), 1)
    ld_bytes = estimate_ld_memory_bytes(n_snps_per_locus, dtype_bytes=dtype_bytes, working_factor=3.0)
    summary_bytes = int(n_traits * n_snps_per_locus * dtype_bytes * 4)
    per_locus = max(ld_bytes + summary_bytes, 1)

    warnings: list[str] = []
    if per_locus > budget_bytes:
        batch_size = 1
        streaming = True
        warnings.append(
            f"Single locus estimate ({per_locus / (1024**2):.1f} MB) exceeds budget ({memory_budget_mb:.1f} MB); "
            "use out-of-core streaming or block-sparse LD."
        )
    else:
        batch_size = max(1, min(int(n_loci), budget_bytes // per_locus))
        streaming = batch_size < int(n_loci)

    n_chunks = int(math.ceil(max(int(n_loci), 1) / batch_size))
    return ExecutionMemoryPlan(
        n_loci=int(n_loci),
        n_snps_per_locus=int(n_snps_per_locus),
        n_traits=int(n_traits),
        budget_bytes=budget_bytes,
        estimated_bytes_per_locus=per_locus,
        recommended_batch_size=batch_size,
        n_chunks=n_chunks,
        streaming_required=streaming,
        warnings=tuple(warnings),
    )
