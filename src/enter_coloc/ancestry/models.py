"""Multi-ancestry per-stratum governance, pooling statuses, and credible-set coverage audit (Plan Section 20)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np

from enter_coloc.ld.validation import LDProvenance
from enter_coloc.types.lifted import Lifted


class AncestryPoolingStatus(str, Enum):
    """Explicit multi-ancestry pooling and unresolved-case taxonomy."""

    CONSISTENT_ACROSS_STRATA = "CONSISTENT_ACROSS_STRATA"
    HETEROGENEOUS_EFFECTS = "HETEROGENEOUS_EFFECTS"
    INSUFFICIENT_SHARED_VARIANTS = "INSUFFICIENT_SHARED_VARIANTS"
    LD_REFERENCE_MISMATCH = "LD_REFERENCE_MISMATCH"
    INSUFFICIENT_POWER = "INSUFFICIENT_POWER"
    NONCOMPARABLE_EFFECT_SCALES = "NONCOMPARABLE_EFFECT_SCALES"
    POOLING_NOT_JUSTIFIED = "POOLING_NOT_JUSTIFIED"
    POOLED_EVIDENCE_SUPPORTED = "POOLED_EVIDENCE_SUPPORTED"


@dataclass(frozen=True)
class AncestryStratumEvidence:
    """Preserves full per-stratum evidence independently of any pooled summary."""

    ancestry: str
    n_variants: int
    sample_size: float | None
    ld_provenance: LDProvenance | None
    ld_quality_passed: bool
    pp_shared: Lifted[float]
    credible_set_95: tuple[int, ...]
    missing_fraction: float
    effect_scale: str
    eligible_for_pooling: bool
    ineligibility_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ancestry": self.ancestry,
            "n_variants": int(self.n_variants),
            "sample_size": self.sample_size,
            "ld_provenance": self.ld_provenance.to_dict() if self.ld_provenance is not None else None,
            "ld_quality_passed": bool(self.ld_quality_passed),
            "pp_shared": self.pp_shared.to_dict(),
            "credible_set_95": list(self.credible_set_95),
            "cs95_size": len(self.credible_set_95),
            "missing_fraction": float(self.missing_fraction),
            "effect_scale": self.effect_scale,
            "eligible_for_pooling": bool(self.eligible_for_pooling),
            "ineligibility_reasons": list(self.ineligibility_reasons),
        }


def evaluate_credible_set_coverage(
    credible_sets: Sequence[Sequence[int]],
    true_causal_indices: Sequence[int],
    *,
    target_coverage: float = 0.90,
) -> dict[str, Any]:
    """Evaluate empirical credible-set coverage alongside median CS size (Plan Section 20.3).

    A smaller credible set is only an improvement when empirical coverage stays >= target_coverage.
    """
    if len(credible_sets) != len(true_causal_indices) or len(credible_sets) == 0:
        raise ValueError("credible_sets and true_causal_indices must be non-empty and equal length.")
    hits = [int(true_idx in set(cs)) for cs, true_idx in zip(credible_sets, true_causal_indices)]
    sizes = [len(cs) for cs in credible_sets]
    emp_cov = float(np.mean(hits))
    med_size = float(np.median(sizes))
    return {
        "n_loci": len(credible_sets),
        "empirical_coverage": emp_cov,
        "target_coverage": float(target_coverage),
        "coverage_adequate": bool(emp_cov >= target_coverage),
        "median_cs_size": med_size,
        "mean_cs_size": float(np.mean(sizes)),
    }
