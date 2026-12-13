"""Correlated-trait and sample-overlap governance (Plan Section 21)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DependenceStatus(str, Enum):
    """Explicit governance statuses for cross-trait sample overlap and error correlation."""

    INDEPENDENCE_JUSTIFIED = "independence_justified"
    KNOWN_SAMPLE_OVERLAP = "known_sample_overlap"
    KNOWN_CORRELATED_ERRORS = "known_correlated_errors"
    DEPENDENCE_UNKNOWN = "dependence_unknown"
    DEPENDENCE_MODEL_SUPPORTED = "dependence_model_supported"
    DEPENDENCE_MODEL_UNSUPPORTED = "dependence_model_unsupported"


@dataclass(frozen=True)
class TraitDependence:
    """Auditable record of cross-trait sample overlap and covariance assumptions."""

    overlap_status: DependenceStatus = DependenceStatus.DEPENDENCE_UNKNOWN
    covariance_available: bool = False
    covariance_source: str | None = None
    model_assumption: str = "independent_marginal_abf_product"
    verified: bool = False

    @property
    def product_abf_assumption_justified(self) -> bool:
        return bool(
            self.overlap_status == DependenceStatus.INDEPENDENCE_JUSTIFIED and self.verified
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "overlap_status": self.overlap_status.value,
            "covariance_available": bool(self.covariance_available),
            "covariance_source": self.covariance_source,
            "model_assumption": self.model_assumption,
            "verified": bool(self.verified),
            "product_abf_assumption_justified": self.product_abf_assumption_justified,
        }
