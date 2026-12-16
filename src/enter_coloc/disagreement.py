"""COLOC-03: MR-colocalization disagreement classifier (ENTER-SIS 2.0 Section 9.3).

Separates MR genetic association from shared-variant colocalization evidence and enforces
the weak-joint-posterior guard (E103-09, E103-10, E103-11):
- IL1RL1 activated CD4 / lung sQTL (strong MR + PP.H3 ~ 1.0) -> DISTINCT_SIGNALS_SUPPORTED
- CYSLTR1 / CYSLTR2 (low PP34 despite rho_4_given_34 ~ 0.51-0.64) -> INSUFFICIENT_JOINT_SUPPORT
- PDE4C (45-48 aligned variants) -> COVERAGE_LIMITED
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from enter_coloc.certificates import DenseLocusCompletenessCertificate
from enter_coloc.types.lifted import Lifted, MissingReason, ObservationState


class MRColocRelationship(str, Enum):
    """COLOC-03 structured classification of MR-versus-colocalization concordance/disagreement."""

    SHARED_SIGNAL_SUPPORTED = "shared"
    DISTINCT_SIGNALS_SUPPORTED = "distinct"
    ASSOCIATION_WITHOUT_LOCALIZATION = "unlocalized"
    INSUFFICIENT_JOINT_SUPPORT = "insufficient_joint"
    HETEROGENEOUS_SIGNALS = "heterogeneous"
    COVERAGE_LIMITED = "coverage_limited"
    MODEL_UNIDENTIFIABLE = "unidentifiable"


@dataclass(frozen=True)
class DisagreementPolicy:
    """Registered, calibrated decision thresholds for MR-colocalization disagreement classification."""

    mr_p_threshold: float = 0.05
    strong_mr_p_threshold: float = 1e-4
    pp34_min_support: float = 0.50
    shared_pp_h4_threshold: float = 0.75
    shared_rho_threshold: float = 0.75
    distinct_pp_h3_threshold: float = 0.75
    distinct_rho_max_threshold: float = 0.25
    min_aligned_variants: int = 100

    def __post_init__(self) -> None:
        for name in (
            "mr_p_threshold",
            "strong_mr_p_threshold",
            "pp34_min_support",
            "shared_pp_h4_threshold",
            "shared_rho_threshold",
            "distinct_pp_h3_threshold",
            "distinct_rho_max_threshold",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must lie in (0, 1]; got {val!r}.")
        if self.min_aligned_variants < 2:
            raise ValueError("min_aligned_variants must be >= 2.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mr_p_threshold": float(self.mr_p_threshold),
            "strong_mr_p_threshold": float(self.strong_mr_p_threshold),
            "pp34_min_support": float(self.pp34_min_support),
            "shared_pp_h4_threshold": float(self.shared_pp_h4_threshold),
            "shared_rho_threshold": float(self.shared_rho_threshold),
            "distinct_pp_h3_threshold": float(self.distinct_pp_h3_threshold),
            "distinct_rho_max_threshold": float(self.distinct_rho_max_threshold),
            "min_aligned_variants": int(self.min_aligned_variants),
        }


@dataclass(frozen=True)
class MRColocDisagreementReport:
    """Auditable MR-versus-colocalization classification report (COLOC-03)."""

    relationship: MRColocRelationship
    mr_p: float | None
    mr_beta: float | None
    pp_h3: float | None
    pp_h4: float | None
    pp34: float | None
    rho_4_given_34: Lifted[float]
    weak_joint_posterior_guard_triggered: bool
    rationale: str
    policy: DisagreementPolicy

    def to_dict(self) -> dict[str, Any]:
        return {
            "relationship": self.relationship.value,
            "relationship_name": self.relationship.name,
            "mr_p": None if self.mr_p is None else float(self.mr_p),
            "mr_beta": None if self.mr_beta is None else float(self.mr_beta),
            "pp_h3": None if self.pp_h3 is None else float(self.pp_h3),
            "pp_h4": None if self.pp_h4 is None else float(self.pp_h4),
            "pp34": None if self.pp34 is None else float(self.pp34),
            "rho_4_given_34": self.rho_4_given_34.to_dict(),
            "weak_joint_posterior_guard_triggered": bool(self.weak_joint_posterior_guard_triggered),
            "rationale": self.rationale,
            "policy": self.policy.to_dict(),
        }


def classify_mr_coloc_disagreement(
    *,
    mr_p: float | None,
    pp_h3: float | None,
    pp_h4: float | None,
    mr_beta: float | None = None,
    completeness: DenseLocusCompletenessCertificate | None = None,
    n_aligned_variants: int | None = None,
    heterogeneous_signals: bool = False,
    model_identifiable: bool = True,
    policy: DisagreementPolicy | None = None,
) -> MRColocDisagreementReport:
    """Classify the relationship between MR association and colocalization posteriors (COLOC-03)."""
    pol = policy if policy is not None else DisagreementPolicy()

    if not model_identifiable:
        miss = Lifted.missing(
            MissingReason.INVALID_COVARIANCE,
            sheet_ref="COLOC-03",
            detail="Colocalization model is unidentifiable.",
            state=ObservationState.INVALID,
        )
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.MODEL_UNIDENTIFIABLE,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=pp_h3,
            pp_h4=pp_h4,
            pp34=None,
            rho_4_given_34=miss,
            weak_joint_posterior_guard_triggered=False,
            rationale="Model marked unidentifiable; MR-colocalization comparison withheld.",
            policy=pol,
        )

    coverage_failed = False
    cov_reason = ""
    if completeness is not None and not completeness.is_identifiable:
        coverage_failed = True
        cov_reason = (
            f"Regional completeness={completeness.regional_completeness} "
            f"(aligned={completeness.n_aligned_variants}, issues={list(completeness.issues)})."
        )
    elif n_aligned_variants is not None and n_aligned_variants < pol.min_aligned_variants:
        coverage_failed = True
        cov_reason = f"Only {n_aligned_variants} aligned variants (< {pol.min_aligned_variants} required)."

    if coverage_failed:
        pp34_val = (
            float(pp_h3 + pp_h4)
            if (pp_h3 is not None and pp_h4 is not None and math.isfinite(pp_h3) and math.isfinite(pp_h4))
            else None
        )
        miss_cov = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="COLOC-05",
            detail=cov_reason,
            state=ObservationState.UNDERPOWERED,
        )
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.COVERAGE_LIMITED,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=pp_h3,
            pp_h4=pp_h4,
            pp34=pp34_val,
            rho_4_given_34=miss_cov,
            weak_joint_posterior_guard_triggered=False,
            rationale=f"Colocalization is coverage-limited: {cov_reason}",
            policy=pol,
        )

    if pp_h3 is None or pp_h4 is None or not (math.isfinite(pp_h3) and math.isfinite(pp_h4)):
        miss_na = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="COLOC-03",
            detail="Finite PP.H3 and PP.H4 posteriors are unavailable.",
            state=ObservationState.MISSING,
        )
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.MODEL_UNIDENTIFIABLE,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=pp_h3,
            pp_h4=pp_h4,
            pp34=None,
            rho_4_given_34=miss_na,
            weak_joint_posterior_guard_triggered=False,
            rationale="Finite PP.H3/PP.H4 posteriors are unavailable; locus unidentifiable.",
            policy=pol,
        )

    h3 = float(pp_h3)
    h4 = float(pp_h4)
    pp34 = h3 + h4
    weak_joint = pp34 < pol.pp34_min_support

    if weak_joint:
        rho_lifted: Lifted[float] = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="COLOC-02",
            detail=(
                f"Joint posterior PP34={pp34:.4f} < {pol.pp34_min_support:.2f}; "
                "conditional H4 share is guarded against misinterpretation (E103-10)."
            ),
            metrics={"pp34": pp34, "pp34_min_support": pol.pp34_min_support},
            state=ObservationState.UNDERPOWERED,
        )
    else:
        rho_lifted = Lifted.observed(float(h4 / pp34))

    if heterogeneous_signals:
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.HETEROGENEOUS_SIGNALS,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=h3,
            pp_h4=h4,
            pp34=pp34,
            rho_4_given_34=rho_lifted,
            weak_joint_posterior_guard_triggered=weak_joint,
            rationale="Multiple heterogeneous or conflicting signals detected across locus fine-mapping.",
            policy=pol,
        )

    if weak_joint:
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.INSUFFICIENT_JOINT_SUPPORT,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=h3,
            pp_h4=h4,
            pp34=pp34,
            rho_4_given_34=rho_lifted,
            weak_joint_posterior_guard_triggered=True,
            rationale=(
                f"Joint two-trait posterior PP34={pp34:.4f} is below {pol.pp34_min_support:.2f}; "
                "insufficient joint support to claim shared or distinct signals."
            ),
            policy=pol,
        )

    rho = h4 / pp34
    if h3 >= pol.distinct_pp_h3_threshold or (h3 > h4 and rho <= pol.distinct_rho_max_threshold):
        mr_note = (
            f" despite strong MR association (p={mr_p:.3e})"
            if (mr_p is not None and math.isfinite(mr_p) and mr_p <= pol.mr_p_threshold)
            else ""
        )
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=h3,
            pp_h4=h4,
            pp34=pp34,
            rho_4_given_34=rho_lifted,
            weak_joint_posterior_guard_triggered=False,
            rationale=(
                f"Distinct causal signals supported (PP.H3={h3:.4f}, PP.H4={h4:.4f}, "
                f"rho_4|34={rho:.4f}){mr_note}."
            ),
            policy=pol,
        )

    if h4 >= pol.shared_pp_h4_threshold and rho >= pol.shared_rho_threshold:
        return MRColocDisagreementReport(
            relationship=MRColocRelationship.SHARED_SIGNAL_SUPPORTED,
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=h3,
            pp_h4=h4,
            pp34=pp34,
            rho_4_given_34=rho_lifted,
            weak_joint_posterior_guard_triggered=False,
            rationale=(
                f"Shared causal signal supported (PP.H4={h4:.4f}, PP34={pp34:.4f}, "
                f"rho_4|34={rho:.4f})."
            ),
            policy=pol,
        )

    return MRColocDisagreementReport(
        relationship=MRColocRelationship.ASSOCIATION_WITHOUT_LOCALIZATION,
        mr_p=mr_p,
        mr_beta=mr_beta,
        pp_h3=h3,
        pp_h4=h4,
        pp34=pp34,
        rho_4_given_34=rho_lifted,
        weak_joint_posterior_guard_triggered=False,
        rationale=(
            f"Regional joint support present (PP34={pp34:.4f}), but shared vs distinct localization "
            f"is unresolved (PP.H3={h3:.4f}, PP.H4={h4:.4f}, rho_4|34={rho:.4f})."
        ),
        policy=pol,
    )
