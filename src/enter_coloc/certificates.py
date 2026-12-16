"""COLOC-04 & COLOC-05: Dense locus completeness certificates and multi-signal evidence exports.

Implements ENTER-SIS 2.0 Section 9.4 (COLOC-04) and Section 9.5 (COLOC-05):
- DenseLocusCompletenessCertificate: accounts for reference/GWAS/QTL/shared/aligned/ambiguous
  variants, coverage ratios, selection-filter status, and API pagination completeness.
  Returns `COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE` when under-covered (E103-11).
- SignalPairEvidence & MultiSignalColocExport: standardized multi-signal colocalization export
  that strictly preserves rejected and unidentifiable signal pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from enter_coloc.types.lifted import Lifted, MissingReason, ObservationState


COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE = "COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE"
PARTIAL_COVERAGE_WARNING = "PARTIAL_COVERAGE_WARNING"
REGIONAL_COMPLETENESS_COMPLETE = "COMPLETE"

_INCOMPLETE_FILTER_STATUSES = frozenset(
    {
        "SIGNIFICANT_ONLY_QTL",
        "TRUNCATED_WINDOW",
        "BUILD_MISMATCH",
        "FAILED_TABIX_SUBREGION",
        "VARIANT_ID_MISMATCH",
    }
)


@dataclass(frozen=True)
class DenseLocusCompletenessCertificate:
    """COLOC-05 dense locus completeness certificate preventing false-negative calls on sparse loci."""

    n_reference_variants: int
    n_gwas_variants: int
    n_qtl_variants: int
    n_shared_variants: int
    n_aligned_variants: int
    n_ambiguous_variants: int
    n_missing_qtl_variants: int
    n_missing_gwas_variants: int
    reference_coverage: float | None
    gwas_coverage: float | None
    qtl_coverage: float | None
    lead_signal_coverage: float
    selection_filter_status: str
    pagination_complete: bool
    regional_completeness: str
    issues: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in (
            "n_reference_variants",
            "n_gwas_variants",
            "n_qtl_variants",
            "n_shared_variants",
            "n_aligned_variants",
            "n_ambiguous_variants",
            "n_missing_qtl_variants",
            "n_missing_gwas_variants",
        ):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer; got {val!r}.")
        if not math.isfinite(self.lead_signal_coverage) or not (0.0 <= self.lead_signal_coverage <= 1.0):
            raise ValueError(f"lead_signal_coverage must lie in [0, 1]; got {self.lead_signal_coverage!r}.")
        if not isinstance(self.pagination_complete, bool):
            raise TypeError("pagination_complete must be a bool.")

    @property
    def is_identifiable(self) -> bool:
        return self.regional_completeness != COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_reference_variants": int(self.n_reference_variants),
            "n_gwas_variants": int(self.n_gwas_variants),
            "n_qtl_variants": int(self.n_qtl_variants),
            "n_shared_variants": int(self.n_shared_variants),
            "n_aligned_variants": int(self.n_aligned_variants),
            "n_ambiguous_variants": int(self.n_ambiguous_variants),
            "n_missing_qtl_variants": int(self.n_missing_qtl_variants),
            "n_missing_gwas_variants": int(self.n_missing_gwas_variants),
            "reference_coverage": None if self.reference_coverage is None else float(self.reference_coverage),
            "gwas_coverage": None if self.gwas_coverage is None else float(self.gwas_coverage),
            "qtl_coverage": None if self.qtl_coverage is None else float(self.qtl_coverage),
            "lead_signal_coverage": float(self.lead_signal_coverage),
            "selection_filter_status": str(self.selection_filter_status),
            "pagination_complete": bool(self.pagination_complete),
            "regional_completeness": str(self.regional_completeness),
            "is_identifiable": bool(self.is_identifiable),
            "issues": list(self.issues),
        }


def evaluate_locus_completeness(
    *,
    n_reference_variants: int,
    n_gwas_variants: int,
    n_qtl_variants: int,
    n_shared_variants: int,
    n_aligned_variants: int,
    n_ambiguous_variants: int = 0,
    lead_signal_coverage: float = 1.0,
    selection_filter_status: str = "FULL_SUMMARY",
    pagination_complete: bool = True,
    min_aligned_variants: int = 100,
    min_reference_coverage: float = 0.50,
    min_lead_signal_coverage: float = 0.80,
) -> DenseLocusCompletenessCertificate:
    """Evaluate regional locus coverage and emit a DenseLocusCompletenessCertificate (COLOC-05)."""
    n_missing_qtl = max(n_reference_variants - n_qtl_variants, 0)
    n_missing_gwas = max(n_reference_variants - n_gwas_variants, 0)

    ref_cov: float | None = (
        float(min(n_aligned_variants / n_reference_variants, 1.0))
        if n_reference_variants > 0
        else None
    )
    gwas_cov: float | None = (
        float(min(n_aligned_variants / n_gwas_variants, 1.0))
        if n_gwas_variants > 0
        else None
    )
    qtl_cov: float | None = (
        float(min(n_aligned_variants / n_qtl_variants, 1.0))
        if n_qtl_variants > 0
        else None
    )

    issues: list[str] = []
    unidentifiable = False

    if not pagination_complete:
        issues.append("INCOMPLETE_API_PAGINATION")
        unidentifiable = True

    norm_filter = str(selection_filter_status).strip().upper()
    if norm_filter in _INCOMPLETE_FILTER_STATUSES:
        issues.append(f"SELECTION_FILTER:{norm_filter}")
        unidentifiable = True

    if n_aligned_variants < min_aligned_variants:
        issues.append(f"INSUFFICIENT_ALIGNED_VARIANTS({n_aligned_variants}<{min_aligned_variants})")
        unidentifiable = True

    if ref_cov is not None and ref_cov < min_reference_coverage:
        issues.append(f"LOW_REFERENCE_COVERAGE({ref_cov:.4f}<{min_reference_coverage:.4f})")
        unidentifiable = True

    if lead_signal_coverage < min_lead_signal_coverage:
        issues.append(f"UNDERREPRESENTED_LEAD_SIGNAL({lead_signal_coverage:.4f}<{min_lead_signal_coverage:.4f})")
        unidentifiable = True

    if unidentifiable:
        completeness = COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE
    elif n_shared_variants > 0 and (n_ambiguous_variants / n_shared_variants) > 0.25:
        issues.append("HIGH_AMBIGUOUS_VARIANT_FRACTION")
        completeness = PARTIAL_COVERAGE_WARNING
    else:
        completeness = REGIONAL_COMPLETENESS_COMPLETE

    return DenseLocusCompletenessCertificate(
        n_reference_variants=n_reference_variants,
        n_gwas_variants=n_gwas_variants,
        n_qtl_variants=n_qtl_variants,
        n_shared_variants=n_shared_variants,
        n_aligned_variants=n_aligned_variants,
        n_ambiguous_variants=n_ambiguous_variants,
        n_missing_qtl_variants=n_missing_qtl,
        n_missing_gwas_variants=n_missing_gwas,
        reference_coverage=ref_cov,
        gwas_coverage=gwas_cov,
        qtl_coverage=qtl_cov,
        lead_signal_coverage=float(lead_signal_coverage),
        selection_filter_status=norm_filter,
        pagination_complete=bool(pagination_complete),
        regional_completeness=completeness,
        issues=tuple(issues),
    )


class SignalIdentificationStatus(str, Enum):
    """Identification outcome for an individual exposure-outcome signal pair (COLOC-04)."""

    SHARED_SUPPORTED = "SHARED_SUPPORTED"
    DISTINCT_SUPPORTED = "DISTINCT_SUPPORTED"
    AMBIGUOUS = "AMBIGUOUS"
    REJECTED_LOW_PURITY = "REJECTED_LOW_PURITY"
    UNIDENTIFIABLE_COVERAGE = "UNIDENTIFIABLE_COVERAGE"
    UNIDENTIFIABLE_LD = "UNIDENTIFIABLE_LD"
    UNIDENTIFIABLE_WEAK_JOINT = "UNIDENTIFIABLE_WEAK_JOINT"


_UNIDENTIFIABLE_OR_REJECTED = frozenset(
    {
        SignalIdentificationStatus.REJECTED_LOW_PURITY,
        SignalIdentificationStatus.UNIDENTIFIABLE_COVERAGE,
        SignalIdentificationStatus.UNIDENTIFIABLE_LD,
        SignalIdentificationStatus.UNIDENTIFIABLE_WEAK_JOINT,
    }
)


@dataclass(frozen=True)
class SignalPairEvidence:
    """COLOC-04 standardized per-signal-pair multi-signal colocalization evidence record."""

    exposure_signal_id: str
    outcome_signal_id: str
    credible_set_overlap: float
    exposure_purity: float
    outcome_purity: float
    shared_posterior: Lifted[float]
    distinct_posterior: Lifted[float]
    variant_coverage: float
    prior_stability: str
    identification_status: SignalIdentificationStatus
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("credible_set_overlap", "exposure_purity", "outcome_purity", "variant_coverage"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be finite in [0, 1]; got {val!r}.")

    @property
    def is_identifiable(self) -> bool:
        return self.identification_status not in _UNIDENTIFIABLE_OR_REJECTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "exposure_signal_id": self.exposure_signal_id,
            "outcome_signal_id": self.outcome_signal_id,
            "credible_set_overlap": float(self.credible_set_overlap),
            "exposure_purity": float(self.exposure_purity),
            "outcome_purity": float(self.outcome_purity),
            "shared_posterior": self.shared_posterior.to_dict(),
            "distinct_posterior": self.distinct_posterior.to_dict(),
            "variant_coverage": float(self.variant_coverage),
            "prior_stability": self.prior_stability,
            "identification_status": self.identification_status.value,
            "is_identifiable": bool(self.is_identifiable),
            "rejection_reason": self.rejection_reason,
        }


def build_signal_pair_evidence(
    *,
    exposure_signal_id: str,
    outcome_signal_id: str,
    credible_set_overlap: float,
    exposure_purity: float,
    outcome_purity: float,
    shared_posterior: float | Lifted[float] | None,
    distinct_posterior: float | Lifted[float] | None,
    variant_coverage: float,
    prior_stability: str = "NOT_EVALUATED",
    min_purity: float = 0.50,
    min_coverage: float = 0.50,
    pp34_min_support: float = 0.50,
    shared_threshold: float = 0.75,
    distinct_threshold: float = 0.75,
    ld_valid: bool = True,
) -> SignalPairEvidence:
    """Construct a SignalPairEvidence record preserving rejected and unidentifiable states."""

    def _lift(val: float | Lifted[float] | None, reason: MissingReason, detail: str) -> Lifted[float]:
        if isinstance(val, Lifted):
            return val
        if val is None or not math.isfinite(float(val)):
            return Lifted.missing(reason, sheet_ref="COLOC-04", detail=detail, state=ObservationState.MISSING)
        return Lifted.observed(float(val))

    if not ld_valid:
        miss_ld = Lifted.missing(
            MissingReason.RANK_DEFICIENT_LD,
            sheet_ref="COLOC-04",
            detail="Reference LD failed compatibility audit for signal pair.",
            state=ObservationState.INVALID,
        )
        return SignalPairEvidence(
            exposure_signal_id=exposure_signal_id,
            outcome_signal_id=outcome_signal_id,
            credible_set_overlap=credible_set_overlap,
            exposure_purity=exposure_purity,
            outcome_purity=outcome_purity,
            shared_posterior=miss_ld,
            distinct_posterior=miss_ld,
            variant_coverage=variant_coverage,
            prior_stability=prior_stability,
            identification_status=SignalIdentificationStatus.UNIDENTIFIABLE_LD,
            rejection_reason="Reference LD compatibility failed",
        )

    if variant_coverage < min_coverage:
        miss_cov = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="COLOC-04",
            detail=f"Signal pair variant coverage {variant_coverage:.3f} < {min_coverage:.3f}.",
            state=ObservationState.UNDERPOWERED,
        )
        return SignalPairEvidence(
            exposure_signal_id=exposure_signal_id,
            outcome_signal_id=outcome_signal_id,
            credible_set_overlap=credible_set_overlap,
            exposure_purity=exposure_purity,
            outcome_purity=outcome_purity,
            shared_posterior=miss_cov,
            distinct_posterior=miss_cov,
            variant_coverage=variant_coverage,
            prior_stability=prior_stability,
            identification_status=SignalIdentificationStatus.UNIDENTIFIABLE_COVERAGE,
            rejection_reason=f"Variant coverage {variant_coverage:.3f} below threshold {min_coverage:.3f}",
        )

    sh = _lift(shared_posterior, MissingReason.NO_CREDIBLE_SET, "Missing shared posterior for signal pair.")
    di = _lift(distinct_posterior, MissingReason.NO_CREDIBLE_SET, "Missing distinct posterior for signal pair.")

    if exposure_purity < min_purity or outcome_purity < min_purity:
        return SignalPairEvidence(
            exposure_signal_id=exposure_signal_id,
            outcome_signal_id=outcome_signal_id,
            credible_set_overlap=credible_set_overlap,
            exposure_purity=exposure_purity,
            outcome_purity=outcome_purity,
            shared_posterior=sh,
            distinct_posterior=di,
            variant_coverage=variant_coverage,
            prior_stability=prior_stability,
            identification_status=SignalIdentificationStatus.REJECTED_LOW_PURITY,
            rejection_reason=f"Credible set purity below {min_purity:.2f} (exp={exposure_purity:.3f}, out={outcome_purity:.3f})",
        )

    if sh.is_missing or di.is_missing:
        return SignalPairEvidence(
            exposure_signal_id=exposure_signal_id,
            outcome_signal_id=outcome_signal_id,
            credible_set_overlap=credible_set_overlap,
            exposure_purity=exposure_purity,
            outcome_purity=outcome_purity,
            shared_posterior=sh,
            distinct_posterior=di,
            variant_coverage=variant_coverage,
            prior_stability=prior_stability,
            identification_status=SignalIdentificationStatus.UNIDENTIFIABLE_WEAK_JOINT,
            rejection_reason="Missing posterior estimates",
        )

    pp4 = sh.unwrap()
    pp3 = di.unwrap()
    pp34 = pp3 + pp4
    if pp34 < pp34_min_support:
        status = SignalIdentificationStatus.UNIDENTIFIABLE_WEAK_JOINT
        reason = f"Joint posterior PP34={pp34:.4f} < {pp34_min_support:.2f}"
    elif pp4 >= shared_threshold:
        status = SignalIdentificationStatus.SHARED_SUPPORTED
        reason = None
    elif pp3 >= distinct_threshold:
        status = SignalIdentificationStatus.DISTINCT_SUPPORTED
        reason = None
    else:
        status = SignalIdentificationStatus.AMBIGUOUS
        reason = None

    return SignalPairEvidence(
        exposure_signal_id=exposure_signal_id,
        outcome_signal_id=outcome_signal_id,
        credible_set_overlap=credible_set_overlap,
        exposure_purity=exposure_purity,
        outcome_purity=outcome_purity,
        shared_posterior=sh,
        distinct_posterior=di,
        variant_coverage=variant_coverage,
        prior_stability=prior_stability,
        identification_status=status,
        rejection_reason=reason,
    )


@dataclass(frozen=True)
class MultiSignalColocExport:
    """Standardized locus-level multi-signal export preserving all pairs (including rejected/unidentifiable)."""

    locus_id: str
    signal_pairs: tuple[SignalPairEvidence, ...]
    n_total_pairs: int
    n_identifiable_pairs: int
    n_rejected_or_unidentifiable_pairs: int
    locus_interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "locus_id": self.locus_id,
            "signal_pairs": [p.to_dict() for p in self.signal_pairs],
            "n_total_pairs": int(self.n_total_pairs),
            "n_identifiable_pairs": int(self.n_identifiable_pairs),
            "n_rejected_or_unidentifiable_pairs": int(self.n_rejected_or_unidentifiable_pairs),
            "locus_interpretation": self.locus_interpretation,
        }


def export_multi_signal_evidence(
    locus_id: str,
    signal_pairs: Sequence[SignalPairEvidence],
) -> MultiSignalColocExport:
    """Assemble a MultiSignalColocExport without dropping rejected or unidentifiable signal pairs."""
    pairs_tuple = tuple(signal_pairs)
    n_total = len(pairs_tuple)
    n_ident = sum(1 for p in pairs_tuple if p.is_identifiable)
    n_rej = n_total - n_ident

    statuses = {p.identification_status for p in pairs_tuple}
    if n_total == 0:
        interp = "NO_SIGNAL_PAIRS_EVALUATED"
    elif SignalIdentificationStatus.SHARED_SUPPORTED in statuses and SignalIdentificationStatus.DISTINCT_SUPPORTED in statuses:
        interp = "MIXED_SHARED_AND_DISTINCT_SIGNALS"
    elif SignalIdentificationStatus.SHARED_SUPPORTED in statuses:
        interp = "SHARED_SIGNAL_SUPPORTED"
    elif SignalIdentificationStatus.DISTINCT_SUPPORTED in statuses:
        interp = "DISTINCT_SIGNALS_SUPPORTED"
    elif n_ident == 0:
        interp = "ALL_PAIRS_REJECTED_OR_UNIDENTIFIABLE"
    else:
        interp = "AMBIGUOUS_MULTI_SIGNAL_LOCUS"

    return MultiSignalColocExport(
        locus_id=locus_id,
        signal_pairs=pairs_tuple,
        n_total_pairs=n_total,
        n_identifiable_pairs=n_ident,
        n_rejected_or_unidentifiable_pairs=n_rej,
        locus_interpretation=interp,
    )


def certificate_from_mapping(data: Mapping[str, Any]) -> DenseLocusCompletenessCertificate:
    """Build a DenseLocusCompletenessCertificate from a JSON/dict payload (used by CLI)."""
    n_ref = int(data["n_reference_variants"]) if "n_reference_variants" in data and data["n_reference_variants"] is not None else int(data["n_aligned_variants"])
    n_gwas = int(data["n_gwas_variants"]) if "n_gwas_variants" in data and data["n_gwas_variants"] is not None else int(data["n_aligned_variants"])
    n_qtl = int(data["n_qtl_variants"]) if "n_qtl_variants" in data and data["n_qtl_variants"] is not None else int(data["n_aligned_variants"])
    n_shared = int(data["n_shared_variants"]) if "n_shared_variants" in data and data["n_shared_variants"] is not None else int(data["n_aligned_variants"])
    n_aligned = int(data["n_aligned_variants"])
    n_ambig = int(data["n_ambiguous_variants"]) if "n_ambiguous_variants" in data and data["n_ambiguous_variants"] is not None else 0
    lead_cov = float(data["lead_signal_coverage"]) if "lead_signal_coverage" in data and data["lead_signal_coverage"] is not None else 1.0
    sel_status = str(data["selection_filter_status"]) if "selection_filter_status" in data and data["selection_filter_status"] is not None else "FULL_SUMMARY"
    pag_complete = bool(data["pagination_complete"]) if "pagination_complete" in data and data["pagination_complete"] is not None else True

    return evaluate_locus_completeness(
        n_reference_variants=n_ref,
        n_gwas_variants=n_gwas,
        n_qtl_variants=n_qtl,
        n_shared_variants=n_shared,
        n_aligned_variants=n_aligned,
        n_ambiguous_variants=n_ambig,
        lead_signal_coverage=lead_cov,
        selection_filter_status=sel_status,
        pagination_complete=pag_complete,
    )
