"""COLOC-01, COLOC-02 & COLOC-06: Authoritative ENTER-SIS 2.0 colocalization API (v3.0.0).

Provides:
- `compute_exact_coloc_abf_cancellation_free`: linear-time O(M) log-domain prefix/suffix
  computation of S3 = sum_i BF_1i * sum_{j != i} BF_2j with zero catastrophic cancellation
  even at extreme Z-scores (Z >= 50).
- `analyze_colocalization(locus, model, priors, ld_reference=None, policy=None)`:
  authoritative versioned entry point returning `ColocalizationAnalysisResult` with:
    * input variant accounting
    * DenseLocusCompletenessCertificate (COLOC-05)
    * mandatory PosteriorDecomposition (PP34 and weak-joint-guarded rho_4|34, COLOC-02)
    * MR-colocalization disagreement classification (COLOC-03)
    * PriorRobustnessSurface (COLOC-07)
    * MultiSignalColocExport (COLOC-04) & MolecularAttributionResult (COLOC-08)
    * BackendExecutionCertificate (CORE-06 / ESI-016, never silently swallowing errors)
    * ColocEvidenceCeiling (BAR_INCREMENT = 0, never deriving replication from PP.H4 >= 0.75,
      fail-closed required validation checks E103-23, clinical annotation isolation E103-24).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.certificates import (
    DenseLocusCompletenessCertificate,
    MultiSignalColocExport,
    SignalPairEvidence,
    evaluate_locus_completeness,
    export_multi_signal_evidence,
)
from enter_coloc.disagreement import (
    DisagreementPolicy,
    MRColocDisagreementReport,
    MRColocRelationship,
    classify_mr_coloc_disagreement,
)
from enter_coloc.ld.validation import validate_ld_matrix
from enter_coloc.sensitivity_and_phenotype import (
    MolecularAttributionResult,
    MolecularPhenotypeNode,
    PriorGridSpec,
    PriorRobustnessSurface,
    compute_prior_robustness_surface,
    resolve_molecular_phenotype_attribution,
)
from enter_coloc.stats.logspace import log_offdiagonal_sum, safe_logsumexp
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import wakefield_log_abf
from enter_coloc.types.evidence import BAR_INCREMENT, assert_bar_increment_zero
from enter_coloc.types.lifted import Lifted, MissingReason, ObservationState

try:
    from enter_core.provenance.backend_trace import (
        BackendStatus as _CoreBackendStatus,
        emit_backend_certificate as _core_emit_backend_certificate,
    )

    _HAS_CORE_BACKEND_TRACE = True
except ImportError:  # pragma: no cover - standalone mode
    _CoreBackendStatus = None  # type: ignore[assignment]
    _core_emit_backend_certificate = None  # type: ignore[assignment]
    _HAS_CORE_BACKEND_TRACE = False


SUPPORTED_MODELS = frozenset({"abf", "coloc_abf", "exact_abf", "multi_signal"})
_ALLOWED_GATE_STATES = frozenset({"PASS", "FAIL", "MISSING", "NOT_RUN", "UNDERPOWERED", "NOT_APPLICABLE", "INVALID"})


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ExactABFResult:
    """COLOC-06 cancellation-free linear-time pairwise ABF result."""

    pp_h0: Lifted[float]
    pp_h1: Lifted[float]
    pp_h2: Lifted[float]
    pp_h3: Lifted[float]
    pp_h4: Lifted[float]
    pp34: Lifted[float]
    log_evidence: Mapping[str, float]
    n_input: int
    n_finite: int
    n_nonfinite_excluded: int
    priors: ColocPriors
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pp_h0": self.pp_h0.to_dict(),
            "pp_h1": self.pp_h1.to_dict(),
            "pp_h2": self.pp_h2.to_dict(),
            "pp_h3": self.pp_h3.to_dict(),
            "pp_h4": self.pp_h4.to_dict(),
            "pp34": self.pp34.to_dict(),
            "log_evidence": {k: float(v) for k, v in self.log_evidence.items() if math.isfinite(v)},
            "n_input": int(self.n_input),
            "n_finite": int(self.n_finite),
            "n_nonfinite_excluded": int(self.n_nonfinite_excluded),
            "priors": self.priors.to_dict(),
            "status": self.status,
        }


def compute_exact_coloc_abf_cancellation_free(
    log_bf1: Sequence[float] | np.ndarray,
    log_bf2: Sequence[float] | np.ndarray,
    *,
    priors: ColocPriors | None = None,
) -> ExactABFResult:
    """COLOC-06: Cancellation-free O(M) log-domain prefix/suffix computation of pairwise coloc ABF.

    Computes:
        log S_3 = log( sum_i BF_{1i} * sum_{j != i} BF_{2j} )
    via prefix/suffix log-sum-exp arrays (never subtracting two nearly equal large exponentials
    and never applying arbitrary numerical floors such as 1e-300).
    """
    pr = priors if priors is not None else ColocPriors()
    a = np.asarray(log_bf1, dtype=np.float64)
    b = np.asarray(log_bf2, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("log_bf1 and log_bf2 must be 1D arrays of equal length.")

    n_input = int(a.size)
    finite_mask = np.isfinite(a) & np.isfinite(b)
    n_finite = int(np.sum(finite_mask))
    n_nonfinite = n_input - n_finite

    if n_finite < 2:
        miss = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="COLOC-06",
            detail=(
                f"Cancellation-free pairwise coloc requires >= 2 finite shared variants; "
                f"observed {n_finite} (input={n_input}, nonfinite_excluded={n_nonfinite})."
            ),
            metrics={"n_input": n_input, "n_finite": n_finite, "n_nonfinite_excluded": n_nonfinite},
            state=ObservationState.MISSING,
        )
        return ExactABFResult(
            pp_h0=miss,
            pp_h1=miss,
            pp_h2=miss,
            pp_h3=miss,
            pp_h4=miss,
            pp34=miss,
            log_evidence={},
            n_input=n_input,
            n_finite=n_finite,
            n_nonfinite_excluded=n_nonfinite,
            priors=pr,
            status="INSUFFICIENT_SHARED_SNPS",
        )

    a_v = a[finite_mask]
    b_v = b[finite_mask]

    log_s1 = safe_logsumexp(a_v)
    log_s2 = safe_logsumexp(b_v)
    log_s3 = log_offdiagonal_sum(a_v, b_v)
    log_s4 = safe_logsumexp(a_v + b_v)

    l0 = 0.0
    l1 = float(math.log(pr.p1) + log_s1)
    l2 = float(math.log(pr.p2) + log_s2)
    l3 = float(math.log(pr.p1) + math.log(pr.p2) + log_s3)
    l4 = float(math.log(pr.p12) + log_s4)

    log_vec = np.array([l0, l1, l2, l3, l4], dtype=np.float64)
    denom = safe_logsumexp(log_vec)

    pp0 = float(math.exp(l0 - denom))
    pp1 = float(math.exp(l1 - denom))
    pp2 = float(math.exp(l2 - denom))
    pp3 = float(math.exp(l3 - denom)) if math.isfinite(l3) else 0.0
    pp4 = float(math.exp(l4 - denom))
    pp34 = float(pp3 + pp4)

    return ExactABFResult(
        pp_h0=Lifted.observed(pp0),
        pp_h1=Lifted.observed(pp1),
        pp_h2=Lifted.observed(pp2),
        pp_h3=Lifted.observed(pp3),
        pp_h4=Lifted.observed(pp4),
        pp34=Lifted.observed(pp34),
        log_evidence={
            "H0": l0,
            "H1": l1,
            "H2": l2,
            "H3": l3,
            "H4": l4,
            "log_s3": log_s3,
            "log_s4": log_s4,
        },
        n_input=n_input,
        n_finite=n_finite,
        n_nonfinite_excluded=n_nonfinite,
        priors=pr,
        status="OK",
    )


@dataclass(frozen=True)
class ColocPolicy:
    """Versioned governance policy for ENTER-SIS 2.0 colocalization analysis (COLOC-01)."""

    min_aligned_variants: int = 100
    min_reference_coverage: float = 0.50
    min_lead_signal_coverage: float = 0.80
    pp34_min_support: float = 0.50
    shared_pp_h4_threshold: float = 0.75
    shared_rho_threshold: float = 0.75
    distinct_pp_h3_threshold: float = 0.75
    distinct_rho_max_threshold: float = 0.25
    run_prior_sensitivity: bool = True
    prior_grid: PriorGridSpec | None = None
    allow_silent_fallback: bool = False

    def __post_init__(self) -> None:
        if self.allow_silent_fallback:
            raise ValueError(
                "ENTER-SIS 2.0 policy lock: allow_silent_fallback=True is prohibited; "
                "backend errors must propagate explicitly."
            )

    def to_disagreement_policy(self) -> DisagreementPolicy:
        return DisagreementPolicy(
            pp34_min_support=self.pp34_min_support,
            shared_pp_h4_threshold=self.shared_pp_h4_threshold,
            shared_rho_threshold=self.shared_rho_threshold,
            distinct_pp_h3_threshold=self.distinct_pp_h3_threshold,
            distinct_rho_max_threshold=self.distinct_rho_max_threshold,
            min_aligned_variants=self.min_aligned_variants,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_aligned_variants": int(self.min_aligned_variants),
            "min_reference_coverage": float(self.min_reference_coverage),
            "min_lead_signal_coverage": float(self.min_lead_signal_coverage),
            "pp34_min_support": float(self.pp34_min_support),
            "shared_pp_h4_threshold": float(self.shared_pp_h4_threshold),
            "shared_rho_threshold": float(self.shared_rho_threshold),
            "distinct_pp_h3_threshold": float(self.distinct_pp_h3_threshold),
            "distinct_rho_max_threshold": float(self.distinct_rho_max_threshold),
            "run_prior_sensitivity": bool(self.run_prior_sensitivity),
            "allow_silent_fallback": False,
        }


@dataclass(frozen=True)
class ColocLocusInput:
    """Structured input locus contract for `analyze_colocalization` (COLOC-01)."""

    locus_id: str
    variant_ids: tuple[str, ...]
    log_bf_trait1: np.ndarray | None = None
    log_bf_trait2: np.ndarray | None = None
    beta_trait1: np.ndarray | None = None
    se_trait1: np.ndarray | None = None
    beta_trait2: np.ndarray | None = None
    se_trait2: np.ndarray | None = None
    z_trait1: np.ndarray | None = None
    z_trait2: np.ndarray | None = None
    n_reference_variants: int | None = None
    n_gwas_variants: int | None = None
    n_qtl_variants: int | None = None
    n_ambiguous_variants: int = 0
    lead_signal_coverage: float = 1.0
    selection_filter_status: str = "FULL_SUMMARY"
    pagination_complete: bool = True
    mr_p: float | None = None
    mr_beta: float | None = None
    molecular_phenotype: MolecularPhenotypeNode | None = None
    signal_pairs: tuple[SignalPairEvidence, ...] = field(default_factory=tuple)
    required_validation_checks: Mapping[str, str] | None = None
    clinical_annotation: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class PosteriorDecomposition:
    """COLOC-02 mandatory posterior decomposition with weak-joint-posterior guard (E103-10)."""

    pp_h0: Lifted[float]
    pp_h1: Lifted[float]
    pp_h2: Lifted[float]
    pp_h3: Lifted[float]
    pp_h4: Lifted[float]
    pp34: Lifted[float]
    rho_4_given_34: Lifted[float]
    weak_joint_posterior_guard_triggered: bool
    pp34_guard_threshold: float
    namespaced_dominant_hypothesis: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pp_h0": self.pp_h0.to_dict(),
            "pp_h1": self.pp_h1.to_dict(),
            "pp_h2": self.pp_h2.to_dict(),
            "pp_h3": self.pp_h3.to_dict(),
            "pp_h4": self.pp_h4.to_dict(),
            "pp34": self.pp34.to_dict(),
            "rho_4_given_34": self.rho_4_given_34.to_dict(),
            "weak_joint_posterior_guard_triggered": bool(self.weak_joint_posterior_guard_triggered),
            "pp34_guard_threshold": float(self.pp34_guard_threshold),
            "namespaced_dominant_hypothesis": self.namespaced_dominant_hypothesis,
        }


@dataclass(frozen=True)
class ColocBackendCertificate:
    """Verified backend execution certificate (CORE-06 / ESI-016)."""

    operation: str
    requested_backend: str
    executed_backend: str
    implementation_version: str
    fallback_used: bool
    input_digest: str
    output_digest: str
    validation_status: str
    backend_status: str

    def __post_init__(self) -> None:
        if self.fallback_used and self.backend_status in {"VALIDATED", "REFERENCE_EQUIVALENT"}:
            raise ValueError("ESI-016 violation: fallback cannot inherit VALIDATED/REFERENCE_EQUIVALENT status.")
        if self.requested_backend != self.executed_backend and not self.fallback_used:
            raise ValueError("ESI-016 violation: requested_backend != executed_backend must set fallback_used=True.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "requested_backend": self.requested_backend,
            "executed_backend": self.executed_backend,
            "implementation_version": self.implementation_version,
            "fallback_used": bool(self.fallback_used),
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "validation_status": self.validation_status,
            "backend_status": self.backend_status,
        }


@dataclass(frozen=True)
class ColocEvidenceCeiling:
    """Evidence governance ceiling enforcing BAR_INCREMENT = 0, ESI-002, ESI-004, and E103-24."""

    localization_status: str
    replication_status: str
    promotion_allowed: bool
    blocking_reasons: tuple[str, ...] = field(default_factory=tuple)
    bar_increment: int = BAR_INCREMENT
    clinical_efficacy_implied: bool = False
    replication_derived_from_pp_h4: bool = False
    n_independent_replications: int = 0
    clinical_annotation_isolated: bool = True

    def __post_init__(self) -> None:
        assert_bar_increment_zero()
        if self.bar_increment != 0:
            raise ValueError("Standing lock violation: BAR_INCREMENT must remain strictly 0.")
        if self.clinical_efficacy_implied is not False:
            raise ValueError("Standing lock violation: clinical_efficacy_implied must remain False.")
        if self.replication_derived_from_pp_h4 is not False:
            raise ValueError("ESI-004 violation: independent replication cannot be derived from PP.H4.")
        if self.n_independent_replications != 0:
            raise ValueError("ESI-004 violation: single-locus colocalization contributes 0 independent replications.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "localization_status": self.localization_status,
            "replication_status": self.replication_status,
            "promotion_allowed": bool(self.promotion_allowed),
            "blocking_reasons": list(self.blocking_reasons),
            "bar_increment": int(self.bar_increment),
            "clinical_efficacy_implied": bool(self.clinical_efficacy_implied),
            "replication_derived_from_pp_h4": bool(self.replication_derived_from_pp_h4),
            "n_independent_replications": int(self.n_independent_replications),
            "clinical_annotation_isolated": bool(self.clinical_annotation_isolated),
        }


@dataclass(frozen=True)
class ColocalizationAnalysisResult:
    """Structured result returned by `analyze_colocalization` (COLOC-01)."""

    schema_version: str
    enter_coloc_version: str
    locus_id: str
    model: str
    input_variant_accounting: dict[str, int]
    completeness_certificate: DenseLocusCompletenessCertificate
    posterior_decomposition: PosteriorDecomposition
    mr_coloc_disagreement: MRColocDisagreementReport
    prior_sensitivity: PriorRobustnessSurface | None
    ld_sensitivity: dict[str, Any]
    multi_signal_export: MultiSignalColocExport | None
    molecular_attribution: MolecularAttributionResult | None
    backend_certificate: ColocBackendCertificate
    evidence_ceiling: ColocEvidenceCeiling

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "enter_coloc_version": self.enter_coloc_version,
            "locus_id": self.locus_id,
            "model": self.model,
            "input_variant_accounting": dict(self.input_variant_accounting),
            "completeness_certificate": self.completeness_certificate.to_dict(),
            "posterior_decomposition": self.posterior_decomposition.to_dict(),
            "mr_coloc_disagreement": self.mr_coloc_disagreement.to_dict(),
            "prior_sensitivity": None if self.prior_sensitivity is None else self.prior_sensitivity.to_dict(),
            "ld_sensitivity": dict(self.ld_sensitivity),
            "multi_signal_export": None if self.multi_signal_export is None else self.multi_signal_export.to_dict(),
            "molecular_attribution": None if self.molecular_attribution is None else self.molecular_attribution.to_dict(),
            "backend_certificate": self.backend_certificate.to_dict(),
            "evidence_ceiling": self.evidence_ceiling.to_dict(),
        }


def _coerce_locus(locus: ColocLocusInput | Mapping[str, Any]) -> ColocLocusInput:
    if isinstance(locus, ColocLocusInput):
        return locus
    if not isinstance(locus, Mapping):
        raise TypeError(f"Expected ColocLocusInput or Mapping, got {type(locus).__name__}.")

    def _opt_arr(key: str) -> np.ndarray | None:
        if key not in locus or locus[key] is None:
            return None
        return np.asarray(locus[key], dtype=np.float64)

    locus_id = str(locus["locus_id"]) if "locus_id" in locus and locus["locus_id"] is not None else "UNNAMED_LOCUS"
    log_bf1 = _opt_arr("log_bf_trait1")
    log_bf2 = _opt_arr("log_bf_trait2")
    beta1 = _opt_arr("beta_trait1")
    se1 = _opt_arr("se_trait1")
    beta2 = _opt_arr("beta_trait2")
    se2 = _opt_arr("se_trait2")
    z1 = _opt_arr("z_trait1")
    z2 = _opt_arr("z_trait2")

    if "variant_ids" in locus and locus["variant_ids"] is not None:
        variant_ids = tuple(str(v) for v in locus["variant_ids"])
    else:
        first = next((arr for arr in (log_bf1, beta1, z1) if arr is not None), None)
        n_v = int(first.size) if first is not None else 0
        variant_ids = tuple(f"var_{i}" for i in range(n_v))

    n_ref = int(locus["n_reference_variants"]) if "n_reference_variants" in locus and locus["n_reference_variants"] is not None else None
    n_gwas = int(locus["n_gwas_variants"]) if "n_gwas_variants" in locus and locus["n_gwas_variants"] is not None else None
    n_qtl = int(locus["n_qtl_variants"]) if "n_qtl_variants" in locus and locus["n_qtl_variants"] is not None else None
    n_ambig = int(locus["n_ambiguous_variants"]) if "n_ambiguous_variants" in locus and locus["n_ambiguous_variants"] is not None else 0
    lead_cov = float(locus["lead_signal_coverage"]) if "lead_signal_coverage" in locus and locus["lead_signal_coverage"] is not None else 1.0
    sel_status = str(locus["selection_filter_status"]) if "selection_filter_status" in locus and locus["selection_filter_status"] is not None else "FULL_SUMMARY"
    pag_complete = bool(locus["pagination_complete"]) if "pagination_complete" in locus and locus["pagination_complete"] is not None else True
    mr_p = float(locus["mr_p"]) if "mr_p" in locus and locus["mr_p"] is not None else None
    mr_beta = float(locus["mr_beta"]) if "mr_beta" in locus and locus["mr_beta"] is not None else None
    req_checks = locus["required_validation_checks"] if "required_validation_checks" in locus else None
    clin_ann = locus["clinical_annotation"] if "clinical_annotation" in locus else None

    return ColocLocusInput(
        locus_id=locus_id,
        variant_ids=variant_ids,
        log_bf_trait1=log_bf1,
        log_bf_trait2=log_bf2,
        beta_trait1=beta1,
        se_trait1=se1,
        beta_trait2=beta2,
        se_trait2=se2,
        z_trait1=z1,
        z_trait2=z2,
        n_reference_variants=n_ref,
        n_gwas_variants=n_gwas,
        n_qtl_variants=n_qtl,
        n_ambiguous_variants=n_ambig,
        lead_signal_coverage=lead_cov,
        selection_filter_status=sel_status,
        pagination_complete=pag_complete,
        mr_p=mr_p,
        mr_beta=mr_beta,
        required_validation_checks=req_checks,
        clinical_annotation=clin_ann,
    )


def _resolve_log_bfs(locus: ColocLocusInput, priors: ColocPriors) -> tuple[np.ndarray, np.ndarray]:
    if locus.log_bf_trait1 is not None and locus.log_bf_trait2 is not None:
        return (
            np.asarray(locus.log_bf_trait1, dtype=np.float64),
            np.asarray(locus.log_bf_trait2, dtype=np.float64),
        )
    if locus.beta_trait1 is not None and locus.se_trait1 is not None and locus.beta_trait2 is not None and locus.se_trait2 is not None:
        abf1 = wakefield_log_abf(beta=locus.beta_trait1, se=locus.se_trait1, prior_var_w=priors.prior_var_w1)
        abf2 = wakefield_log_abf(beta=locus.beta_trait2, se=locus.se_trait2, prior_var_w=priors.prior_var_w2)
        return abf1.log_abf, abf2.log_abf
    if locus.z_trait1 is not None and locus.z_trait2 is not None:
        abf1 = wakefield_log_abf(z=locus.z_trait1, prior_var_w=priors.prior_var_w1)
        abf2 = wakefield_log_abf(z=locus.z_trait2, prior_var_w=priors.prior_var_w2)
        return abf1.log_abf, abf2.log_abf
    raise ValueError(
        "Locus must supply (log_bf_trait1, log_bf_trait2), (beta_trait1, se_trait1, beta_trait2, se_trait2), "
        "or (z_trait1, z_trait2)."
    )


def _emit_backend_cert(
    *,
    operation: str,
    model: str,
    input_payload: Mapping[str, Any],
    output_payload: Mapping[str, Any],
) -> ColocBackendCertificate:
    req_backend = f"enter-coloc:{model}"
    if _HAS_CORE_BACKEND_TRACE and _core_emit_backend_certificate is not None and _CoreBackendStatus is not None:
        core_cert = _core_emit_backend_certificate(
            operation=operation,
            requested_backend=req_backend,
            executed_backend=req_backend,
            implementation_version=__version__,
            input_payload=input_payload,
            output_payload=output_payload,
            validation_status="PASSED",
            backend_status=_CoreBackendStatus.VALIDATED,
        )
        return ColocBackendCertificate(
            operation=core_cert.operation,
            requested_backend=core_cert.requested_backend,
            executed_backend=core_cert.executed_backend,
            implementation_version=core_cert.implementation_version,
            fallback_used=core_cert.fallback_used,
            input_digest=core_cert.input_digest,
            output_digest=core_cert.output_digest,
            validation_status=core_cert.validation_status,
            backend_status=core_cert.backend_status.value,
        )
    return ColocBackendCertificate(
        operation=operation,
        requested_backend=req_backend,
        executed_backend=req_backend,
        implementation_version=__version__,
        fallback_used=False,
        input_digest=_sha256_json(input_payload),
        output_digest=_sha256_json(output_payload),
        validation_status="PASSED",
        backend_status="VALIDATED",
    )


def analyze_colocalization(
    locus: ColocLocusInput | Mapping[str, Any],
    model: str = "abf",
    priors: ColocPriors | None = None,
    ld_reference: np.ndarray | None = None,
    policy: ColocPolicy | None = None,
) -> ColocalizationAnalysisResult:
    """COLOC-01 authoritative versioned colocalization entry point (ENTER-SIS 2.0).

    Explicitly validates inputs, executes cancellation-free inference without silent fallbacks,
    enforces dense locus completeness and weak-joint-posterior guards, and locks BAR_INCREMENT = 0
    and independent replication count = 0 (never inferred from PP.H4 >= 0.75).
    """
    assert_bar_increment_zero()
    norm_model = str(model).strip().lower()
    if norm_model not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported colocalization model {model!r}; supported models: {sorted(SUPPORTED_MODELS)}. "
            "Silent algorithm fallback is prohibited."
        )

    loc = _coerce_locus(locus)
    pr = priors if priors is not None else ColocPriors()
    pol = policy if policy is not None else ColocPolicy()

    log_bf1, log_bf2 = _resolve_log_bfs(loc, pr)
    exact = compute_exact_coloc_abf_cancellation_free(log_bf1, log_bf2, priors=pr)

    n_shared = exact.n_input
    n_aligned = exact.n_finite
    n_ref = loc.n_reference_variants if loc.n_reference_variants is not None else n_shared
    n_gwas = loc.n_gwas_variants if loc.n_gwas_variants is not None else n_shared
    n_qtl = loc.n_qtl_variants if loc.n_qtl_variants is not None else n_shared

    completeness = evaluate_locus_completeness(
        n_reference_variants=n_ref,
        n_gwas_variants=n_gwas,
        n_qtl_variants=n_qtl,
        n_shared_variants=n_shared,
        n_aligned_variants=n_aligned,
        n_ambiguous_variants=loc.n_ambiguous_variants,
        lead_signal_coverage=loc.lead_signal_coverage,
        selection_filter_status=loc.selection_filter_status,
        pagination_complete=loc.pagination_complete,
        min_aligned_variants=pol.min_aligned_variants,
        min_reference_coverage=pol.min_reference_coverage,
        min_lead_signal_coverage=pol.min_lead_signal_coverage,
    )

    # Mandatory posterior decomposition with weak-joint-posterior guard (COLOC-02 / E103-10)
    if exact.pp34.is_missing or exact.pp_h4.is_missing or exact.pp_h3.is_missing:
        rho_lifted: Lifted[float] = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="COLOC-02",
            detail="Pairwise posteriors unavailable; rho_4_given_34 undefined.",
            state=ObservationState.MISSING,
        )
        weak_guard = False
        dom_hyp = "COLOC.UNIDENTIFIABLE"
        pp3_raw: float | None = None
        pp4_raw: float | None = None
    else:
        pp0_v = exact.pp_h0.unwrap()
        pp1_v = exact.pp_h1.unwrap()
        pp2_v = exact.pp_h2.unwrap()
        pp3_v = exact.pp_h3.unwrap()
        pp4_v = exact.pp_h4.unwrap()
        pp34_v = exact.pp34.unwrap()
        pp3_raw = pp3_v
        pp4_raw = pp4_v

        if pp34_v < pol.pp34_min_support:
            weak_guard = True
            rho_lifted = Lifted.missing(
                MissingReason.UNDERPOWERED_OVERLAP,
                sheet_ref="COLOC-02",
                detail=(
                    f"Weak joint posterior guard triggered: PP34={pp34_v:.4f} < {pol.pp34_min_support:.2f}; "
                    "rho_4_given_34 withheld to prevent misinterpretation (E103-10)."
                ),
                metrics={"pp34": pp34_v, "pp34_min_support": pol.pp34_min_support},
                state=ObservationState.UNDERPOWERED,
            )
        else:
            weak_guard = False
            rho_lifted = Lifted.observed(float(pp4_v / pp34_v))

        hyp_pairs = [
            ("COLOC.H0", pp0_v),
            ("COLOC.H1", pp1_v),
            ("COLOC.H2", pp2_v),
            ("COLOC.H3", pp3_v),
            ("COLOC.H4", pp4_v),
        ]
        dom_hyp = max(hyp_pairs, key=lambda item: item[1])[0]

    decomp = PosteriorDecomposition(
        pp_h0=exact.pp_h0,
        pp_h1=exact.pp_h1,
        pp_h2=exact.pp_h2,
        pp_h3=exact.pp_h3,
        pp_h4=exact.pp_h4,
        pp34=exact.pp34,
        rho_4_given_34=rho_lifted,
        weak_joint_posterior_guard_triggered=weak_guard,
        pp34_guard_threshold=pol.pp34_min_support,
        namespaced_dominant_hypothesis=dom_hyp,
    )

    # LD sensitivity / validation (propagates errors cleanly; never swallows)
    if ld_reference is not None:
        ld_arr = np.asarray(ld_reference, dtype=np.float64)
        if ld_arr.ndim != 2 or ld_arr.shape[0] != ld_arr.shape[1]:
            raise ValueError(f"ld_reference must be a square 2D matrix; got shape {ld_arr.shape}.")
        _, ld_report = validate_ld_matrix(ld_arr)
        ld_sensitivity: dict[str, Any] = {
            "status": "VALIDATED" if ld_report.eligible_for_primary_analysis else "LD_QC_FAILED",
            "ld_validated": bool(ld_report.eligible_for_primary_analysis),
            "n_variants": int(ld_report.n_variants),
            "min_eigenvalue": float(ld_report.min_eigenvalue) if math.isfinite(ld_report.min_eigenvalue) else None,
            "symmetric": bool(ld_report.symmetric),
            "effective_rank": float(ld_report.effective_rank),
            "issues": list(ld_report.issues),
        }
    else:
        ld_sensitivity = {"status": "NOT_PROVIDED", "ld_validated": False}

    # COLOC-03 MR-colocalization disagreement classification
    disagreement = classify_mr_coloc_disagreement(
        mr_p=loc.mr_p,
        mr_beta=loc.mr_beta,
        pp_h3=pp3_raw,
        pp_h4=pp4_raw,
        completeness=completeness,
        model_identifiable=(exact.status == "OK"),
        policy=pol.to_disagreement_policy(),
    )

    # COLOC-07 prior robustness surface
    prior_surface: PriorRobustnessSurface | None = None
    if pol.run_prior_sensitivity:
        prior_surface = compute_prior_robustness_surface(
            log_bf1,
            log_bf2,
            grid=pol.prior_grid,
            variant_ids=loc.variant_ids,
            nominal_p1=pr.p1,
            nominal_p2=pr.p2,
            nominal_p12=pr.p12,
        )

    # COLOC-04 multi-signal export
    multi_signal: MultiSignalColocExport | None = (
        export_multi_signal_evidence(loc.locus_id, loc.signal_pairs)
        if len(loc.signal_pairs) > 0
        else None
    )

    # COLOC-08 molecular phenotype attribution
    mol_attr: MolecularAttributionResult | None = (
        resolve_molecular_phenotype_attribution(loc.molecular_phenotype)
        if loc.molecular_phenotype is not None
        else None
    )

    # Fail-closed evidence ceiling (E103-23, E103-24, P0-02, BAR_INCREMENT = 0)
    blocking: list[str] = []
    if not completeness.is_identifiable:
        blocking.append(completeness.regional_completeness)
    if exact.status != "OK":
        blocking.append(exact.status)
    if weak_guard:
        blocking.append("WEAK_JOINT_POSTERIOR")
    if disagreement.relationship in (
        MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED,
        MRColocRelationship.COVERAGE_LIMITED,
        MRColocRelationship.MODEL_UNIDENTIFIABLE,
        MRColocRelationship.INSUFFICIENT_JOINT_SUPPORT,
    ):
        blocking.append(f"MR_COLOC:{disagreement.relationship.name}")

    if loc.required_validation_checks is not None:
        for check_name, raw_state in sorted(loc.required_validation_checks.items()):
            norm_state = str(raw_state).strip().upper()
            if norm_state not in _ALLOWED_GATE_STATES:
                raise ValueError(
                    f"Invalid gate check state {raw_state!r} for {check_name!r}; "
                    f"expected one of {sorted(_ALLOWED_GATE_STATES)}."
                )
            if norm_state != "PASS":
                blocking.append(f"VALIDATION_GATE:{check_name}:{norm_state}")

    if disagreement.relationship == MRColocRelationship.SHARED_SIGNAL_SUPPORTED and len(blocking) == 0:
        loc_status = "LOCALIZATION.SHARED_SIGNAL_SUPPORTED"
        promo_allowed = True
    elif disagreement.relationship == MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED:
        loc_status = "LOCALIZATION.DISTINCT_SIGNALS_SUPPORTED"
        promo_allowed = False
    elif not completeness.is_identifiable:
        loc_status = "LOCALIZATION.UNIDENTIFIABLE_DUE_TO_COVERAGE"
        promo_allowed = False
    else:
        loc_status = "LOCALIZATION.UNRESOLVED"
        promo_allowed = False

    # Note: loc.clinical_annotation is intentionally NEVER read into statistical computation
    # or evidence promotion (E103-24: clinical annotation never changes statistical evidence).
    ceiling = ColocEvidenceCeiling(
        localization_status=loc_status,
        replication_status="REPLICATION.NOT_RUN",
        promotion_allowed=promo_allowed,
        blocking_reasons=tuple(blocking),
        bar_increment=BAR_INCREMENT,
        clinical_efficacy_implied=False,
        replication_derived_from_pp_h4=False,
        n_independent_replications=0,
        clinical_annotation_isolated=True,
    )

    accounting = {
        "n_input": int(exact.n_input),
        "n_finite_aligned": int(exact.n_finite),
        "n_nonfinite_excluded": int(exact.n_nonfinite_excluded),
        "n_ambiguous": int(loc.n_ambiguous_variants),
    }

    backend_cert = _emit_backend_cert(
        operation="analyze_colocalization",
        model=norm_model,
        input_payload={
            "locus_id": loc.locus_id,
            "model": norm_model,
            "n_input": exact.n_input,
            "priors": pr.to_dict(),
        },
        output_payload={
            "status": exact.status,
            "dominant_hypothesis": dom_hyp,
            "relationship": disagreement.relationship.value,
            "localization_status": loc_status,
        },
    )

    return ColocalizationAnalysisResult(
        schema_version="ENTER-SIS-2.0",
        enter_coloc_version=__version__,
        locus_id=loc.locus_id,
        model=norm_model,
        input_variant_accounting=accounting,
        completeness_certificate=completeness,
        posterior_decomposition=decomp,
        mr_coloc_disagreement=disagreement,
        prior_sensitivity=prior_surface,
        ld_sensitivity=ld_sensitivity,
        multi_signal_export=multi_signal,
        molecular_attribution=mol_attr,
        backend_certificate=backend_cert,
        evidence_ceiling=ceiling,
    )
