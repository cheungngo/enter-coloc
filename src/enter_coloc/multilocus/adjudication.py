"""Multi-locus anti-thinning, convergence-gated multi-window adjudication, and SuSiE diagnostics (enter-coloc v2.1.0)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from enter_coloc.types.lifted import Lifted, MissingReason


class DensityClass(str, Enum):
    """Variant universe density classification enforcing anti-thinning before regional promotion."""

    DENSE_UNTHINNED = "DENSE_UNTHINNED"
    DENSE_QC_FILTERED = "DENSE_QC_FILTERED"
    SPARSE_REFERENCE = "SPARSE_REFERENCE"
    SPARSE_OVERLAP = "SPARSE_OVERLAP"
    SUBSAMPLED = "SUBSAMPLED"
    LD_PRUNED = "LD_PRUNED"
    LEAD_ONLY = "LEAD_ONLY"
    UNKNOWN_UNIVERSE = "UNKNOWN_UNIVERSE"


_REGIONAL_CERT_ELIGIBLE_DENSITY: frozenset[DensityClass] = frozenset(
    {DensityClass.DENSE_UNTHINNED, DensityClass.DENSE_QC_FILTERED}
)


@dataclass(frozen=True)
class VariantUniverseAudit:
    """Complete variant-universe provenance blocking silent subsampling (E097-06)."""

    n_reference_variants: int
    n_gwas_variants: int
    n_harmonized_variants: int
    n_qc_excluded_variants: int
    n_subsampled_variants: int
    n_final_variants: int
    reference_coverage: float
    lead_variant_retention: bool
    variant_universe_hash: str
    density_class: DensityClass

    @property
    def eligible_for_regional_certification(self) -> bool:
        return self.density_class in _REGIONAL_CERT_ELIGIBLE_DENSITY and self.n_subsampled_variants == 0


def audit_variant_universe(
    *,
    n_reference_variants: int,
    n_gwas_variants: int,
    n_harmonized_variants: int,
    n_qc_excluded_variants: int = 0,
    n_subsampled_variants: int = 0,
    final_variant_ids: Sequence[str] = (),
    lead_variant_retained: bool = True,
    ld_pruned: bool = False,
) -> VariantUniverseAudit:
    """Classify variant-universe density and compute an order-sensitive universe hash."""
    n_final = len(final_variant_ids) if final_variant_ids else max(
        0, n_harmonized_variants - n_qc_excluded_variants - n_subsampled_variants
    )
    cov = (n_final / n_reference_variants) if n_reference_variants > 0 else 0.0
    u_hash = hashlib.sha256("\n".join(str(v) for v in final_variant_ids).encode("utf-8")).hexdigest()

    if n_reference_variants <= 0 or n_gwas_variants <= 0:
        dclass = DensityClass.UNKNOWN_UNIVERSE
    elif n_final <= 1:
        dclass = DensityClass.LEAD_ONLY
    elif ld_pruned:
        dclass = DensityClass.LD_PRUNED
    elif n_subsampled_variants > 0:
        dclass = DensityClass.SUBSAMPLED
    elif cov < 0.50:
        dclass = DensityClass.SPARSE_OVERLAP
    elif n_qc_excluded_variants > 0:
        dclass = DensityClass.DENSE_QC_FILTERED
    else:
        dclass = DensityClass.DENSE_UNTHINNED

    return VariantUniverseAudit(
        n_reference_variants=n_reference_variants,
        n_gwas_variants=n_gwas_variants,
        n_harmonized_variants=n_harmonized_variants,
        n_qc_excluded_variants=n_qc_excluded_variants,
        n_subsampled_variants=n_subsampled_variants,
        n_final_variants=n_final,
        reference_coverage=cov,
        lead_variant_retention=lead_variant_retained,
        variant_universe_hash=u_hash,
        density_class=dclass,
    )


class ColocBackendName(str, Enum):
    """Explicit backend labels preventing custom approximations from masquerading as reference methods."""

    R_HYPRCOLOC_REFERENCE = "R_HYPRCOLOC_REFERENCE"
    R_COLOC_ABF_REFERENCE = "R_COLOC_ABF_REFERENCE"
    R_COLOC_SUSIE_REFERENCE = "R_COLOC_SUSIE_REFERENCE"
    PY_WAKEFIELD_PAIRWISE = "PY_WAKEFIELD_PAIRWISE"
    PY_WAKEFIELD_SUBSET_MODEL = "PY_WAKEFIELD_SUBSET_MODEL"
    PY_FULL_PARTITION_MODEL = "PY_FULL_PARTITION_MODEL"
    PY_APPROXIMATION = "PY_APPROXIMATION"


class SuSiEDiagnosticFlag(str, Enum):
    """Fine-mapping diagnostic flags beyond narrow ridgeWarn checks."""

    L_SATURATION = "L_SATURATION"
    EXCESS_SINGLETON_CS = "EXCESS_SINGLETON_CS"
    SIGNAL_SPLITTING = "SIGNAL_SPLITTING"
    RIDGE_DEPENDENT_SIGNAL = "RIDGE_DEPENDENT_SIGNAL"
    LD_REFERENCE_MISMATCH = "LD_REFERENCE_MISMATCH"
    CREDIBLE_SET_INSTABILITY = "CREDIBLE_SET_INSTABILITY"


@dataclass(frozen=True)
class SuSiEFitAudit:
    """Comprehensive diagnostic audit of a single SuSiE-RSS fit."""

    converged: bool
    iterations: int
    max_L: int
    n_credible_sets: int
    n_singleton_cs: int
    estimated_s_rss: float
    ridge_lambda: float
    min_cs_purity: float | None
    flags: tuple[SuSiEDiagnosticFlag, ...]

    @property
    def passed_quality(self) -> bool:
        return (
            self.converged
            and self.n_credible_sets > 0
            and SuSiEDiagnosticFlag.LD_REFERENCE_MISMATCH not in self.flags
        )


def audit_susie_fit(
    *,
    converged: bool,
    iterations: int,
    max_L: int,
    credible_set_sizes: Sequence[int],
    estimated_s_rss: float = 0.0,
    ridge_lambda: float = 0.0,
    min_cs_purity: float | None = None,
) -> SuSiEFitAudit:
    """Flag L-saturation, excess singleton CS, ridge dependence, and LD mismatch."""
    n_cs = len(credible_set_sizes)
    n_sing = sum(1 for s in credible_set_sizes if s == 1)
    flags: list[SuSiEDiagnosticFlag] = []
    if max_L > 0 and n_cs >= max_L - 1 and n_cs >= 5:
        flags.append(SuSiEDiagnosticFlag.L_SATURATION)
    if n_sing >= 3:
        flags.append(SuSiEDiagnosticFlag.EXCESS_SINGLETON_CS)
    if estimated_s_rss > 0.25:
        flags.append(SuSiEDiagnosticFlag.LD_REFERENCE_MISMATCH)
    if ridge_lambda > 0.05:
        flags.append(SuSiEDiagnosticFlag.RIDGE_DEPENDENT_SIGNAL)
    if min_cs_purity is not None and min_cs_purity < 0.5:
        flags.append(SuSiEDiagnosticFlag.CREDIBLE_SET_INSTABILITY)
    return SuSiEFitAudit(
        converged=converged,
        iterations=iterations,
        max_L=max_L,
        n_credible_sets=n_cs,
        n_singleton_cs=n_sing,
        estimated_s_rss=estimated_s_rss,
        ridge_lambda=ridge_lambda,
        min_cs_purity=min_cs_purity,
        flags=tuple(flags),
    )


class MultiWindowVerdict(str, Enum):
    """Structured multi-window evidence taxonomy replacing binary H2 labels."""

    ROBUST_SHARED_SIGNAL = "ROBUST_SHARED_SIGNAL"
    LOCALIZED_SHARED_SIGNAL = "LOCALIZED_SHARED_SIGNAL"
    PRIOR_SENSITIVE_SIGNAL = "PRIOR_SENSITIVE_SIGNAL"
    WINDOW_SENSITIVE_SIGNAL = "WINDOW_SENSITIVE_SIGNAL"
    MULTISIGNAL_DISCORDANCE = "MULTISIGNAL_DISCORDANCE"
    DISTINCT_SIGNALS_SUPPORTED = "DISTINCT_SIGNALS_SUPPORTED"
    INSUFFICIENT_ASSOCIATION = "INSUFFICIENT_ASSOCIATION"
    NO_CREDIBLE_SET = "NO_CREDIBLE_SET"
    LD_MISMATCH = "LD_MISMATCH"
    NON_CONVERGED = "NON_CONVERGED"
    UNDETERMINED = "UNDETERMINED"


@dataclass(frozen=True)
class WindowColocObservation:
    """Single window evaluation feeding multi-window adjudication."""

    window_label: str
    pp_h4_p12_1e5: Lifted[float]
    pp_h4_p12_1e6: Lifted[float]
    pp_h3_p12_1e5: Lifted[float]
    scz_converged: bool
    trait2_converged: bool
    has_credible_sets: bool
    ld_audit_passed: bool = True
    numerical_audit_passed: bool = True
    universe_audit: VariantUniverseAudit | None = None
    backend: ColocBackendName = ColocBackendName.R_COLOC_SUSIE_REFERENCE


@dataclass(frozen=True)
class MultiWindowAdjudication:
    """Structured multi-window verdict with convergence-gated promotion posteriors."""

    verdict: MultiWindowVerdict
    regional_robustness_met: bool
    localized_signal_supported: bool
    n_planned_windows: int
    n_completed_windows: int
    n_converged_windows: int
    n_windows_with_credible_sets: int
    n_informative_windows: int
    n_supportive_windows_1e5: int
    n_supportive_windows_1e6: int
    n_distinct_signal_windows: int
    n_unresolved_windows: int
    max_promotable_h4: Lifted[float]
    flags: tuple[str, ...] = ()


def adjudicate_multi_window(
    windows: Sequence[WindowColocObservation],
    *,
    min_supportive_windows: int = 3,
    h4_threshold_1e5: float = 0.80,
    h4_threshold_1e6: float = 0.70,
    h3_distinct_threshold: float = 0.70,
) -> MultiWindowAdjudication:
    """Adjudicate multi-window colocalization sensitivity without converting missing windows to 0.0.

    Enforces convergence, LD audit, credible-set presence, and anti-thinning before any
    posterior enters promotion (E097-06, E097-07, E097-08, E097-09).
    """
    n_planned = len(windows)
    n_completed = 0
    n_converged = 0
    n_with_cs = 0
    n_informative = 0
    n_supp_1e5 = 0
    n_supp_1e6 = 0
    n_distinct = 0
    n_unresolved = 0
    promotable_h4s: list[float] = []
    flags: list[str] = []
    any_ld_fail = False
    any_subsampled = False

    for w in windows:
        if w.universe_audit is not None and not w.universe_audit.eligible_for_regional_certification:
            any_subsampled = True
            flags.append(f"DENSITY_BLOCKED:{w.window_label}:{w.universe_audit.density_class.value}")
        if not w.ld_audit_passed:
            any_ld_fail = True
            n_unresolved += 1
            continue
        if not (w.scz_converged and w.trait2_converged):
            n_unresolved += 1
            continue
        n_converged += 1
        if not w.has_credible_sets:
            n_unresolved += 1
            continue
        n_with_cs += 1
        if not w.numerical_audit_passed:
            n_unresolved += 1
            continue
        if w.pp_h4_p12_1e5.is_missing:
            n_unresolved += 1
            continue
        n_completed += 1
        n_informative += 1
        h4_5 = float(w.pp_h4_p12_1e5.unwrap())
        if w.universe_audit is None or w.universe_audit.eligible_for_regional_certification:
            promotable_h4s.append(h4_5)
        if h4_5 >= h4_threshold_1e5:
            n_supp_1e5 += 1
        if not w.pp_h4_p12_1e6.is_missing and float(w.pp_h4_p12_1e6.unwrap()) >= h4_threshold_1e6:
            n_supp_1e6 += 1
        if not w.pp_h3_p12_1e5.is_missing and float(w.pp_h3_p12_1e5.unwrap()) >= h3_distinct_threshold:
            n_distinct += 1

    if promotable_h4s:
        max_h4: Lifted[float] = Lifted.observed(max(promotable_h4s))
    elif n_converged == 0 and n_planned > 0:
        max_h4 = Lifted.missing(MissingReason.NONCONVERGED)
    elif n_with_cs == 0 and n_converged > 0:
        max_h4 = Lifted.missing(MissingReason.NO_CREDIBLE_SET)
    else:
        max_h4 = Lifted.missing(MissingReason.NOT_EVALUATED)

    regional_met = (
        not any_subsampled
        and n_supp_1e5 >= min_supportive_windows
        and n_supp_1e6 >= min_supportive_windows
    )
    localized_met = (not any_subsampled) and (n_supp_1e5 >= 1) and (n_supp_1e6 >= 1)

    if any_ld_fail and n_informative == 0:
        verdict = MultiWindowVerdict.LD_MISMATCH
    elif n_converged == 0 and n_planned > 0:
        verdict = MultiWindowVerdict.NON_CONVERGED
    elif n_with_cs == 0 and n_converged > 0:
        verdict = MultiWindowVerdict.NO_CREDIBLE_SET
    elif regional_met:
        verdict = MultiWindowVerdict.ROBUST_SHARED_SIGNAL
    elif n_supp_1e5 >= min_supportive_windows and n_supp_1e6 < min_supportive_windows:
        verdict = MultiWindowVerdict.PRIOR_SENSITIVE_SIGNAL
    elif localized_met:
        verdict = MultiWindowVerdict.LOCALIZED_SHARED_SIGNAL
    elif n_supp_1e5 >= 1 and n_supp_1e6 == 0:
        verdict = MultiWindowVerdict.WINDOW_SENSITIVE_SIGNAL
    elif n_distinct >= max(1, n_informative // 2) and n_informative > 0:
        verdict = MultiWindowVerdict.DISTINCT_SIGNALS_SUPPORTED
    elif n_informative == 0:
        verdict = MultiWindowVerdict.UNDETERMINED
    else:
        verdict = MultiWindowVerdict.INSUFFICIENT_ASSOCIATION

    return MultiWindowAdjudication(
        verdict=verdict,
        regional_robustness_met=regional_met,
        localized_signal_supported=localized_met,
        n_planned_windows=n_planned,
        n_completed_windows=n_completed,
        n_converged_windows=n_converged,
        n_windows_with_credible_sets=n_with_cs,
        n_informative_windows=n_informative,
        n_supportive_windows_1e5=n_supp_1e5,
        n_supportive_windows_1e6=n_supp_1e6,
        n_distinct_signal_windows=n_distinct,
        n_unresolved_windows=n_unresolved,
        max_promotable_h4=max_h4,
        flags=tuple(flags),
    )
