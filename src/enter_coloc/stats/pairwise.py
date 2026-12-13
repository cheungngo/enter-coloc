"""Canonical pairwise 5-hypothesis Bayesian colocalization (Plan Section 4.1 & 4.3).

Uses cancellation-free prefix-suffix log-sum-exp for H3 and witness-carrying
Lifted[float] outputs so insufficient SNP overlap never produces a fabricated H0 = 1.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from enter_coloc.stats.logspace import log_offdiagonal_sum, safe_logsumexp
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import ABFInputMode, TraitSummary, wakefield_log_abf
from enter_coloc.types.lifted import Lifted, MissingReason, ObservationState


@dataclass(frozen=True)
class Diagnostic:
    """Structured diagnostic attached to statistical kernel results."""

    code: str
    severity: str  # "info", "warning", "error"
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class PairwiseColocResult:
    """Canonical pairwise 5-hypothesis Wakefield ABF colocalization result."""

    pp_h0: Lifted[float]
    pp_h1: Lifted[float]
    pp_h2: Lifted[float]
    pp_h3: Lifted[float]
    pp_h4: Lifted[float]
    pp_regional: Lifted[float]
    pp_shared_conditional: Lifted[float]
    n_snps_input: int
    n_snps_harmonized: int
    n_snps_excluded: int
    log_evidence: Mapping[str, float]
    prior_config: ColocPriors
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    input_modes: tuple[ABFInputMode, ABFInputMode] = (ABFInputMode.BETA_SE, ABFInputMode.BETA_SE)
    approximation_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pp_h0": self.pp_h0.to_dict(),
            "pp_h1": self.pp_h1.to_dict(),
            "pp_h2": self.pp_h2.to_dict(),
            "pp_h3": self.pp_h3.to_dict(),
            "pp_h4": self.pp_h4.to_dict(),
            "pp_regional": self.pp_regional.to_dict(),
            "pp_shared_conditional": self.pp_shared_conditional.to_dict(),
            "n_snps_input": int(self.n_snps_input),
            "n_snps_harmonized": int(self.n_snps_harmonized),
            "n_snps_excluded": int(self.n_snps_excluded),
            "log_evidence": {k: float(v) for k, v in self.log_evidence.items()},
            "prior_config": self.prior_config.to_dict(),
            "input_modes": [m.value for m in self.input_modes],
            "approximation_used": bool(self.approximation_used),
            "assumptions": list(self.assumptions),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def compute_coloc_abf_from_log_bf(
    log_bf1: np.ndarray,
    log_bf2: np.ndarray,
    *,
    priors: ColocPriors | None = None,
    input_modes: tuple[ABFInputMode, ABFInputMode] = (ABFInputMode.BETA_SE, ABFInputMode.BETA_SE),
    n_snps_input: int | None = None,
    extra_diagnostics: tuple[Diagnostic, ...] = (),
) -> PairwiseColocResult:
    """Compute exact 5-hypothesis Wakefield ABF posteriors from aligned log-BF arrays."""
    pr = priors or ColocPriors()
    a = np.asarray(log_bf1, dtype=np.float64)
    b = np.asarray(log_bf2, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("log_bf1 and log_bf2 must be 1D arrays of equal length.")

    total_in = int(n_snps_input) if n_snps_input is not None else int(a.size)
    mask = np.isfinite(a) & np.isfinite(b)
    n_harm = int(np.sum(mask))
    n_excl = max(total_in - n_harm, 0)
    approx = any(m == ABFInputMode.Z_ONLY_APPROX for m in input_modes)

    assumptions = (
        "At most one causal variant per trait in the tested region",
        "Harmonized shared variant universe between Trait 1 and Trait 2",
        "Independent estimation errors across Trait 1 and Trait 2",
    )

    if n_harm < 2:
        miss = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="Oai290-A",
            detail=f"Pairwise coloc requires >= 2 valid shared SNPs; observed {n_harm}.",
            metrics={"observed": n_harm, "required": 2},
            state=ObservationState.MISSING,
        )
        diags = extra_diagnostics + (
            Diagnostic(
                code="INSUFFICIENT_SHARED_SNPS",
                severity="warning",
                message=f"Only {n_harm} shared valid SNP(s); returning Lifted.missing instead of fabricated H0=1.",
                details={"observed": n_harm, "required": 2},
            ),
        )
        return PairwiseColocResult(
            pp_h0=miss,
            pp_h1=miss,
            pp_h2=miss,
            pp_h3=miss,
            pp_h4=miss,
            pp_regional=miss,
            pp_shared_conditional=miss,
            n_snps_input=total_in,
            n_snps_harmonized=n_harm,
            n_snps_excluded=n_excl,
            log_evidence={},
            prior_config=pr,
            assumptions=assumptions,
            diagnostics=diags,
            input_modes=input_modes,
            approximation_used=approx,
        )

    a_v = a[mask]
    b_v = b[mask]

    l0 = 0.0
    l1 = float(math.log(pr.p1) + safe_logsumexp(a_v))
    l2 = float(math.log(pr.p2) + safe_logsumexp(b_v))
    l3 = float(math.log(pr.p1) + math.log(pr.p2) + log_offdiagonal_sum(a_v, b_v))
    l4 = float(math.log(pr.p12) + safe_logsumexp(a_v + b_v))

    denom = safe_logsumexp(np.array([l0, l1, l2, l3, l4], dtype=np.float64))
    pp0 = float(math.exp(l0 - denom))
    pp1 = float(math.exp(l1 - denom))
    pp2 = float(math.exp(l2 - denom))
    pp3 = float(math.exp(l3 - denom)) if math.isfinite(l3) else 0.0
    pp4 = float(math.exp(l4 - denom))

    pp34 = pp3 + pp4
    if pp34 > 0.0:
        cond_shared: Lifted[float] = Lifted.observed(float(pp4 / pp34), approximate=approx)
    else:
        cond_shared = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="P12-Seesaw-ST",
            detail="PP(H3)+PP(H4) == 0; conditional shared posterior is undefined.",
        )

    diags = list(extra_diagnostics)
    if approx:
        diags.append(
            Diagnostic(
                code="Z_ONLY_APPROX_USED",
                severity="warning",
                message="At least one trait used Z_ONLY_APPROX with assumed SE variance rather than per-SNP SE.",
            )
        )

    return PairwiseColocResult(
        pp_h0=Lifted.observed(pp0, approximate=approx),
        pp_h1=Lifted.observed(pp1, approximate=approx),
        pp_h2=Lifted.observed(pp2, approximate=approx),
        pp_h3=Lifted.observed(pp3, approximate=approx),
        pp_h4=Lifted.observed(pp4, approximate=approx),
        pp_regional=Lifted.observed(pp34, approximate=approx),
        pp_shared_conditional=cond_shared,
        n_snps_input=total_in,
        n_snps_harmonized=n_harm,
        n_snps_excluded=n_excl,
        log_evidence={"H0": l0, "H1": l1, "H2": l2, "H3": l3, "H4": l4},
        prior_config=pr,
        assumptions=assumptions,
        diagnostics=tuple(diags),
        input_modes=input_modes,
        approximation_used=approx,
    )


def compute_coloc_abf(
    trait1: TraitSummary,
    trait2: TraitSummary,
    *,
    priors: ColocPriors | None = None,
) -> PairwiseColocResult:
    """Compute canonical pairwise 5-hypothesis Wakefield ABF colocalization on aligned TraitSummaries."""
    pr = priors or ColocPriors(
        prior_var_w1=trait1.prior_var_w,
        prior_var_w2=trait2.prior_var_w,
    )

    idx2 = {snp: i for i, snp in enumerate(trait2.snp_ids)}
    shared_i1: list[int] = []
    shared_i2: list[int] = []
    seen: set[str] = set()
    for i1, snp in enumerate(trait1.snp_ids):
        if snp in idx2 and snp not in seen:
            seen.add(snp)
            shared_i1.append(i1)
            shared_i2.append(idx2[snp])

    n_input = len(set(trait1.snp_ids) | set(trait2.snp_ids))
    if len(shared_i1) < 2:
        return compute_coloc_abf_from_log_bf(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            priors=pr,
            input_modes=(trait1.input_mode, trait2.input_mode),
            n_snps_input=n_input,
        )

    i1_arr = np.asarray(shared_i1, dtype=np.int64)
    i2_arr = np.asarray(shared_i2, dtype=np.int64)

    abf1 = wakefield_log_abf(
        beta=None if trait1.beta is None else np.asarray(trait1.beta, dtype=np.float64)[i1_arr],
        se=None if trait1.se is None else np.asarray(trait1.se, dtype=np.float64)[i1_arr],
        z=None if trait1.z is None else np.asarray(trait1.z, dtype=np.float64)[i1_arr],
        prior_var_w=pr.prior_var_w1,
        assumed_se_variance=trait1.assumed_se_variance,
        effect_scale=trait1.effect_scale,
    )
    abf2 = wakefield_log_abf(
        beta=None if trait2.beta is None else np.asarray(trait2.beta, dtype=np.float64)[i2_arr],
        se=None if trait2.se is None else np.asarray(trait2.se, dtype=np.float64)[i2_arr],
        z=None if trait2.z is None else np.asarray(trait2.z, dtype=np.float64)[i2_arr],
        prior_var_w=pr.prior_var_w2,
        assumed_se_variance=trait2.assumed_se_variance,
        effect_scale=trait2.effect_scale,
    )

    return compute_coloc_abf_from_log_bf(
        abf1.log_abf,
        abf2.log_abf,
        priors=pr,
        input_modes=(abf1.input_mode, abf2.input_mode),
        n_snps_input=n_input,
    )
