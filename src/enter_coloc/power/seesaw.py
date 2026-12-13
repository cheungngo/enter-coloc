"""Seesaw power-budget and posterior-support diagnostics (Plan Section 9).

Strictly separates:
  - posterior_both_traits_active (PP34 = PP(H3) + PP(H4)) & conditional_shared_posterior (rho_{4|34})
    which are posterior diagnostics, NOT frequentist statistical power.
  - small-effect NCP seesaw approximation (lambda_k ≈ N_k * R_k^2, bottleneck = argmin lambda_k,
    configurable heuristic threshold 16.0).
  - design_power_expected_pph4 (Monte Carlo E[PP(H4)]) vs deterministic plug-in PP(H4 | Z = E[Z]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from enter_coloc.stats.pairwise import compute_coloc_abf_from_log_bf
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import wakefield_log_abf
from enter_coloc.types.lifted import Lifted, MissingReason
from enter_coloc.types.rng import make_rng


@dataclass(frozen=True)
class PosteriorSupportDiagnostics:
    """Posterior support diagnostics (distinct from frequentist design power)."""

    posterior_both_traits_active: Lifted[float]
    conditional_shared_posterior: Lifted[float]
    is_frequentist_power: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "posterior_both_traits_active": self.posterior_both_traits_active.to_dict(),
            "conditional_shared_posterior": self.conditional_shared_posterior.to_dict(),
            "is_frequentist_power": False,
        }


def compute_posterior_support(
    pp_h3: Lifted[float],
    pp_h4: Lifted[float],
) -> PosteriorSupportDiagnostics:
    """Compute PP34 = PP(H3)+PP(H4) and rho_{4|34} = PP(H4)/(PP(H3)+PP(H4)) without zero coercion."""
    if pp_h3.is_missing or pp_h4.is_missing:
        miss = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="P12-Seesaw-ST",
            detail="Cannot compute posterior support from missing PP(H3) or PP(H4).",
        )
        return PosteriorSupportDiagnostics(miss, miss)
    h3 = float(pp_h3.unwrap())
    h4 = float(pp_h4.unwrap())
    pp34 = h3 + h4
    if pp34 <= 0.0:
        cond = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="P12-Seesaw-ST",
            detail="PP(H3) + PP(H4) == 0; conditional shared posterior undefined.",
        )
    else:
        cond = Lifted.observed(float(h4 / pp34))
    return PosteriorSupportDiagnostics(
        posterior_both_traits_active=Lifted.observed(pp34),
        conditional_shared_posterior=cond,
    )


def effective_sample_size_case_control(n_cases: float, n_controls: float) -> float:
    """Compute standard effective sample size N_eff = 4 / (1/N_case + 1/N_ctrl)."""
    if n_cases <= 0.0 or n_controls <= 0.0:
        raise ValueError("n_cases and n_controls must be strictly positive.")
    return float(4.0 / (1.0 / n_cases + 1.0 / n_controls))


@dataclass(frozen=True)
class SeesawDiagnostic:
    """Small-effect NCP seesaw power-budget diagnostic."""

    ncp_trait1: Lifted[float]
    ncp_trait2: Lifted[float]
    ncp_min: Lifted[float]
    bottleneck: str
    heuristic_threshold: float
    underpowered_warning: bool
    model: str = "small_effect_ncp_approximation"
    sample_overlap_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ncp_trait1": self.ncp_trait1.to_dict(),
            "ncp_trait2": self.ncp_trait2.to_dict(),
            "ncp_min": self.ncp_min.to_dict(),
            "bottleneck": self.bottleneck,
            "heuristic_threshold": float(self.heuristic_threshold),
            "underpowered_warning": bool(self.underpowered_warning),
            "model": self.model,
            "sample_overlap_flagged": bool(self.sample_overlap_flagged),
        }


def compute_seesaw_diagnostic(
    *,
    n_trait1: float | None = None,
    r2_trait1: float | None = None,
    n_trait2: float | None = None,
    r2_trait2: float | None = None,
    z_max_trait1: float | None = None,
    z_max_trait2: float | None = None,
    heuristic_threshold: float = 16.0,
    sample_overlap_flagged: bool = False,
) -> SeesawDiagnostic:
    """Compute seesaw bottleneck diagnostic from either (N_k, R^2_k) or observed peak Z_k^2."""
    if n_trait1 is not None and r2_trait1 is not None and n_trait2 is not None and r2_trait2 is not None:
        lam1 = float(n_trait1) * float(r2_trait1)
        lam2 = float(n_trait2) * float(r2_trait2)
        model = "small_effect_ncp_approximation"
    elif z_max_trait1 is not None and z_max_trait2 is not None and math.isfinite(z_max_trait1) and math.isfinite(z_max_trait2):
        lam1 = float(z_max_trait1 ** 2)
        lam2 = float(z_max_trait2 ** 2)
        model = "observed_peak_chi2_proxy"
    else:
        miss = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="P12-Seesaw-ST",
            detail="Insufficient sample-size/R^2 or finite Z-score inputs for seesaw diagnostic.",
        )
        return SeesawDiagnostic(
            ncp_trait1=miss,
            ncp_trait2=miss,
            ncp_min=miss,
            bottleneck="unresolved",
            heuristic_threshold=float(heuristic_threshold),
            underpowered_warning=True,
            model="unresolved",
            sample_overlap_flagged=sample_overlap_flagged,
        )

    lam_min = min(lam1, lam2)
    bottleneck = "trait1" if lam1 < lam2 else ("trait2" if lam2 < lam1 else "balanced")
    return SeesawDiagnostic(
        ncp_trait1=Lifted.observed(lam1),
        ncp_trait2=Lifted.observed(lam2),
        ncp_min=Lifted.observed(lam_min),
        bottleneck=bottleneck,
        heuristic_threshold=float(heuristic_threshold),
        underpowered_warning=bool(lam_min < heuristic_threshold),
        model=model,
        sample_overlap_flagged=sample_overlap_flagged,
    )


def evaluate_seesaw_plugin_vs_expectation(
    *,
    n1: int,
    n2: int,
    r2_1: float = 0.0005,
    r2_2: float = 0.05,
    n_snps: int = 50,
    priors: ColocPriors | None = None,
    n_mc: int = 200,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Explicitly separate deterministic plug-in PP(H4 | Z = E[Z]) from Monte Carlo E[PP(H4)]."""
    pr = priors or ColocPriors(p1=1e-4, p2=1e-4, p12=1e-5, prior_var_w1=0.04, prior_var_w2=0.04)
    mu1 = math.sqrt(max(n1 * r2_1, 0.0))
    mu2 = math.sqrt(max(n2 * r2_2, 0.0))
    se1 = np.full(n_snps, 1.0 / math.sqrt(max(n1, 1)), dtype=np.float64)
    se2 = np.full(n_snps, 1.0 / math.sqrt(max(n2, 1)), dtype=np.float64)

    # 1. Deterministic plug-in at Z = E[Z]
    z1_plug = np.zeros(n_snps, dtype=np.float64)
    z2_plug = np.zeros(n_snps, dtype=np.float64)
    z1_plug[0] = mu1
    z2_plug[0] = mu2
    lbf1_p = wakefield_log_abf(z=z1_plug, se=se1, prior_var_w=pr.prior_var_w1).log_abf
    lbf2_p = wakefield_log_abf(z=z2_plug, se=se2, prior_var_w=pr.prior_var_w2).log_abf
    plug_res = compute_coloc_abf_from_log_bf(lbf1_p, lbf2_p, priors=pr)
    pp_plugin = plug_res.pp_h4.unwrap()

    # 2. Monte Carlo expectation E[PP(H4)] under Z ~ N(E[Z], I)
    rng = make_rng(seed)
    mc_vals: list[float] = []
    for _ in range(n_mc):
        z1_mc = rng.standard_normal(n_snps)
        z2_mc = rng.standard_normal(n_snps)
        z1_mc[0] += mu1
        z2_mc[0] += mu2
        lbf1_m = wakefield_log_abf(z=z1_mc, se=se1, prior_var_w=pr.prior_var_w1).log_abf
        lbf2_m = wakefield_log_abf(z=z2_mc, se=se2, prior_var_w=pr.prior_var_w2).log_abf
        mc_res = compute_coloc_abf_from_log_bf(lbf1_m, lbf2_m, priors=pr)
        mc_vals.append(mc_res.pp_h4.unwrap())

    mc_arr = np.asarray(mc_vals, dtype=np.float64)
    return {
        "n1": int(n1),
        "n2": int(n2),
        "ncp_1": float(mu1 ** 2),
        "ncp_2": float(mu2 ** 2),
        "pp_h4_deterministic_plugin": float(pp_plugin),
        "pp_h4_mc_expectation": float(np.mean(mc_arr)),
        "pp_h4_mc_sd": float(np.std(mc_arr)),
        "power_pph4_ge_080": float(np.mean(mc_arr >= 0.80)),
        "n_mc": int(n_mc),
    }
