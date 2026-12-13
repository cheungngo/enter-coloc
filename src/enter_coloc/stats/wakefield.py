"""Authoritative Wakefield Approximate Bayes Factor (ABF) engine (Plan Section 4.2).

Explicitly distinguishes three input modes:
  - BETA_SE: effect estimate beta and per-SNP standard error SE (preferred)
  - Z_SE: Z-score and per-SNP standard error SE (mathematically equivalent)
  - Z_ONLY_APPROX: Z-score with explicitly declared assumed SE variance
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np


class EffectScale(str, Enum):
    """Scale of the supplied effect estimates."""

    QUANTITATIVE = "quantitative"
    STANDARDIZED = "standardized"
    LOG_ODDS = "log_odds"
    UNKNOWN = "unknown"


class ABFInputMode(str, Enum):
    """Input mode governing Wakefield ABF variance shrinkage r = W / (W + V)."""

    BETA_SE = "beta_se"
    Z_SE = "z_se"
    Z_ONLY_APPROX = "z_only_approx"


@dataclass(frozen=True)
class TraitSummary:
    """Validated per-trait summary statistics for Bayesian colocalization."""

    trait_id: str
    snp_ids: tuple[str, ...]
    beta: np.ndarray | None = None
    se: np.ndarray | None = None
    z: np.ndarray | None = None
    sample_size: float | None = None
    effect_scale: EffectScale = EffectScale.UNKNOWN
    assumed_se_variance: float = 0.01
    prior_var_w: float = 0.04

    def __post_init__(self) -> None:
        m = len(self.snp_ids)
        if m == 0:
            raise ValueError("TraitSummary requires at least one SNP.")
        if self.beta is not None and np.asarray(self.beta).shape != (m,):
            raise ValueError("beta length must match snp_ids length.")
        if self.se is not None and np.asarray(self.se).shape != (m,):
            raise ValueError("se length must match snp_ids length.")
        if self.z is not None and np.asarray(self.z).shape != (m,):
            raise ValueError("z length must match snp_ids length.")
        if self.beta is None and self.z is None:
            raise ValueError("TraitSummary requires either (beta, se) or z.")

    @property
    def input_mode(self) -> ABFInputMode:
        if self.beta is not None and self.se is not None:
            return ABFInputMode.BETA_SE
        if self.z is not None and self.se is not None:
            return ABFInputMode.Z_SE
        return ABFInputMode.Z_ONLY_APPROX

    def compute_z_and_var(self) -> tuple[np.ndarray, np.ndarray, ABFInputMode]:
        """Return (z_scores, sampling_variance_V, input_mode) without coercing missingness."""
        mode = self.input_mode
        if mode == ABFInputMode.BETA_SE:
            b = np.asarray(self.beta, dtype=np.float64)
            s = np.asarray(self.se, dtype=np.float64)
            valid = np.isfinite(b) & np.isfinite(s) & (s > 0.0)
            z_out = np.full(b.shape, np.nan, dtype=np.float64)
            v_out = np.full(b.shape, np.nan, dtype=np.float64)
            z_out[valid] = b[valid] / s[valid]
            v_out[valid] = s[valid] ** 2
            return z_out, v_out, mode
        if mode == ABFInputMode.Z_SE:
            z_arr = np.asarray(self.z, dtype=np.float64)
            s = np.asarray(self.se, dtype=np.float64)
            valid = np.isfinite(z_arr) & np.isfinite(s) & (s > 0.0)
            z_out = np.full(z_arr.shape, np.nan, dtype=np.float64)
            v_out = np.full(z_arr.shape, np.nan, dtype=np.float64)
            z_out[valid] = z_arr[valid]
            v_out[valid] = s[valid] ** 2
            return z_out, v_out, mode

        z_arr = np.asarray(self.z, dtype=np.float64)
        valid = np.isfinite(z_arr)
        z_out = np.full(z_arr.shape, np.nan, dtype=np.float64)
        v_out = np.full(z_arr.shape, np.nan, dtype=np.float64)
        z_out[valid] = z_arr[valid]
        v_out[valid] = float(self.assumed_se_variance)
        return z_out, v_out, ABFInputMode.Z_ONLY_APPROX


@dataclass(frozen=True)
class WakefieldABFResult:
    """Wakefield log-ABF vector with explicit input-mode and approximation provenance."""

    log_abf: np.ndarray
    valid_mask: np.ndarray
    input_mode: ABFInputMode
    prior_var_w: float
    assumed_se_variance: float | None
    effect_scale: EffectScale
    approximation_used: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "abf_input_mode": self.input_mode.value,
            "prior_var_w": float(self.prior_var_w),
            "assumed_se_variance": self.assumed_se_variance,
            "effect_scale": self.effect_scale.value,
            "effect_scale_verified": self.effect_scale != EffectScale.UNKNOWN,
            "approximation_used": bool(self.approximation_used),
            "n_valid_snps": int(np.sum(self.valid_mask)),
            "warnings": list(self.warnings),
        }


def wakefield_log_abf(
    *,
    beta: np.ndarray | Sequence[float] | None = None,
    se: np.ndarray | Sequence[float] | None = None,
    z: np.ndarray | Sequence[float] | None = None,
    prior_var_w: float = 0.04,
    assumed_se_variance: float = 0.01,
    effect_scale: EffectScale = EffectScale.UNKNOWN,
) -> WakefieldABFResult:
    """Compute exact Wakefield log Approximate Bayes Factors:
        log BF_j = 0.5 * [ log(1 - r_j) + r_j * Z_j^2 ],  r_j = W / (W + V_j).

    Preserves NaN for non-finite or non-positive-SE entries (never coerces to 0.0).
    """
    if prior_var_w <= 0.0 or not np.isfinite(prior_var_w):
        raise ValueError("prior_var_w must be finite and strictly positive.")

    warnings: list[str] = []
    if beta is not None and se is not None:
        b = np.asarray(beta, dtype=np.float64)
        s = np.asarray(se, dtype=np.float64)
        if b.shape != s.shape:
            raise ValueError("beta and se must have identical shapes.")
        valid = np.isfinite(b) & np.isfinite(s) & (s > 0.0)
        v = np.full(b.shape, np.nan, dtype=np.float64)
        z_arr = np.full(b.shape, np.nan, dtype=np.float64)
        v[valid] = s[valid] ** 2
        z_arr[valid] = b[valid] / s[valid]
        mode = ABFInputMode.BETA_SE
        approx = False
        assumed_v: float | None = None
    elif z is not None and se is not None:
        z_in = np.asarray(z, dtype=np.float64)
        s = np.asarray(se, dtype=np.float64)
        if z_in.shape != s.shape:
            raise ValueError("z and se must have identical shapes.")
        valid = np.isfinite(z_in) & np.isfinite(s) & (s > 0.0)
        v = np.full(z_in.shape, np.nan, dtype=np.float64)
        z_arr = np.full(z_in.shape, np.nan, dtype=np.float64)
        v[valid] = s[valid] ** 2
        z_arr[valid] = z_in[valid]
        mode = ABFInputMode.Z_SE
        approx = False
        assumed_v = None
    elif z is not None:
        z_in = np.asarray(z, dtype=np.float64)
        if assumed_se_variance <= 0.0 or not np.isfinite(assumed_se_variance):
            raise ValueError("assumed_se_variance must be finite and strictly positive.")
        valid = np.isfinite(z_in)
        v = np.full(z_in.shape, np.nan, dtype=np.float64)
        z_arr = np.full(z_in.shape, np.nan, dtype=np.float64)
        v[valid] = float(assumed_se_variance)
        z_arr[valid] = z_in[valid]
        mode = ABFInputMode.Z_ONLY_APPROX
        approx = True
        assumed_v = float(assumed_se_variance)
        warnings.append(
            f"Z_ONLY_APPROX used with assumed_se_variance={assumed_se_variance}; "
            "provide per-SNP beta+se or z+se for exact Wakefield ABF."
        )
    else:
        raise ValueError("Must provide (beta, se), (z, se), or z.")

    out = np.full(z_arr.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        r = float(prior_var_w) / (float(prior_var_w) + v[valid])
        out[valid] = 0.5 * (np.log1p(-r) + r * (z_arr[valid] ** 2))

    return WakefieldABFResult(
        log_abf=out,
        valid_mask=valid,
        input_mode=mode,
        prior_var_w=float(prior_var_w),
        assumed_se_variance=assumed_v,
        effect_scale=effect_scale,
        approximation_used=approx,
        warnings=tuple(warnings),
    )
