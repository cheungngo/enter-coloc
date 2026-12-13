"""Stage 1 Spectral & Dispersion Certificates.

Implements:
- Enter-Frame-Perturb-A: Weyl spectral floor bound for LD matrix perturbations.
- Masullo-Causal-Disp-A: Forward-cone cis-window bleed dispersion check.
- X-Moment-Quotient-GS-A: Moment-quotient shrinkage for weak GWAS Z-scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WeylSpectralCertificate:
    """Enter-Frame-Perturb-A Weyl spectral floor certificate."""

    lambda_min_raw: float
    perturbation_op_norm: float
    weyl_lower_bound: float
    recommended_ridge: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "Enter-Frame-Perturb-A",
            "lambda_min_raw": float(self.lambda_min_raw),
            "perturbation_op_norm": float(self.perturbation_op_norm),
            "weyl_lower_bound": float(self.weyl_lower_bound),
            "recommended_ridge": float(self.recommended_ridge),
            "passed": bool(self.passed),
        }


def weyl_spectral_floor(
    ld_matrix: np.ndarray,
    perturbation_bound: float = 0.02,
    target_floor: float = 0.05,
) -> WeylSpectralCertificate:
    """Compute Enter-Frame-Perturb-A Weyl operator-norm spectral floor.

    By Weyl's inequality, for any symmetric perturbation Delta with ||Delta||_2 <= delta:
        lambda_min(R + Delta) >= lambda_min(R) - delta.
    """
    R = np.asarray(ld_matrix, dtype=np.float64)
    R_sym = 0.5 * (R + R.T)
    lam_min = float(np.linalg.eigvalsh(R_sym)[0]) if R_sym.size > 0 else 0.0
    weyl_lb = lam_min - float(perturbation_bound)
    rec_ridge = float(max(0.0, target_floor - weyl_lb))
    passed = bool(weyl_lb >= -0.05)
    return WeylSpectralCertificate(
        lambda_min_raw=lam_min,
        perturbation_op_norm=float(perturbation_bound),
        weyl_lower_bound=weyl_lb,
        recommended_ridge=rec_ridge,
        passed=passed,
    )


@dataclass(frozen=True)
class DispersionBleedCertificate:
    """Masullo-Causal-Disp-A cis-window bleed dispersion certificate."""

    boundary_bleed_ratio: float
    max_boundary_r2: float
    budget: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "Masullo-Causal-Disp-A",
            "boundary_bleed_ratio": float(self.boundary_bleed_ratio),
            "max_boundary_r2": float(self.max_boundary_r2),
            "budget": float(self.budget),
            "passed": bool(self.passed),
        }


def masullo_cis_bleed_check(
    ld_matrix: np.ndarray,
    core_slice: slice,
    bleed_budget: float = 0.15,
) -> DispersionBleedCertificate:
    """Check off-diagonal LD energy bleeding from flanking regions into the core cis-window."""
    R = np.asarray(ld_matrix, dtype=np.float64)
    p = R.shape[0]
    core_mask = np.zeros(p, dtype=bool)
    core_mask[core_slice] = True
    flank_mask = ~core_mask

    if not np.any(core_mask) or not np.any(flank_mask):
        return DispersionBleedCertificate(
            boundary_bleed_ratio=0.0,
            max_boundary_r2=0.0,
            budget=float(bleed_budget),
            passed=True,
        )

    R_core = R[np.ix_(core_mask, core_mask)]
    R_cross = R[np.ix_(core_mask, flank_mask)]
    core_energy = float(np.sum(R_core ** 2))
    cross_energy = float(np.sum(R_cross ** 2))
    ratio = cross_energy / max(core_energy, 1e-12)
    max_r2 = float(np.max(R_cross ** 2))
    return DispersionBleedCertificate(
        boundary_bleed_ratio=ratio,
        max_boundary_r2=max_r2,
        budget=float(bleed_budget),
        passed=bool(ratio <= bleed_budget),
    )


def moment_quotient_shrinkage(
    z_scores: np.ndarray,
    clean_mask: np.ndarray | None = None,
    floor_shrinkage: float = 0.25,
) -> tuple[np.ndarray, float]:
    """X-Moment-Quotient-GS-A moment-quotient shrinkage for weak GWAS Z-scores.

    Uses empirical excess kurtosis quotient (M4 / (3 * M2^2)) to separate
    sparse true-signal regimes from pure-noise Gaussian loci without touching
    quarantined/missing entries.
    """
    z = np.asarray(z_scores, dtype=np.float64)
    mask = np.isfinite(z) if clean_mask is None else (np.asarray(clean_mask, dtype=bool) & np.isfinite(z))
    if int(np.sum(mask)) < 4:
        return z.copy(), 1.0

    z_valid = z[mask]
    m2 = float(np.mean(z_valid ** 2))
    m4 = float(np.mean(z_valid ** 4))
    if m2 <= 1e-12:
        return z.copy(), float(floor_shrinkage)

    # Under N(0,1), m2 ~= 1 and m4 / (3 m2^2) ~= 1; sparse causal spikes yield quotient >> 1
    kurtosis_quotient = m4 / (3.0 * (m2 ** 2))
    signal_excess = max(0.0, (m2 - 1.0) + 0.5 * max(0.0, kurtosis_quotient - 1.0))
    shrink_factor = float(np.clip(signal_excess / (signal_excess + 1.0), floor_shrinkage, 1.0))

    out = z.copy()
    out[mask] = z_valid * shrink_factor
    return out, shrink_factor
