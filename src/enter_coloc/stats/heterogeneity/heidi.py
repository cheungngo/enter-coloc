"""Effect-scale SMR and LD-aware HEIDI heterogeneity subsystem (Plan Section 8).

Separates:
  - SMR_NATIVE_VALIDATED / HEIDI_NATIVE_VALIDATED (effect-scale beta+SE with LD covariance)
  - SMR_Z_APPROXIMATION / HEIDI_Z_RATIO_DIAGNOSTIC (Z-only exploratory diagnostic)
  - Never equates NO_HETEROGENEITY_DETECTED with SHARED_CAUSALITY_PROVEN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from scipy.stats import chi2

from enter_coloc.types.lifted import Lifted, MissingReason


class HeterogeneityMethodKind(str, Enum):
    """Explicit method provenance for SMR and HEIDI."""

    SMR_REFERENCE = "SMR_REFERENCE"
    SMR_NATIVE_VALIDATED = "SMR_NATIVE_VALIDATED"
    SMR_Z_APPROXIMATION = "SMR_Z_APPROXIMATION"
    HEIDI_REFERENCE = "HEIDI_REFERENCE"
    HEIDI_NATIVE_VALIDATED = "HEIDI_NATIVE_VALIDATED"
    HEIDI_Z_RATIO_DIAGNOSTIC = "HEIDI_Z_RATIO_DIAGNOSTIC"


class HeterogeneityInterpretation(str, Enum):
    """Conservative heterogeneity interpretation (never claims shared causality proven)."""

    HETEROGENEITY_DETECTED = "HETEROGENEITY_DETECTED"
    NO_HETEROGENEITY_DETECTED = "NO_HETEROGENEITY_DETECTED"
    UNDERPOWERED = "UNDERPOWERED"
    INSUFFICIENT_INSTRUMENTS = "INSUFFICIENT_INSTRUMENTS"
    LD_INCONSISTENT = "LD_INCONSISTENT"
    INVALID_COVARIANCE = "INVALID_COVARIANCE"


@dataclass(frozen=True)
class SMRResult:
    """Effect-scale or Z-approximate SMR result."""

    t_smr: Lifted[float]
    p_value: Lifted[float]
    b_xy: Lifted[float]
    se_xy: Lifted[float]
    top_snp_index: Lifted[int]
    method_kind: HeterogeneityMethodKind

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_smr": self.t_smr.to_dict(),
            "p_value": self.p_value.to_dict(),
            "b_xy": self.b_xy.to_dict(),
            "se_xy": self.se_xy.to_dict(),
            "top_snp_index": self.top_snp_index.to_dict(),
            "method_kind": self.method_kind.value,
        }


@dataclass(frozen=True)
class HeterogeneityResult:
    """LD-aware HEIDI heterogeneity result with explicit rank, conditioning, and power status."""

    p_value: Lifted[float]
    n_candidates: int
    n_selected: int
    effective_rank: Lifted[float]
    instrument_strength: Lifted[float]
    covariance_valid: bool
    numerical_condition: Lifted[float]
    power_status: str
    interpretation: HeterogeneityInterpretation
    method_kind: HeterogeneityMethodKind
    shared_causality_proven: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_value": self.p_value.to_dict(),
            "n_candidates": int(self.n_candidates),
            "n_selected": int(self.n_selected),
            "effective_rank": self.effective_rank.to_dict(),
            "instrument_strength": self.instrument_strength.to_dict(),
            "covariance_valid": bool(self.covariance_valid),
            "numerical_condition": self.numerical_condition.to_dict(),
            "power_status": self.power_status,
            "interpretation": self.interpretation.value,
            "method_kind": self.method_kind.value,
            "shared_causality_proven": False,
        }


def select_heidi_instruments(
    z_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    top_snp: int,
    valid_indices: np.ndarray,
    *,
    r2_min: float = 0.05,
    r2_max: float = 0.90,
    z_eqtl_min: float = 2.0,
    max_instruments: int = 20,
) -> tuple[np.ndarray, int]:
    """Select cis-eQTL HEIDI instruments in [r2_min, r2_max] LD with the top eQTL."""
    r_top = ld_matrix[top_snp, valid_indices]
    r2_top = r_top ** 2
    cand_mask = (r2_top >= r2_min) & (r2_top <= r2_max) & (np.abs(z_eqtl[valid_indices]) >= z_eqtl_min)
    candidates = valid_indices[cand_mask]
    n_candidates = int(candidates.size)
    if n_candidates <= max_instruments:
        return candidates, n_candidates
    order = np.argsort(-np.abs(z_eqtl[candidates]))[:max_instruments]
    return candidates[order], n_candidates


def compute_smr_effect_scale(
    beta_gwas: np.ndarray,
    se_gwas: np.ndarray,
    beta_eqtl: np.ndarray,
    se_eqtl: np.ndarray,
) -> SMRResult:
    """Compute exact effect-scale SMR (Zhu et al. 2016) from beta and SE vectors."""
    bg = np.asarray(beta_gwas, dtype=np.float64)
    sg = np.asarray(se_gwas, dtype=np.float64)
    be = np.asarray(beta_eqtl, dtype=np.float64)
    se = np.asarray(se_eqtl, dtype=np.float64)
    mask = np.isfinite(bg) & np.isfinite(sg) & (sg > 0.0) & np.isfinite(be) & np.isfinite(se) & (se > 0.0)
    idx = np.where(mask)[0]
    if idx.size == 0:
        miss = Lifted.missing(MissingReason.INSUFFICIENT_SHARED_SNPS, sheet_ref="SMR")
        return SMRResult(miss, miss, miss, miss, miss, HeterogeneityMethodKind.SMR_NATIVE_VALIDATED)

    z_e = be[idx] / se[idx]
    top_pos = int(np.argmax(np.abs(z_e)))
    top_snp = int(idx[top_pos])
    zg = float(bg[top_snp] / sg[top_snp])
    ze = float(be[top_snp] / se[top_snp])
    if abs(ze) <= 1e-12:
        miss = Lifted.missing(MissingReason.INSUFFICIENT_INSTRUMENTS, sheet_ref="SMR")
        return SMRResult(miss, miss, miss, miss, Lifted.observed(top_snp), HeterogeneityMethodKind.SMR_NATIVE_VALIDATED)

    b_xy = float(bg[top_snp] / be[top_snp])
    # Delta-method variance of b_xy = bg / be
    var_xy = (sg[top_snp] ** 2) / (be[top_snp] ** 2) + ((bg[top_snp] ** 2) * (se[top_snp] ** 2)) / (be[top_snp] ** 4)
    se_xy = float(math.sqrt(max(var_xy, 1e-24)))
    denom = (zg ** 2) + (ze ** 2)
    t_smr = float((zg ** 2) * (ze ** 2) / denom) if denom > 1e-12 else 0.0
    p_smr = float(chi2.sf(t_smr, df=1))
    return SMRResult(
        t_smr=Lifted.observed(t_smr),
        p_value=Lifted.observed(p_smr),
        b_xy=Lifted.observed(b_xy),
        se_xy=Lifted.observed(se_xy),
        top_snp_index=Lifted.observed(top_snp),
        method_kind=HeterogeneityMethodKind.SMR_NATIVE_VALIDATED,
    )


def compute_heidi_effect_scale(
    beta_gwas: np.ndarray,
    se_gwas: np.ndarray,
    beta_eqtl: np.ndarray,
    se_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    *,
    min_heidi_snps: int = 3,
    adequate_power_snps: int = 5,
    heidi_p_threshold: float = 0.05,
    ridge: float = 1e-4,
) -> HeterogeneityResult:
    """Compute LD-aware effect-scale HEIDI heterogeneity test using Satterthwaite chi-square approximation."""
    bg = np.asarray(beta_gwas, dtype=np.float64)
    sg = np.asarray(se_gwas, dtype=np.float64)
    be = np.asarray(beta_eqtl, dtype=np.float64)
    se = np.asarray(se_eqtl, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)

    mask = np.isfinite(bg) & np.isfinite(sg) & (sg > 0.0) & np.isfinite(be) & np.isfinite(se) & (se > 0.0)
    idx = np.where(mask)[0]
    if idx.size == 0:
        miss = Lifted.missing(MissingReason.INSUFFICIENT_INSTRUMENTS, sheet_ref="HEIDI")
        return HeterogeneityResult(
            p_value=miss,
            n_candidates=0,
            n_selected=0,
            effective_rank=miss,
            instrument_strength=miss,
            covariance_valid=False,
            numerical_condition=miss,
            power_status="insufficient_instruments",
            interpretation=HeterogeneityInterpretation.INSUFFICIENT_INSTRUMENTS,
            method_kind=HeterogeneityMethodKind.HEIDI_NATIVE_VALIDATED,
        )

    z_e_full = np.full(bg.shape, np.nan, dtype=np.float64)
    z_e_full[idx] = be[idx] / se[idx]
    top_snp = int(idx[int(np.argmax(np.abs(z_e_full[idx])))])
    top_ze = float(abs(z_e_full[top_snp]))

    sel, n_cand = select_heidi_instruments(z_e_full, R, top_snp, idx)
    n_sel = int(sel.size)
    if n_sel < min_heidi_snps:
        miss = Lifted.missing(
            MissingReason.INSUFFICIENT_INSTRUMENTS,
            sheet_ref="HEIDI",
            detail=f"Selected {n_sel} HEIDI instruments (< {min_heidi_snps}).",
            metrics={"n_selected": n_sel, "min_heidi_snps": min_heidi_snps},
        )
        return HeterogeneityResult(
            p_value=miss,
            n_candidates=n_cand,
            n_selected=n_sel,
            effective_rank=miss,
            instrument_strength=Lifted.observed(top_ze),
            covariance_valid=False,
            numerical_condition=miss,
            power_status="insufficient_instruments",
            interpretation=HeterogeneityInterpretation.INSUFFICIENT_INSTRUMENTS,
            method_kind=HeterogeneityMethodKind.HEIDI_NATIVE_VALIDATED,
        )

    # Effect ratios b_xy(j) = bg_j / be_j and differences d_j = b_xy(j) - b_xy(top)
    b_top = float(bg[top_snp] / be[top_snp])
    b_sel = bg[sel] / be[sel]
    d = b_sel - b_top

    # Delta-method covariance of b_xy vector using LD matrix R:
    # Cov(b_i, b_j) ≈ R_ij * (sg_i*sg_j/(be_i*be_j) + (b_i*b_j*se_i*se_j)/(be_i*be_j))
    all_idx = np.concatenate([[top_snp], sel])
    R_sub = 0.5 * (R[np.ix_(all_idx, all_idx)] + R[np.ix_(all_idx, all_idx)].T)
    b_all = bg[all_idx] / be[all_idx]
    s_g_term = sg[all_idx] / be[all_idx]
    s_e_term = b_all * (se[all_idx] / be[all_idx])
    cov_b = R_sub * (np.outer(s_g_term, s_g_term) + np.outer(s_e_term, s_e_term))

    # Contrast matrix C maps [top, sel_1..sel_m] -> [sel_1 - top, ..., sel_m - top]
    C = np.zeros((n_sel, n_sel + 1), dtype=np.float64)
    C[:, 0] = -1.0
    for i in range(n_sel):
        C[i, i + 1] = 1.0
    cov_d = C @ cov_b @ C.T
    cov_d = 0.5 * (cov_d + cov_d.T)

    eigvals = np.linalg.eigvalsh(cov_d)
    min_eig = float(eigvals[0])
    max_eig = float(eigvals[-1])
    if not np.isfinite(max_eig) or max_eig <= 0.0:
        miss = Lifted.missing(MissingReason.INVALID_COVARIANCE, sheet_ref="HEIDI")
        return HeterogeneityResult(
            p_value=miss,
            n_candidates=n_cand,
            n_selected=n_sel,
            effective_rank=miss,
            instrument_strength=Lifted.observed(top_ze),
            covariance_valid=False,
            numerical_condition=miss,
            power_status="invalid_covariance",
            interpretation=HeterogeneityInterpretation.INVALID_COVARIANCE,
            method_kind=HeterogeneityMethodKind.HEIDI_NATIVE_VALIDATED,
        )

    cov_valid = bool(min_eig >= -1e-6 * max_eig)
    cov_reg = cov_d + max(ridge * max_eig, max(0.0, -min_eig) + 1e-10) * np.eye(n_sel)
    reg_eigs = np.linalg.eigvalsh(cov_reg)
    cond_num = float(reg_eigs[-1] / max(reg_eigs[0], 1e-15))
    pos_eigs = np.maximum(eigvals, 0.0)
    eff_rank = float((np.sum(pos_eigs) ** 2) / max(np.sum(pos_eigs ** 2), 1e-15))

    # Standardize by diagonal variances and apply Satterthwaite approximation on correlation matrix
    diag_var = np.maximum(np.diag(cov_reg), 1e-12)
    t_stat = float(np.sum((d ** 2) / diag_var))
    inv_sd = 1.0 / np.sqrt(diag_var)
    corr_d = cov_reg * np.outer(inv_sd, inv_sd)
    c_eigs = np.maximum(np.linalg.eigvalsh(corr_d), 0.0)
    tr1 = float(np.sum(c_eigs))
    tr2 = float(np.sum(c_eigs ** 2))
    if tr2 <= 1e-12:
        p_heidi = float(chi2.sf(t_stat, df=max(n_sel - 1, 1)))
    else:
        scale = tr2 / tr1
        df_eff = (tr1 ** 2) / tr2
        p_heidi = float(chi2.sf(t_stat / max(scale, 1e-12), df=max(df_eff, 1.0)))

    underpowered = bool(n_sel < adequate_power_snps or eff_rank < 2.0 or top_ze < 4.0)
    power_status = "underpowered" if underpowered else "adequate"
    if not cov_valid:
        interp = HeterogeneityInterpretation.LD_INCONSISTENT
    elif p_heidi < heidi_p_threshold:
        interp = HeterogeneityInterpretation.HETEROGENEITY_DETECTED
    elif underpowered:
        interp = HeterogeneityInterpretation.UNDERPOWERED
    else:
        interp = HeterogeneityInterpretation.NO_HETEROGENEITY_DETECTED

    return HeterogeneityResult(
        p_value=Lifted.observed(p_heidi),
        n_candidates=n_cand,
        n_selected=n_sel,
        effective_rank=Lifted.observed(eff_rank),
        instrument_strength=Lifted.observed(top_ze),
        covariance_valid=cov_valid,
        numerical_condition=Lifted.observed(cond_num),
        power_status=power_status,
        interpretation=interp,
        method_kind=HeterogeneityMethodKind.HEIDI_NATIVE_VALIDATED,
        shared_causality_proven=False,
    )
