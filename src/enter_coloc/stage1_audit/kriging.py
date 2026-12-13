"""Stage 1: P2-GramRate-ST Schur-Kriging LD Pre-Audit, Anti-Thinning Pre-Gate & Oai290-A Witness Lifting.

Implements:
- Gram-Schur positivity check on ancestry-matched LD panel R.
- Exact leave-one-out ridge-regularized conditional Kriging:
      z_hat_i = R_{i,-i} (R_{-i,-i} + lambda I)^{-1} z_{-i}
      eps_LD  = ||z - z_hat||_2 / ||z||_2
- Explicit kriging_rss LD-mismatch filter (logLR > 2 & |z| > 2) prior to Stage 2/3.
- Anti-Thinning Pre-Gate flagging loci with < 150 SNPs/Mb or < 50% 1000G EUR coverage
  as THINNED_DENSITY_WARNING and blocking H2 promotion.
- Allele-swap detection and quarantine (never silently zeroed; returns Lifted.missing).
- Explicit multi-ancestry variant-pair LD reporting (GRCh37/38 positions, EAFs, r^2,
  attenuation 1 - r^2_AFR/r^2_EUR, and LD source PLINK_1000G vs ENSEMBL_REST).
- Oai282-A scale separation between Z-scale and beta-scale inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enter_coloc.types.lifted import (
    Lifted,
    MissingReason,
    ScaledQuantity,
    ScaleTag,
    Witness,
)


@dataclass(frozen=True)
class AntiThinningConfig:
    """Configuration for Stage 1 Anti-Thinning Pre-Gate (v1.2.0)."""

    min_snps_per_mb: float = 150.0
    min_ref_coverage: float = 0.50


@dataclass(frozen=True)
class AntiThinningAudit:
    """Result of the Stage 1 Anti-Thinning density pre-gate."""

    n_snps: int
    window_mb: float
    snps_per_mb: float
    ref_1000g_eur_n_snps: int | None
    ref_coverage_fraction: float | None
    thinning_flag: bool
    warning_code: str | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_snps": int(self.n_snps),
            "window_mb": float(self.window_mb),
            "snps_per_mb": float(self.snps_per_mb),
            "ref_1000g_eur_n_snps": int(self.ref_1000g_eur_n_snps) if self.ref_1000g_eur_n_snps is not None else None,
            "ref_coverage_fraction": float(self.ref_coverage_fraction) if self.ref_coverage_fraction is not None else None,
            "thinning_flag": bool(self.thinning_flag),
            "warning_code": self.warning_code,
            "passed": bool(self.passed),
        }


def check_locus_snp_density(
    n_snps: int,
    *,
    window_mb: float = 1.0,
    ref_1000g_eur_n_snps: int | None = None,
    config: AntiThinningConfig | None = None,
) -> AntiThinningAudit:
    """Flag loci below configurable SNP density or 1000G EUR coverage floor as THINNED_DENSITY_WARNING."""
    cfg = config or AntiThinningConfig()
    w_mb = max(float(window_mb), 1e-6)
    density = float(n_snps) / w_mb
    cov: float | None = None
    if ref_1000g_eur_n_snps is not None and ref_1000g_eur_n_snps > 0:
        cov = float(n_snps) / float(ref_1000g_eur_n_snps)

    density_fail = density < cfg.min_snps_per_mb
    cov_fail = cov is not None and cov < cfg.min_ref_coverage
    flagged = bool(density_fail or cov_fail)

    return AntiThinningAudit(
        n_snps=int(n_snps),
        window_mb=w_mb,
        snps_per_mb=density,
        ref_1000g_eur_n_snps=int(ref_1000g_eur_n_snps) if ref_1000g_eur_n_snps is not None else None,
        ref_coverage_fraction=cov,
        thinning_flag=flagged,
        warning_code="THINNED_DENSITY_WARNING" if flagged else None,
        passed=not flagged,
    )


@dataclass(frozen=True)
class LDPreAuditConfig:
    """Configuration for Stage 1 Schur-Kriging LD Pre-Audit."""

    ridge_lambda: float = 0.05
    swap_z_threshold: float = 3.5
    swap_min_abs_z: float = 2.0
    kriging_z_threshold: float = 6.0
    max_eps_ld: float = 0.65
    min_gram_eigenvalue: float = -1e-2
    min_rank_ratio: float = 0.05
    min_schur_complement: float = 1e-4
    kriging_loglr_threshold: float = 2.0
    kriging_loglr_min_abs_z: float = 2.0
    kriging_loglr_alt_var: float = 10.0
    enable_kriging_rss_filter: bool = False


@dataclass(frozen=True)
class LDPreAuditResult:
    """Certified Stage 1 LD pre-audit output."""

    snp_ids: tuple[str, ...]
    lifted_z: tuple[Lifted[float], ...]
    z_hat: np.ndarray
    kriging_residuals: np.ndarray
    eps_ld: Lifted[float]
    min_eigenvalue: float
    effective_rank: int
    schur_min: float
    gram_schur_passed: bool
    allele_swapped_indices: tuple[int, ...]
    kriging_outlier_indices: tuple[int, ...]
    quarantined_indices: tuple[int, ...]
    clean_mask: np.ndarray
    scale_tag: ScaleTag
    kriging_loglr: np.ndarray | None = None
    kriging_loglr_mismatch_indices: tuple[int, ...] = ()

    @property
    def n_total(self) -> int:
        return len(self.snp_ids)

    @property
    def n_quarantined(self) -> int:
        return len(self.quarantined_indices)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_clean": int(np.sum(self.clean_mask)),
            "n_quarantined": self.n_quarantined,
            "allele_swapped_indices": list(self.allele_swapped_indices),
            "kriging_outlier_indices": list(self.kriging_outlier_indices),
            "kriging_loglr_mismatch_indices": list(self.kriging_loglr_mismatch_indices),
            "eps_ld": self.eps_ld.to_dict(),
            "min_eigenvalue": float(self.min_eigenvalue),
            "effective_rank": int(self.effective_rank),
            "schur_min": float(self.schur_min),
            "gram_schur_passed": bool(self.gram_schur_passed),
            "scale_tag": self.scale_tag.value,
        }


def kriging_rss_mismatch_filter(
    z_scores: np.ndarray,
    z_hat: np.ndarray,
    cond_var: np.ndarray,
    *,
    loglr_threshold: float = 2.0,
    min_abs_z: float = 2.0,
    alt_var_inflation: float = 10.0,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Compute SuSiE kriging_rss logLR LD-mismatch statistic and flag logLR > 2 & |z| > 2.

    Under the null (well-matched LD), (z_i - z_hat_i) ~ N(0, cond_var_i).
    Under the LD-mismatch alternative, variance inflates by alt_var_inflation * cond_var_i:
      logLR_i = 0.5 * [ (z_i - z_hat_i)^2 / s_i^2 - log(1 + alt_var) - (z_i - z_hat_i)^2 / (s_i^2 * (1 + alt_var)) ]
    """
    z = np.asarray(z_scores, dtype=np.float64)
    zh = np.asarray(z_hat, dtype=np.float64)
    s2 = np.maximum(np.asarray(cond_var, dtype=np.float64), 1e-6)
    p = z.size
    loglr = np.full(p, np.nan, dtype=np.float64)
    flagged: list[int] = []
    scale = 1.0 + max(float(alt_var_inflation), 1.0)
    log_scale = math.log(scale)

    for i in range(p):
        if not (math.isfinite(float(z[i])) and math.isfinite(float(zh[i]))):
            continue
        diff2 = float(z[i] - zh[i]) ** 2
        v0 = float(s2[i])
        v1 = v0 * scale
        val = 0.5 * ((diff2 / v0) - log_scale - (diff2 / v1))
        loglr[i] = val
        if val > loglr_threshold and abs(float(z[i])) > min_abs_z:
            flagged.append(i)
    return loglr, tuple(flagged)


def compute_beta_to_z(
    beta: np.ndarray,
    se: np.ndarray,
) -> tuple[list[Lifted[ScaledQuantity]], np.ndarray]:
    """Convert raw beta & se to Oai282-A tagged Z-scale quantities without silent zeroing."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    se_arr = np.asarray(se, dtype=np.float64)
    if beta_arr.shape != se_arr.shape:
        raise ValueError("beta and se must have identical shapes.")

    lifted_quantities: list[Lifted[ScaledQuantity]] = []
    z_raw = np.full(beta_arr.shape, np.nan, dtype=np.float64)
    for i in range(beta_arr.size):
        b_i = float(beta_arr[i])
        s_i = float(se_arr[i])
        if not (np.isfinite(b_i) and np.isfinite(s_i) and s_i > 0.0):
            lifted_quantities.append(
                Lifted.missing(
                    MissingReason.MISSING_SNP,
                    sheet_ref="Oai282-A",
                    detail="Non-finite beta or non-positive SE; quarantined as ⊥_MISS.",
                    metrics={"index": i},
                )
            )
        else:
            q_beta = ScaledQuantity(value=b_i, scale=ScaleTag.BETA_SCALE, se=s_i)
            q_z = q_beta.to_z()
            lifted_quantities.append(Lifted.observed(q_z))
            z_raw[i] = q_z.value
    return lifted_quantities, z_raw


def schur_kriging_audit(
    z_scores: np.ndarray,
    ld_matrix: np.ndarray,
    snp_ids: Sequence[str] | None = None,
    config: LDPreAuditConfig | None = None,
) -> LDPreAuditResult:
    """Run P2-GramRate-ST Gram-Schur positivity and leave-one-out ridge Kriging audit.

    Computes exact leave-one-out ridge Kriging predictions:
        z_hat_i = R_{i,-i} (R_{-i,-i} + lambda I)^{-1} z_{-i}
    via the block-inverse identity on A = R + lambda I, P = A^{-1}:
        z_hat_i = z_i - (P z)_i / P_{ii}
        schur_i = 1 / P_{ii} - lambda
    """
    cfg = config or LDPreAuditConfig()
    z = np.asarray(z_scores, dtype=np.float64).copy()
    R = np.asarray(ld_matrix, dtype=np.float64)
    p = z.size

    if R.shape != (p, p):
        raise ValueError(f"LD matrix shape {R.shape} does not match z length {p}.")

    ids = tuple(snp_ids) if snp_ids is not None else tuple(f"rs{i}" for i in range(p))
    if len(ids) != p:
        raise ValueError("snp_ids length must match z_scores length.")

    # Symmetrize R for spectral audit
    R_sym = 0.5 * (R + R.T)
    eigvals = np.linalg.eigvalsh(R_sym)
    min_eig = float(eigvals[0]) if p > 0 else 0.0
    eff_rank = int(np.sum(eigvals > 1e-6))

    # Check PSD & rank deficiency (P2-GramRate-ST)
    rank_ratio = eff_rank / max(p, 1)
    gram_psd_ok = min_eig >= cfg.min_gram_eigenvalue
    rank_ok = rank_ratio >= cfg.min_rank_ratio

    # Identify initially missing (NaN/Inf) entries
    finite_mask = np.isfinite(z)

    if not gram_psd_ok or not rank_ok or int(np.sum(finite_mask)) < 2:
        reason = (
            MissingReason.NON_PSD_GRAM_SCHUR
            if not gram_psd_ok
            else (
                MissingReason.RANK_DEFICIENT_LD
                if not rank_ok
                else MissingReason.UNDERPOWERED_OVERLAP
            )
        )
        witness = Witness.create(
            sheet_ref="P2-GramRate-ST",
            detail="LD panel failed Gram-Schur positivity or rank sufficiency audit.",
            metrics={
                "min_eigenvalue": min_eig,
                "effective_rank": eff_rank,
                "rank_ratio": rank_ratio,
                "n_finite_z": int(np.sum(finite_mask)),
            },
        )
        lifted_all = tuple(Lifted.missing(reason, witness=witness) for _ in range(p))
        return LDPreAuditResult(
            snp_ids=ids,
            lifted_z=lifted_all,
            z_hat=np.full(p, np.nan, dtype=np.float64),
            kriging_residuals=np.full(p, np.nan, dtype=np.float64),
            eps_ld=Lifted.missing(reason, witness=witness),
            min_eigenvalue=min_eig,
            effective_rank=eff_rank,
            schur_min=0.0,
            gram_schur_passed=False,
            allele_swapped_indices=(),
            kriging_outlier_indices=(),
            quarantined_indices=tuple(range(p)),
            clean_mask=np.zeros(p, dtype=bool),
            scale_tag=ScaleTag.Z_SCALE,
            kriging_loglr=np.full(p, np.nan, dtype=np.float64),
            kriging_loglr_mismatch_indices=(),
        )

    # Restrict ridge Kriging to finite-Z SNPs so missing entries never inject 0.0
    obs_idx = np.where(finite_mask)[0]
    z_obs = z[obs_idx]
    R_obs = R_sym[np.ix_(obs_idx, obs_idx)]
    p_obs = obs_idx.size

    # Ensure numerical PSD before ridge inversion by clipping tiny negative noise
    lam = float(max(cfg.ridge_lambda, 1e-6))
    A = R_obs + lam * np.eye(p_obs, dtype=np.float64)
    if min_eig < 0.0:
        A = A + (-min_eig + 1e-6) * np.eye(p_obs, dtype=np.float64)

    P = np.linalg.inv(A)
    P_diag = np.diag(P)
    Pz = P @ z_obs

    # Exact leave-one-out ridge Kriging prediction
    z_hat_obs = z_obs - (Pz / P_diag)

    # Schur complement s_i = 1 - R_{i,-i} (R_{-i,-i} + lam I)^{-1} R_{-i,i}
    schur_obs = (1.0 / P_diag) - (lam + max(0.0, -min_eig))
    schur_min = float(np.min(schur_obs))
    gram_schur_passed = bool(gram_psd_ok and rank_ok and schur_min >= -1e-2)

    # Conditional residual SD under LD model (calibrated with ridge floor)
    cond_var_obs = np.maximum(1.0 / P_diag, cfg.min_schur_complement)
    cond_sd = np.sqrt(cond_var_obs)
    resid_obs = (z_obs - z_hat_obs) / cond_sd

    z_hat_full = np.full(p, np.nan, dtype=np.float64)
    resid_full = np.full(p, np.nan, dtype=np.float64)
    cond_var_full = np.full(p, np.nan, dtype=np.float64)
    z_hat_full[obs_idx] = z_hat_obs
    resid_full[obs_idx] = resid_obs
    cond_var_full[obs_idx] = cond_var_obs

    # Compute kriging_rss logLR mismatch scores
    loglr_full, loglr_flagged = kriging_rss_mismatch_filter(
        z,
        z_hat_full,
        cond_var_full,
        loglr_threshold=cfg.kriging_loglr_threshold,
        min_abs_z=cfg.kriging_loglr_min_abs_z,
        alt_var_inflation=cfg.kriging_loglr_alt_var,
    )
    loglr_flagged_set = set(loglr_flagged)

    # Global LD mismatch metric eps_LD = ||z - z_hat||_2 / ||z||_2
    z_norm = float(np.linalg.norm(z_obs))
    if z_norm > 1e-12:
        eps_val = float(np.linalg.norm(z_obs - z_hat_obs) / z_norm)
        eps_lifted: Lifted[float] = Lifted.observed(eps_val)
    else:
        eps_lifted = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="P2-GramRate-ST",
            detail="Zero Z-score norm; eps_LD undefined.",
        )

    lifted_list: list[Lifted[float]] = []
    swapped: list[int] = []
    outliers: list[int] = []
    quarantined: list[int] = []
    clean_mask = np.zeros(p, dtype=bool)

    for i in range(p):
        if not finite_mask[i]:
            lifted_list.append(
                Lifted.missing(
                    MissingReason.MISSING_SNP,
                    sheet_ref="Oai290-A",
                    detail=f"SNP {ids[i]} missing in input summary statistics.",
                    metrics={"snp_id": ids[i], "index": i},
                )
            )
            quarantined.append(i)
            continue

        zi = float(z[i])
        zhati = float(z_hat_full[i])
        ri = float(resid_full[i])

        is_sign_flipped = (
            zi * zhati < 0.0
            and abs(zi) >= cfg.swap_min_abs_z
            and abs(zhati) >= 0.5 * cfg.swap_min_abs_z
            and abs(ri) >= cfg.swap_z_threshold
            and abs(zi + zhati) < 0.75 * abs(zi - zhati)
        )
        is_kriging_outlier = abs(ri) >= cfg.kriging_z_threshold
        is_loglr_mismatch = cfg.enable_kriging_rss_filter and (i in loglr_flagged_set)

        if is_sign_flipped:
            swapped.append(i)
            quarantined.append(i)
            lifted_list.append(
                Lifted.missing(
                    MissingReason.ALLELE_SWAP_QUARANTINED,
                    sheet_ref="P2-GramRate-ST",
                    detail=f"SNP {ids[i]} quarantined for allele-swap mismatch.",
                    metrics={"snp_id": ids[i], "z_obs": zi, "z_hat": zhati, "kriging_t": ri},
                )
            )
        elif is_kriging_outlier:
            outliers.append(i)
            quarantined.append(i)
            lifted_list.append(
                Lifted.missing(
                    MissingReason.KRIGING_RESIDUAL_EXCEEDED,
                    sheet_ref="P2-GramRate-ST",
                    detail=f"SNP {ids[i]} exceeded conditional Kriging residual threshold.",
                    metrics={"snp_id": ids[i], "z_obs": zi, "z_hat": zhati, "kriging_t": ri},
                )
            )
        elif is_loglr_mismatch:
            outliers.append(i)
            quarantined.append(i)
            lifted_list.append(
                Lifted.missing(
                    MissingReason.KRIGING_LOGR_MISMATCH,
                    sheet_ref="P2-GramRate-ST",
                    detail=f"SNP {ids[i]} flagged by kriging_rss filter (logLR > {cfg.kriging_loglr_threshold} & |z| > {cfg.kriging_loglr_min_abs_z}).",
                    metrics={"snp_id": ids[i], "z_obs": zi, "z_hat": zhati, "logLR": float(loglr_full[i])},
                )
            )
        else:
            clean_mask[i] = True
            lifted_list.append(Lifted.observed(zi))

    return LDPreAuditResult(
        snp_ids=ids,
        lifted_z=tuple(lifted_list),
        z_hat=z_hat_full,
        kriging_residuals=resid_full,
        eps_ld=eps_lifted,
        min_eigenvalue=min_eig,
        effective_rank=eff_rank,
        schur_min=schur_min,
        gram_schur_passed=gram_schur_passed,
        allele_swapped_indices=tuple(swapped),
        kriging_outlier_indices=tuple(outliers),
        quarantined_indices=tuple(quarantined),
        clean_mask=clean_mask,
        scale_tag=ScaleTag.Z_SCALE,
        kriging_loglr=loglr_full,
        kriging_loglr_mismatch_indices=loglr_flagged,
    )


def validate_matched_pair_ld_across_ancestries(
    *,
    ld_by_ancestry: dict[str, np.ndarray],
    snp_ids: list[str],
    snp_a: str,
    snp_b: str,
    eps_op: float = 0.0,
    is_mhc: bool = False,
    positions_grch37: Mapping[str, int] | None = None,
    positions_grch38: Mapping[str, int] | None = None,
    eaf_by_ancestry: Mapping[str, Mapping[str, float]] | None = None,
    ld_source: str = "PLINK_1000G",
) -> dict[str, Any]:
    """Audit matched-SNP-pair LD decoupling across EUR/AFR/EAS with explicit variant-pair reporting."""
    from enter_coloc._compat import classify_ld_decoupling, compute_matched_pair_r2

    if ld_source not in ("PLINK_1000G", "ENSEMBL_REST"):
        raise ValueError(f"Unsupported ld_source '{ld_source}'; expected 'PLINK_1000G' or 'ENSEMBL_REST'.")

    r2_eur = compute_matched_pair_r2(ld_by_ancestry["EUR"], snp_ids, snp_a, snp_b) if "EUR" in ld_by_ancestry else float("nan")
    r2_afr = compute_matched_pair_r2(ld_by_ancestry["AFR"], snp_ids, snp_a, snp_b) if "AFR" in ld_by_ancestry else float("nan")
    r2_eas = compute_matched_pair_r2(ld_by_ancestry["EAS"], snp_ids, snp_a, snp_b) if "EAS" in ld_by_ancestry else float("nan")

    res = classify_ld_decoupling(
        snp_pair=(snp_a, snp_b),
        r2_eur=r2_eur,
        r2_afr=r2_afr,
        r2_eas=r2_eas,
        eps_op=eps_op,
        is_mhc=is_mhc,
    )
    rel_attenuation = (
        round(float(1.0 - r2_afr / r2_eur), 4)
        if math.isfinite(r2_eur) and math.isfinite(r2_afr) and r2_eur > 0.0
        else float("nan")
    )

    eaf_report: dict[str, dict[str, float | None]] = {}
    if eaf_by_ancestry is not None:
        for anc, mapping in eaf_by_ancestry.items():
            eaf_report[anc] = {
                snp_a: float(mapping[snp_a]) if snp_a in mapping else None,
                snp_b: float(mapping[snp_b]) if snp_b in mapping else None,
            }

    res.update(
        {
            "snp1": snp_a,
            "snp2": snp_b,
            "grch37_positions": {
                snp_a: int(positions_grch37[snp_a]) if positions_grch37 and snp_a in positions_grch37 else None,
                snp_b: int(positions_grch37[snp_b]) if positions_grch37 and snp_b in positions_grch37 else None,
            },
            "grch38_positions": {
                snp_a: int(positions_grch38[snp_a]) if positions_grch38 and snp_a in positions_grch38 else None,
                snp_b: int(positions_grch38[snp_b]) if positions_grch38 and snp_b in positions_grch38 else None,
            },
            "eaf_by_ancestry": eaf_report,
            "relative_attenuation_afr_vs_eur": rel_attenuation,
            "ld_source": ld_source,
        }
    )
    return res
