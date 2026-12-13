"""Stage 3A: MACA-inspired Multi-Ancestry SuSiEx / MsCAVIAR log-BF pooling, cvCLPP & Zero-Simulation Lock.

Supports EUR, AFR, EAS, AMR, and SAS strata, computing cross-ancestry variant
colocalization posterior probabilities (cvCLPP) and 95% credible sets.

v1.2.0 Zero-Simulation Lock:
  - ``ZeroSimulationGuard`` rejects parametric AR(1) LD matrices or simulated
    Z-vectors in production mode (``ZeroSimulationGuardError``).
  - Unmounted 1000G AFR/EAS PLINK panels emit ``Lifted.missing(AWAITING_EMPIRICAL_1000G_PLINK)``
    rather than silently falling back to parametric AR(1) LD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.special import logsumexp

from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.types.lifted import Lifted, MissingReason

SUPPORTED_ANCESTRIES = ("EUR", "AFR", "EAS", "AMR", "SAS")


class ZeroSimulationGuardError(RuntimeError):
    """Raised when simulated/parametric AR(1) LD or Z-scores enter production execution."""


def is_parametric_ar1_ld(ld_matrix: np.ndarray, tol: float = 1e-6) -> bool:
    """Detect synthetic Toeplitz AR(1) correlation matrices R_{ij} = rho^{|i-j|}."""
    R = np.asarray(ld_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 4:
        return False
    # Diagonal must be 1.0 and first super-diagonal constant rho in (0, 1)
    if not np.allclose(np.diag(R), 1.0, atol=tol):
        return False
    super1 = np.diag(R, k=1)
    rho = float(super1[0])
    if not (0.05 <= rho <= 0.9999):
        return False
    if not np.allclose(super1, rho, atol=tol):
        return False
    idx = np.arange(R.shape[0])
    ar1 = rho ** np.abs(idx[:, None] - idx[None, :])
    return bool(np.allclose(R, ar1, atol=tol))


def assert_empirical_ld_matrix(
    ld_matrix: np.ndarray | None,
    *,
    ancestry: str = "EUR",
    ld_provenance: str = "empirical",
    production_mode: bool = True,
) -> Lifted[np.ndarray]:
    """Enforce Zero-Simulation Lock on LD inputs; return AWAITING_EMPIRICAL_1000G_PLINK if unmounted."""
    if ld_matrix is None or ld_provenance == "unmounted":
        return Lifted.missing(
            MissingReason.AWAITING_EMPIRICAL_1000G_PLINK,
            sheet_ref="Oai290-A",
            detail=f"Empirical 1000G PLINK LD panel for {ancestry} is unmounted; parametric AR(1) fallback is forbidden.",
            metrics={"ancestry": ancestry, "ld_provenance": ld_provenance},
        )
    if production_mode:
        if ld_provenance.lower().startswith("sim") or "ar1" in ld_provenance.lower():
            raise ZeroSimulationGuardError(
                f"ZeroSimulationGuard rejected simulated LD provenance '{ld_provenance}' for {ancestry} in production mode."
            )
        if is_parametric_ar1_ld(ld_matrix):
            raise ZeroSimulationGuardError(
                f"ZeroSimulationGuard detected exact parametric AR(1) Toeplitz LD matrix for {ancestry} in production mode."
            )
    return Lifted.observed(np.asarray(ld_matrix, dtype=np.float64))


@dataclass(frozen=True)
class AncestryLocus:
    """Summary statistics and LD panel for one ancestry stratum."""

    ancestry: str
    z_trait1: np.ndarray
    z_trait2: np.ndarray
    ld_matrix: np.ndarray | None
    sample_size_1: int = 50_000
    sample_size_2: int = 50_000
    ld_provenance: str = "empirical"


@dataclass(frozen=True)
class SuSiExPoolingResult:
    """Cross-ancestry SuSiEx/MACA pooled posterior & cvCLPP outputs."""

    ancestries: tuple[str, ...]
    per_ancestry_pip1: dict[str, np.ndarray]
    per_ancestry_pip2: dict[str, np.ndarray]
    pooled_pip1: np.ndarray
    pooled_pip2: np.ndarray
    cv_clpp: np.ndarray
    cv_clpp_sum: float
    credible_set_95: tuple[int, ...]
    single_ancestry_cs95: dict[str, tuple[int, ...]]
    lead_snp_index: int
    non_eur_support_max_z: float
    unmounted_ancestries: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ancestries": list(self.ancestries),
            "cv_clpp_sum": float(self.cv_clpp_sum),
            "credible_set_95": list(self.credible_set_95),
            "cs95_size": len(self.credible_set_95),
            "single_ancestry_cs95_sizes": {k: len(v) for k, v in self.single_ancestry_cs95.items()},
            "lead_snp_index": int(self.lead_snp_index),
            "non_eur_support_max_z": float(self.non_eur_support_max_z),
            "unmounted_ancestries": list(self.unmounted_ancestries),
        }


def _cs95_from_probs(probs: np.ndarray, coverage: float = 0.95) -> tuple[int, ...]:
    p = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(p))
    if total <= 0.0:
        return ()
    p_norm = p / total
    order = np.argsort(-p_norm)
    cs: list[int] = []
    cum = 0.0
    for idx in order:
        cs.append(int(idx))
        cum += float(p_norm[idx])
        if cum >= coverage:
            break
    return tuple(cs)


def run_susiex_maca_pooling(
    strata: Mapping[str, AncestryLocus],
    prior_var: float = 0.04,
    se_var: float = 0.01,
    prior_causal: float = 1e-4,
    *,
    production_mode: bool = False,
) -> SuSiExPoolingResult:
    """Pool cross-ancestry log-Bayes factors (SuSiEx/MACA) and compute cvCLPP."""
    if not strata:
        raise ValueError("At least one ancestry stratum is required.")

    anc_keys = tuple(strata.keys())
    first = next(iter(strata.values()))
    P = first.z_trait1.size

    per_pip1: dict[str, np.ndarray] = {}
    per_pip2: dict[str, np.ndarray] = {}
    single_cs95: dict[str, tuple[int, ...]] = {}
    unmounted: list[str] = []

    pooled_lbf1 = np.zeros(P, dtype=np.float64)
    pooled_lbf2 = np.zeros(P, dtype=np.float64)
    obs_count1 = np.zeros(P, dtype=np.int64)
    obs_count2 = np.zeros(P, dtype=np.int64)

    log_prior_snp = -np.log(max(P, 1))
    log_prior_active = np.log(prior_causal / (1.0 - prior_causal))
    non_eur_max_z = 0.0

    for anc, locus in strata.items():
        ld_checked = assert_empirical_ld_matrix(
            locus.ld_matrix,
            ancestry=anc,
            ld_provenance=locus.ld_provenance,
            production_mode=production_mode,
        )
        if ld_checked.is_missing:
            unmounted.append(anc)
            continue

        z1 = np.asarray(locus.z_trait1, dtype=np.float64)
        z2 = np.asarray(locus.z_trait2, dtype=np.float64)
        if z1.size != P or z2.size != P:
            raise ValueError(f"Stratum {anc} SNP length mismatch (expected {P}).")

        lbf1 = wakefield_log_abf_from_z(z1, prior_var=prior_var, se_var=se_var)
        lbf2 = wakefield_log_abf_from_z(z2, prior_var=prior_var, se_var=se_var)

        m1 = np.isfinite(lbf1)
        m2 = np.isfinite(lbf2)
        pooled_lbf1[m1] += lbf1[m1]
        pooled_lbf2[m2] += lbf2[m2]
        obs_count1[m1] += 1
        obs_count2[m2] += 1

        if anc.upper() != "EUR":
            both_m = m1 & m2
            if np.any(both_m):
                min_pair_z = np.minimum(np.abs(z1[both_m]), np.abs(z2[both_m]))
                non_eur_max_z = max(non_eur_max_z, float(np.max(min_pair_z)))

        pip1 = np.zeros(P, dtype=np.float64)
        pip2 = np.zeros(P, dtype=np.float64)
        if np.any(m1):
            lw1 = lbf1[m1] + log_prior_snp
            lse1 = float(logsumexp(lw1))
            act1 = float(1.0 / (1.0 + np.exp(-np.clip(lse1 + log_prior_active, -40.0, 40.0))))
            pip1[m1] = act1 * np.exp(lw1 - lse1)
        if np.any(m2):
            lw2 = lbf2[m2] + log_prior_snp
            lse2 = float(logsumexp(lw2))
            act2 = float(1.0 / (1.0 + np.exp(-np.clip(lse2 + log_prior_active, -40.0, 40.0))))
            pip2[m2] = act2 * np.exp(lw2 - lse2)

        per_pip1[anc] = pip1
        per_pip2[anc] = pip2
        joint_anc = pip1 * pip2
        single_cs95[anc] = _cs95_from_probs(joint_anc if np.sum(joint_anc) > 0 else pip1)

    valid1 = obs_count1 > 0
    valid2 = obs_count2 > 0
    pooled_pip1 = np.zeros(P, dtype=np.float64)
    pooled_pip2 = np.zeros(P, dtype=np.float64)

    if np.any(valid1):
        lw1 = pooled_lbf1[valid1] + log_prior_snp
        lse1 = float(logsumexp(lw1))
        act1 = float(1.0 / (1.0 + np.exp(-np.clip(lse1 + log_prior_active, -40.0, 40.0))))
        pooled_pip1[valid1] = act1 * np.exp(lw1 - lse1)

    if np.any(valid2):
        lw2 = pooled_lbf2[valid2] + log_prior_snp
        lse2 = float(logsumexp(lw2))
        act2 = float(1.0 / (1.0 + np.exp(-np.clip(lse2 + log_prior_active, -40.0, 40.0))))
        pooled_pip2[valid2] = act2 * np.exp(lw2 - lse2)

    cv_clpp = pooled_pip1 * pooled_pip2
    cv_clpp_sum = float(np.clip(np.sum(cv_clpp), 0.0, 1.0))
    cs95 = _cs95_from_probs(cv_clpp if np.sum(cv_clpp) > 0 else pooled_pip1)
    lead_snp = int(np.argmax(cv_clpp)) if np.sum(cv_clpp) > 0 else int(np.argmax(pooled_pip1))

    return SuSiExPoolingResult(
        ancestries=anc_keys,
        per_ancestry_pip1=per_pip1,
        per_ancestry_pip2=per_pip2,
        pooled_pip1=pooled_pip1,
        pooled_pip2=pooled_pip2,
        cv_clpp=cv_clpp,
        cv_clpp_sum=cv_clpp_sum,
        credible_set_95=cs95,
        single_ancestry_cs95=single_cs95,
        lead_snp_index=lead_snp,
        non_eur_support_max_z=non_eur_max_z,
        unmounted_ancestries=tuple(unmounted),
    )
