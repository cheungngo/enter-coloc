"""Stage 3B: VPVNP-CAT0-Price-A κ_anc Fréchet-mean contraction & P1-Subspace-A decoupling.

Distinguishes genuine cross-ancestry causal narrowing under differential LD from
EUR LD plateau traps or ancestry-specific low-rank LD divergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class CAT0ContractionCertificate:
    """VPVNP-CAT0-Price-A Fréchet-mean contraction certificate."""

    kappa_anc: float
    eur_eff_support: float
    pooled_eff_support: float
    mean_hellinger_overlap: float
    eur_flatness_trap_flagged: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "VPVNP-CAT0-Price-A",
            "kappa_anc": float(self.kappa_anc),
            "eur_eff_support": float(self.eur_eff_support),
            "pooled_eff_support": float(self.pooled_eff_support),
            "mean_hellinger_overlap": float(self.mean_hellinger_overlap),
            "eur_flatness_trap_flagged": bool(self.eur_flatness_trap_flagged),
            "passed": bool(self.passed),
        }


@dataclass(frozen=True)
class SubspaceDecouplingCertificate:
    """P1-Subspace-A / X-Horizon-Slack-ST spectral LD subspace decoupling certificate."""

    subspace_rank: int
    pairwise_decoupling: dict[str, float]
    max_decoupling: float
    horizon_slack_threshold: float
    decoupled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_refs": ["P1-Subspace-A", "X-Horizon-Slack-ST"],
            "subspace_rank": int(self.subspace_rank),
            "pairwise_decoupling": {k: float(v) for k, v in self.pairwise_decoupling.items()},
            "max_decoupling": float(self.max_decoupling),
            "horizon_slack_threshold": float(self.horizon_slack_threshold),
            "decoupled": bool(self.decoupled),
        }


def _effective_support(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(p))
    if total <= 1e-15:
        return float(p.size)
    p = p / total
    pos = p[p > 1e-15]
    entropy = -float(np.sum(pos * np.log(pos)))
    return float(np.exp(entropy))


def compute_cat0_contraction(
    per_ancestry_posteriors: Mapping[str, np.ndarray],
    pooled_posterior: np.ndarray,
    non_eur_support_max_z: float,
    min_non_eur_z: float = 2.5,
    flatness_support_ratio: float = 0.25,
) -> CAT0ContractionCertificate:
    """Compute VPVNP-CAT0-Price-A κ_anc Fréchet-mean contraction index.

    On the CAT(0) positive-orthant sphere (square-root / Hellinger embedding),
    genuine cross-ancestry narrowing contracts the Fréchet mean posterior
    relative to single-ancestry EUR while maintaining non-trivial overlap with
    non-EUR strata. If EUR is a diffuse LD plateau with no real non-EUR signal,
    the EUR-flatness trap is flagged.
    """
    P = pooled_posterior.size
    pooled_eff = _effective_support(pooled_posterior)

    # Identify EUR baseline (or first stratum if EUR absent)
    eur_key = "EUR" if "EUR" in per_ancestry_posteriors else next(iter(per_ancestry_posteriors))
    eur_post = np.asarray(per_ancestry_posteriors[eur_key], dtype=np.float64)
    eur_eff = _effective_support(eur_post)

    # Compute Hellinger / Bhattacharyya overlap between EUR and non-EUR posteriors
    eur_norm = eur_post / max(float(np.sum(eur_post)), 1e-15)
    overlaps: list[float] = []
    for anc, post in per_ancestry_posteriors.items():
        if anc == eur_key:
            continue
        p_norm = post / max(float(np.sum(post)), 1e-15)
        bc = float(np.sum(np.sqrt(np.maximum(eur_norm * p_norm, 0.0))))
        overlaps.append(bc)

    mean_overlap = float(np.mean(overlaps)) if overlaps else 1.0

    # Contraction index kappa_anc = (1 - pooled_eff / eur_eff) * overlap_weight
    raw_contraction = 1.0 - (pooled_eff / max(eur_eff, 1e-12))
    # Flag EUR flatness trap when multi-ancestry strata exist but non-EUR has weak/absent signal
    # OR EUR posterior is diffuse plateau without non-EUR confirmation
    has_non_eur = len(overlaps) > 0
    eur_is_diffuse = (eur_eff / max(P, 1)) >= flatness_support_ratio
    non_eur_absent = has_non_eur and (non_eur_support_max_z < min_non_eur_z)
    eur_flatness_trap = bool(non_eur_absent or (has_non_eur and eur_is_diffuse and mean_overlap < 0.25))

    if eur_flatness_trap:
        kappa_anc = float(min(0.0, raw_contraction - 0.5))
    else:
        kappa_anc = float(raw_contraction * (0.5 + 0.5 * mean_overlap))

    passed = bool(not eur_flatness_trap)
    return CAT0ContractionCertificate(
        kappa_anc=kappa_anc,
        eur_eff_support=eur_eff,
        pooled_eff_support=pooled_eff,
        mean_hellinger_overlap=mean_overlap,
        eur_flatness_trap_flagged=eur_flatness_trap,
        passed=passed,
    )


def compute_subspace_decoupling(
    ld_matrices: Mapping[str, np.ndarray],
    subspace_rank: int = 5,
    horizon_slack_threshold: float = 0.85,
) -> SubspaceDecouplingCertificate:
    """Compute P1-Subspace-A / X-Horizon-Slack-ST Grassmannian LD subspace decoupling."""
    keys = list(ld_matrices.keys())
    if len(keys) < 2:
        return SubspaceDecouplingCertificate(
            subspace_rank=subspace_rank,
            pairwise_decoupling={},
            max_decoupling=0.0,
            horizon_slack_threshold=horizon_slack_threshold,
            decoupled=False,
        )

    bases: dict[str, np.ndarray] = {}
    eff_rank = subspace_rank
    for k, R in ld_matrices.items():
        R_sym = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
        eff_rank = min(eff_rank, R_sym.shape[0])
        eigvals, eigvecs = np.linalg.eigh(R_sym)
        # Top-r eigenvectors
        bases[k] = eigvecs[:, -eff_rank:]

    pairwise: dict[str, float] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            svals = np.linalg.svd(bases[a].T @ bases[b], compute_uv=False)
            cos2_mean = float(np.mean(np.clip(svals, 0.0, 1.0) ** 2))
            decoupling = float(np.clip(1.0 - cos2_mean, 0.0, 1.0))
            pairwise[f"{a}_vs_{b}"] = decoupling

    max_dec = float(max(pairwise.values())) if pairwise else 0.0
    return SubspaceDecouplingCertificate(
        subspace_rank=eff_rank,
        pairwise_decoupling=pairwise,
        max_decoupling=max_dec,
        horizon_slack_threshold=horizon_slack_threshold,
        decoupled=bool(max_dec >= horizon_slack_threshold),
    )
