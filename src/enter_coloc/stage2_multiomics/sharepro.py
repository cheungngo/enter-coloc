"""Stage 2B: SharePro-inspired sparse-projection LD effect-group variational inference.

Resolves multiple correlated causal signals per locus using LD effect groups
and coordinate-ascent variational ELBO updates while strictly respecting
per-trait missing SNP masks (⊥_MISS != 0.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class ShareProConfig:
    """Configuration for sparse-projection LD effect-group variational inference."""

    max_effect_groups: int = 5
    prior_var: float = 0.04
    max_iter: int = 25
    tol: float = 1e-4
    ridge_floor: float = 0.05


@dataclass(frozen=True)
class EffectGroupPosterior:
    """Posterior summary for one LD effect group across K traits."""

    group_id: int
    snp_pip: np.ndarray          # shape (K, P): per-trait posterior inclusion probability
    shared_snp_pip: np.ndarray   # shape (P,): pooled shared-effect SNP posterior
    credible_set_95: tuple[int, ...]
    lead_snp: int
    group_coloc_prob: float
    active_traits: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "lead_snp": int(self.lead_snp),
            "credible_set_95": list(self.credible_set_95),
            "group_coloc_prob": float(self.group_coloc_prob),
            "active_traits": list(self.active_traits),
        }


@dataclass(frozen=True)
class ShareProResult:
    """Variational inference outputs across all LD effect groups."""

    groups: tuple[EffectGroupPosterior, ...]
    elbo_trace: tuple[float, ...]
    converged: bool
    trait_pip: np.ndarray        # shape (K, P): 1 - prod_g (1 - pip_{g,k,j})

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_groups": len(self.groups),
            "converged": self.converged,
            "final_elbo": float(self.elbo_trace[-1]) if self.elbo_trace else 0.0,
            "groups": [g.to_dict() for g in self.groups],
        }


def wakefield_log_abf_from_z(
    z: np.ndarray,
    prior_var: float = 0.04,
    se_var: float = 0.01,
) -> np.ndarray:
    """Compute Wakefield approximate log Bayes factor from Z-scores.

    Preserves NaN entries without coercing them to 0.0.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    r = prior_var / (prior_var + se_var)
    out = np.full_like(z_arr, np.nan, dtype=np.float64)
    mask = np.isfinite(z_arr)
    out[mask] = 0.5 * (np.log(1.0 - r) + r * (z_arr[mask] ** 2))
    return out


def run_sharepro_variational(
    z_matrix: np.ndarray,
    ld_matrix: np.ndarray,
    init_peaks: list[int] | None = None,
    config: ShareProConfig | None = None,
) -> ShareProResult:
    """Run SharePro-style sparse-projection LD effect-group variational inference."""
    cfg = config or ShareProConfig()
    Z = np.asarray(z_matrix, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)
    K, P = Z.shape
    obs_mask = np.isfinite(Z)

    # Regularize LD slightly per Stage 1 Weyl floor
    R_reg = 0.5 * (R + R.T)
    R_reg = (1.0 - cfg.ridge_floor) * R_reg + cfg.ridge_floor * np.eye(P, dtype=np.float64)

    G = min(cfg.max_effect_groups, max(1, len(init_peaks) if init_peaks else cfg.max_effect_groups), P)

    # Variational parameters:
    # alpha[g, k, j]: posterior probability that effect group g acts via SNP j in trait k
    # mu[g, k, j]: posterior mean Z-effect of SNP j in group g, trait k
    alpha = np.zeros((G, K, P), dtype=np.float64)
    mu = np.zeros((G, K, P), dtype=np.float64)
    active_prob = np.zeros((G, K), dtype=np.float64)

    # Initialize from peaks if provided
    if init_peaks:
        for g, peak_snp in enumerate(init_peaks[:G]):
            for k in range(K):
                if obs_mask[k, peak_snp]:
                    alpha[g, k, peak_snp] = 1.0
                    mu[g, k, peak_snp] = 0.5 * Z[k, peak_snp]
                    active_prob[g, k] = 0.5

    se_var = 0.01
    shrink_r = cfg.prior_var / (cfg.prior_var + se_var)
    log_prior_snp = -np.log(max(P, 1))
    elbo_trace: list[float] = []
    converged = False

    for it in range(cfg.max_iter):
        elbo = 0.0
        for g in range(G):
            for k in range(K):
                valid_k = obs_mask[k]
                if not np.any(valid_k):
                    alpha[g, k, :] = 0.0
                    mu[g, k, :] = 0.0
                    active_prob[g, k] = 0.0
                    continue

                # Residual Z excluding effect group g
                fitted_other = np.zeros(P, dtype=np.float64)
                for g2 in range(G):
                    if g2 == g:
                        continue
                    fitted_other += active_prob[g2, k] * (alpha[g2, k] * mu[g2, k])
                r_k = np.full(P, np.nan, dtype=np.float64)
                r_k[valid_k] = Z[k, valid_k] - (R_reg[valid_k] @ fitted_other)

                # Single-effect Wakefield log-ABF on valid SNPs only
                log_bf = wakefield_log_abf_from_z(r_k, prior_var=cfg.prior_var, se_var=se_var)
                valid_idx = np.where(valid_k)[0]
                log_w = log_bf[valid_idx] + log_prior_snp
                log_norm = float(logsumexp(log_w))

                # Posterior inclusion over SNPs given group g is active in trait k
                alpha_k = np.zeros(P, dtype=np.float64)
                alpha_k[valid_idx] = np.exp(log_w - log_norm)

                # Posterior probability that group g is active (non-null) in trait k
                # Prior prob of non-null signal per group = 0.1 (log-odds = log(1/9))
                log_odds_active = log_norm + np.log(0.1 / 0.9)
                p_act = float(1.0 / (1.0 + np.exp(-np.clip(log_odds_active, -40.0, 40.0))))

                alpha[g, k] = alpha_k
                active_prob[g, k] = p_act
                mu_k = np.zeros(P, dtype=np.float64)
                mu_k[valid_idx] = shrink_r * r_k[valid_idx]
                mu[g, k] = mu_k

                elbo += float(logsumexp([0.0, log_odds_active]))

        elbo_trace.append(elbo)
        if it > 0 and abs(elbo_trace[-1] - elbo_trace[-2]) < cfg.tol:
            converged = True
            break

    # Build EffectGroupPosterior objects
    groups: list[EffectGroupPosterior] = []
    # Overall per-trait PIP: 1 - prod_g (1 - active_prob[g, k] * alpha[g, k, j])
    one_minus_pip = np.ones((K, P), dtype=np.float64)

    for g in range(G):
        snp_pip_g = active_prob[g, :, None] * alpha[g]
        one_minus_pip *= (1.0 - np.clip(snp_pip_g, 0.0, 1.0))

        act_traits = tuple(k for k in range(K) if active_prob[g, k] >= 0.5)
        if len(act_traits) >= 2:
            # Shared SNP posterior across active traits
            shared_raw = np.prod(np.maximum(alpha[g, act_traits, :], 1e-12), axis=0)
            s_sum = float(np.sum(shared_raw))
            shared_pip = shared_raw / s_sum if s_sum > 0.0 else np.mean(alpha[g, act_traits, :], axis=0)
            # Group colocalization prob = product of top-2 active trait probs * LD overlap factor
            top2 = sorted([active_prob[g, k] for k in act_traits], reverse=True)[:2]
            # Overlap between alpha profiles of top active traits
            overlap = float(np.sum(np.sqrt(np.maximum(alpha[g, act_traits[0]] * alpha[g, act_traits[1]], 0.0))))
            group_coloc = float(np.clip(top2[0] * top2[1] * overlap, 0.0, 1.0))
        else:
            shared_pip = np.mean(alpha[g], axis=0)
            group_coloc = 0.0

        order = np.argsort(-shared_pip)
        cs95: list[int] = []
        cum = 0.0
        for idx in order:
            cs95.append(int(idx))
            cum += float(shared_pip[idx])
            if cum >= 0.95:
                break

        groups.append(
            EffectGroupPosterior(
                group_id=g,
                snp_pip=snp_pip_g,
                shared_snp_pip=shared_pip,
                credible_set_95=tuple(cs95),
                lead_snp=int(order[0]),
                group_coloc_prob=group_coloc,
                active_traits=act_traits,
            )
        )

    trait_pip = 1.0 - one_minus_pip
    return ShareProResult(
        groups=tuple(groups),
        elbo_trace=tuple(elbo_trace),
        converged=converged,
        trait_pip=trait_pip,
    )
