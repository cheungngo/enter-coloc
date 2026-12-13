"""Stage 2C: Exact 2^{K+1} - K - 1 active-subset ABF lattice, partition-aware mode & Pos-Split-A cones.

Implements the full active-subset hypothesis space (Plan Section 5):
    N_hypotheses = 1 + K + 2*(2^K - K - 1) = 2^{K+1} - K - 1
consisting of:
  - 1 global null (H_0)
  - K singleton trait hypotheses (|S| = 1)
  - For every subset S with |S| >= 2 (both proper subsets and the full set):
      * shared configuration (all traits in S share a single causal SNP)
      * not-all-shared configuration (evaluated via cancellation-free log_not_all_shared_sum)

For K > exact_k_limit, runs ranked subset pruning with an explicit ApproximationAudit
reporting omitted subset counts and whether promotion is certified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from enter_coloc.stats.logspace import log_not_all_shared_sum, safe_logsumexp
from enter_coloc.stats.multivariate import (
    ApproximationAudit,
    LatticeMode,
    compute_exact_partition_posteriors,
)
from enter_coloc.stats.wakefield import ABFInputMode, wakefield_log_abf
from enter_coloc.types.evidence import PolarityCone
from enter_coloc.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class LatticeConfig:
    """Configuration for exact active-subset / partition-aware multi-trait colocalization."""

    prior_p1: float = 1e-4          # prior prob a single trait has a causal SNP
    prior_p12: float = 1e-5         # prior prob traits share a causal SNP
    prior_var: float = 0.04
    se_var: float = 0.01
    exact_k_limit: int = 12         # exact 2^{K+1}-K-1 for K <= 12; block/pruned approx for K > 12
    min_shared_snps: int = 2
    concordance_z_floor: float = 1.5
    mode: LatticeMode | None = None  # None -> auto (PAIRWISE_EXACT for K=2, ACTIVE_SUBSET_EXACT for K<=12)


@dataclass(frozen=True)
class SubsetLatticeResult:
    """Stage 2C multi-trait colocalization posterior with exact hypothesis counts and ApproximationAudit."""

    pp_shared: Lifted[float]
    pp_null: Lifted[float]
    pp_indep: Lifted[float]              # Backward-compatible alias for pp_not_all_shared
    pp_subset_max: Lifted[float]
    best_subset: tuple[int, ...]
    lead_snp_index: Lifted[int]
    snp_posterior: np.ndarray
    polarity_cone: PolarityCone
    exact_enumeration: bool
    subsets_evaluated: int
    n_traits: int
    n_shared_snps: int
    hypotheses_evaluated: int = 0
    lattice_mode: LatticeMode = LatticeMode.ACTIVE_SUBSET_EXACT
    abf_input_mode: ABFInputMode = ABFInputMode.Z_ONLY_APPROX
    approximation_audit: ApproximationAudit | None = None
    partition_posteriors: dict[str, float] | None = None
    max_competing_posterior: Lifted[float] | None = None

    @property
    def pp_not_all_shared(self) -> Lifted[float]:
        """Scientifically precise name for the full-set non-all-shared configuration."""
        return self.pp_indep

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_refs": ["Enter-Coupled-Block-Split-A", "Pos-Split-A", "XI-E-Cone-A"],
            "lattice_mode": self.lattice_mode.value,
            "abf_input_mode": self.abf_input_mode.value,
            "pp_shared": self.pp_shared.to_dict(),
            "pp_null": self.pp_null.to_dict(),
            "pp_indep": self.pp_indep.to_dict(),
            "pp_not_all_shared": self.pp_not_all_shared.to_dict(),
            "pp_subset_max": self.pp_subset_max.to_dict(),
            "max_competing_posterior": self.max_competing_posterior.to_dict() if self.max_competing_posterior is not None else None,
            "best_subset": list(self.best_subset),
            "lead_snp_index": self.lead_snp_index.to_dict(),
            "polarity_cone": self.polarity_cone.value,
            "exact_enumeration": self.exact_enumeration,
            "subsets_evaluated": int(self.subsets_evaluated),
            "hypotheses_evaluated": int(self.hypotheses_evaluated),
            "n_traits": int(self.n_traits),
            "n_shared_snps": int(self.n_shared_snps),
            "approximation_audit": self.approximation_audit.to_dict() if self.approximation_audit is not None else None,
            "partition_posteriors": dict(self.partition_posteriors) if self.partition_posteriors is not None else None,
        }


def classify_polarity_cone(
    z_at_lead: Sequence[float],
    z_floor: float = 1.5,
) -> PolarityCone:
    """Classify multi-trait effect signs into Pos-Split-A / XI-E-Cone-A biological cones."""
    finite_z = [float(v) for v in z_at_lead if np.isfinite(v)]
    if not finite_z:
        return PolarityCone.NULL_CONE
    strong = [v for v in finite_z if abs(v) >= z_floor]
    if len(strong) < 2:
        return PolarityCone.NULL_CONE
    if all(v > 0.0 for v in strong):
        return PolarityCone.CONCORDANT_POSITIVE
    if all(v < 0.0 for v in strong):
        return PolarityCone.CONCORDANT_NEGATIVE
    return PolarityCone.DISCORDANT


def exact_2k_subset_lattice(
    z_matrix: np.ndarray,
    config: LatticeConfig | None = None,
    *,
    se_matrix: np.ndarray | None = None,
    beta_matrix: np.ndarray | None = None,
) -> SubsetLatticeResult:
    """Compute exact 2^{K+1} - K - 1 active-subset ABF posterior (or audited pruned approx for K > 12).

    Args:
        z_matrix: shape (K, P) Z-scores; NaN indicates missing/quarantined SNP.
        config: LatticeConfig.
        se_matrix: Optional shape (K, P) per-SNP standard errors (enables exact Z_SE / BETA_SE mode).
        beta_matrix: Optional shape (K, P) per-SNP effect sizes (enables exact BETA_SE mode with se_matrix).
    """
    cfg = config or LatticeConfig()
    Z = np.asarray(z_matrix, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError("z_matrix must be 2D of shape (K, P).")
    K, P = Z.shape

    if K < 2:
        miss = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
            sheet_ref="Enter-Coupled-Block-Split-A",
            detail="At least 2 traits are required for colocalization.",
            metrics={"n_traits": K},
        )
        return SubsetLatticeResult(
            pp_shared=miss,
            pp_null=miss,
            pp_indep=miss,
            pp_subset_max=miss,
            best_subset=(),
            lead_snp_index=Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP),
            snp_posterior=np.full(P, np.nan, dtype=np.float64),
            polarity_cone=PolarityCone.NULL_CONE,
            exact_enumeration=True,
            subsets_evaluated=0,
            hypotheses_evaluated=0,
            n_traits=K,
            n_shared_snps=0,
            lattice_mode=LatticeMode.PAIRWISE_EXACT,
            max_competing_posterior=miss,
        )

    obs_mask = np.isfinite(Z)
    if se_matrix is not None:
        SE = np.asarray(se_matrix, dtype=np.float64)
        if SE.shape != Z.shape:
            raise ValueError("se_matrix must match z_matrix shape.")
        obs_mask = obs_mask & np.isfinite(SE) & (SE > 0.0)
    else:
        SE = None

    if beta_matrix is not None:
        B = np.asarray(beta_matrix, dtype=np.float64)
        if B.shape != Z.shape:
            raise ValueError("beta_matrix must match z_matrix shape.")
        obs_mask = obs_mask & np.isfinite(B)
    else:
        B = None

    shared_mask = np.all(obs_mask, axis=0)
    n_shared = int(np.sum(shared_mask))

    exact_enum = K <= cfg.exact_k_limit
    if cfg.mode is not None:
        mode = cfg.mode
    elif K == 2:
        mode = LatticeMode.PAIRWISE_EXACT
    elif exact_enum:
        mode = LatticeMode.ACTIVE_SUBSET_EXACT
    else:
        mode = LatticeMode.BLOCK_APPROXIMATE

    if n_shared < cfg.min_shared_snps:
        miss = Lifted.missing(
            MissingReason.INSUFFICIENT_SHARED_SNPS,
            sheet_ref="Enter-Coupled-Block-Split-A",
            detail=f"Shared observed SNPs ({n_shared}) below minimum ({cfg.min_shared_snps}).",
            metrics={"n_shared_snps": n_shared, "min_shared_snps": cfg.min_shared_snps},
        )
        return SubsetLatticeResult(
            pp_shared=miss,
            pp_null=miss,
            pp_indep=miss,
            pp_subset_max=miss,
            best_subset=(),
            lead_snp_index=Lifted.missing(MissingReason.INSUFFICIENT_SHARED_SNPS),
            snp_posterior=np.full(P, np.nan, dtype=np.float64),
            polarity_cone=PolarityCone.NULL_CONE,
            exact_enumeration=exact_enum,
            subsets_evaluated=0,
            hypotheses_evaluated=0,
            n_traits=K,
            n_shared_snps=n_shared,
            lattice_mode=mode,
            max_competing_posterior=miss,
        )

    # Compute per-trait Wakefield log-ABF via the authoritative stats.wakefield engine
    abf_res = wakefield_log_abf(
        beta=B,
        se=SE,
        z=Z,
        prior_var_w=cfg.prior_var,
        assumed_se_variance=cfg.se_var,
    )
    log_abf = abf_res.log_abf
    shared_idx = np.where(shared_mask)[0]
    log_abf_shared = log_abf[:, shared_idx]  # shape (K, n_shared)

    # Marginal single-trait log-evidence sum_j exp(log_abf_{k,j}) over each trait's observed SNPs
    trait_marg_lbf = np.zeros(K, dtype=np.float64)
    for k in range(K):
        vk = log_abf[k, obs_mask[k]]
        trait_marg_lbf[k] = safe_logsumexp(vk)

    log_p1 = math.log(cfg.prior_p1)
    log_p12 = math.log(cfg.prior_p12)
    cond_share = max(cfg.prior_p12 / max(cfg.prior_p1, 1e-12), 1e-6)
    log_cond = math.log(cond_share)

    # 1) Global null H_0
    l_0 = 0.0

    # 2) Full-set shared configuration H_{[K], shared}
    log_prior_shared = log_p12 + max(0, K - 2) * log_cond
    sum_lbf_all = np.sum(log_abf_shared, axis=0)
    l_shared = float(log_prior_shared + safe_logsumexp(sum_lbf_all))

    # 3) Full-set non-all-shared configuration H_{[K], nonshared} (cancellation-free!)
    log_prior_nonshared = K * log_p1
    l_nonshared_all = float(log_prior_nonshared + log_not_all_shared_sum(log_abf_shared))

    # 4) Proper non-empty subsets empty < S < [K]
    # Every |S| == 1 contributes 1 singleton hypothesis.
    # Every 2 <= |S| < K contributes BOTH:
    #   (a) S_shared     (all traits in S share a causal SNP)
    #   (b) S_nonshared  (traits in S are active but not all at the same SNP)
    subset_terms: list[tuple[tuple[int, ...], str, float]] = []
    evaluated_subset_keys: set[tuple[int, ...]] = set()

    def _add_proper_subset(comb: tuple[int, ...]) -> None:
        if comb in evaluated_subset_keys:
            return
        evaluated_subset_keys.add(comb)
        r = len(comb)
        if r == 1:
            subset_terms.append((comb, "singleton", float(log_p1 + trait_marg_lbf[comb[0]])))
            return
        mask_s = np.all(obs_mask[list(comb), :], axis=0)
        idx_s = np.where(mask_s)[0]
        if idx_s.size < 2:
            subset_terms.append((comb, "shared", float("-inf")))
            subset_terms.append((comb, "not_all_shared", float("-inf")))
            return
        sub_lbf = log_abf[np.ix_(list(comb), idx_s)]
        prior_s_shared = log_p12 + (r - 2) * log_cond
        l_s_shared = float(prior_s_shared + safe_logsumexp(np.sum(sub_lbf, axis=0)))
        prior_s_nonshared = r * log_p1
        l_s_nonshared = float(prior_s_nonshared + log_not_all_shared_sum(sub_lbf))
        subset_terms.append((comb, "shared", l_s_shared))
        subset_terms.append((comb, "not_all_shared", l_s_nonshared))

    if exact_enum:
        for r in range(1, K):
            for comb in combinations(range(K), r):
                _add_proper_subset(comb)
    else:
        rank_order = np.argsort(-trait_marg_lbf)
        top_traits = [int(i) for i in rank_order[: cfg.exact_k_limit]]
        for k in range(K):
            _add_proper_subset((k,))
        for r in range(2, min(5, len(top_traits))):
            for comb in combinations(top_traits, r):
                _add_proper_subset(tuple(sorted(comb)))
        for drop_k in range(K):
            _add_proper_subset(tuple(k for k in range(K) if k != drop_k))

    # Total hypotheses evaluated = 3 (H_0, H_{[K],shared}, H_{[K],nonshared}) + len(subset_terms)
    # For exact K: 3 + K + 2*(2^K - K - 2) = 2^{K+1} - K - 1
    hypotheses_evaluated = 3 + len(subset_terms)
    subset_logs = np.array([val for _, _, val in subset_terms], dtype=np.float64)
    all_terms = np.concatenate([np.array([l_0, l_nonshared_all, l_shared], dtype=np.float64), subset_logs])
    log_denom = safe_logsumexp(all_terms)

    pp_0 = float(math.exp(l_0 - log_denom))
    pp_nonshared = float(math.exp(l_nonshared_all - log_denom)) if math.isfinite(l_nonshared_all) else 0.0
    pp_shared = float(math.exp(l_shared - log_denom))

    if subset_terms:
        best_pos = int(np.argmax(subset_logs))
        best_subset, _best_kind, best_sub_log = subset_terms[best_pos]
        pp_sub_max = float(math.exp(best_sub_log - log_denom)) if math.isfinite(best_sub_log) else 0.0
    else:
        best_subset = ()
        pp_sub_max = 0.0

    # Competitor maximum posterior across all H != H_shared
    competing_logs = np.concatenate([np.array([l_0, l_nonshared_all], dtype=np.float64), subset_logs])
    max_comp_log = float(np.max(competing_logs))
    max_comp_pp = float(math.exp(max_comp_log - log_denom)) if math.isfinite(max_comp_log) else 0.0

    # ApproximationAudit (Plan Section 5.5)
    total_possible_subsets = (1 << K) - 2  # proper non-empty subsets
    eval_subsets = len(evaluated_subset_keys)
    omitted_subsets = max(total_possible_subsets - eval_subsets, 0)
    if omitted_subsets == 0:
        approx_audit = ApproximationAudit(
            mode=mode.value,
            total_possible_subsets=total_possible_subsets,
            evaluated_subsets=eval_subsets,
            omitted_subsets=0,
            evaluated_log_mass=log_denom,
            omitted_log_mass_upper_bound=Lifted.observed(float("-inf")) if False else Lifted.observed(0.0),
            posterior_lower_bound=Lifted.observed(pp_shared),
            posterior_upper_bound=Lifted.observed(pp_shared),
            convergence_verified=True,
            approximation_certified=True,
            promotion_eligible=True,
            reason=None,
        )
    else:
        unbounded_miss = Lifted.missing(
            MissingReason.OMITTED_POSTERIOR_MASS_UNBOUNDED,
            sheet_ref="Enter-Coupled-Block-Split-A",
            detail=f"{omitted_subsets} proper subset(s) omitted without certified upper bound.",
            metrics={"omitted_subsets": omitted_subsets, "total_possible_subsets": total_possible_subsets},
        )
        approx_audit = ApproximationAudit(
            mode=mode.value,
            total_possible_subsets=total_possible_subsets,
            evaluated_subsets=eval_subsets,
            omitted_subsets=omitted_subsets,
            evaluated_log_mass=log_denom,
            omitted_log_mass_upper_bound=unbounded_miss,
            posterior_lower_bound=unbounded_miss,
            posterior_upper_bound=Lifted.observed(pp_shared, approximate=True),
            convergence_verified=False,
            approximation_certified=False,
            promotion_eligible=False,
            reason="OMITTED_POSTERIOR_MASS_UNBOUNDED",
        )

    # Optional exact set-partition posteriors when requested
    part_post: dict[str, float] | None = None
    if mode == LatticeMode.PARTITION_EXACT and K <= 6:
        part_post = compute_exact_partition_posteriors(
            log_abf_shared,
            prior_p1=cfg.prior_p1,
            prior_p12=cfg.prior_p12,
        )

    snp_post_full = np.full(P, np.nan, dtype=np.float64)
    snp_post_shared = np.exp(sum_lbf_all - safe_logsumexp(sum_lbf_all))
    snp_post_full[shared_idx] = snp_post_shared
    lead_snp = int(shared_idx[int(np.argmax(snp_post_shared))])

    cone = classify_polarity_cone(Z[:, lead_snp], z_floor=cfg.concordance_z_floor)
    approx_flag = abf_res.approximation_used or (not exact_enum)

    return SubsetLatticeResult(
        pp_shared=Lifted.observed(pp_shared, approximate=approx_flag),
        pp_null=Lifted.observed(pp_0, approximate=approx_flag),
        pp_indep=Lifted.observed(pp_nonshared, approximate=approx_flag),
        pp_subset_max=Lifted.observed(pp_sub_max, approximate=approx_flag),
        best_subset=best_subset,
        lead_snp_index=Lifted.observed(lead_snp),
        snp_posterior=snp_post_full,
        polarity_cone=cone,
        exact_enumeration=exact_enum,
        subsets_evaluated=eval_subsets,
        hypotheses_evaluated=hypotheses_evaluated,
        n_traits=K,
        n_shared_snps=n_shared,
        lattice_mode=mode,
        abf_input_mode=abf_res.input_mode,
        approximation_audit=approx_audit,
        partition_posteriors=part_post,
        max_competing_posterior=Lifted.observed(max_comp_pp, approximate=approx_flag),
    )
