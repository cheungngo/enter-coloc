"""Stage 2C: Enter-Coupled-Block-Split-A exact 2^K subset-lattice posterior & Pos-Split-A cones.

Implements the exact multi-trait colocalization posterior:
    P(H_shared | D) = exp(l_shared) / [
        exp(l_0) + sum_{empty < S < [K]} exp(l_S) + exp(l_indep) + exp(l_shared)
    ]
with truncated-binomial pruning for K > 12, eliminating single-trait false-positive
collapse, paired with Pos-Split-A / XI-E-Cone-A biological polarity cones.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np
from scipy.special import logsumexp

from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.types.evidence import PolarityCone
from enter_coloc.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class LatticeConfig:
    """Configuration for exact 2^K subset-lattice HyPrColoc."""

    prior_p1: float = 1e-4          # prior prob a single trait has a causal SNP
    prior_p12: float = 1e-5         # prior prob traits share a causal SNP
    prior_var: float = 0.04
    se_var: float = 0.01
    exact_k_limit: int = 12         # exact 2^K for K <= 12; truncated-binomial pruning for K > 12
    min_shared_snps: int = 2
    concordance_z_floor: float = 1.5


@dataclass(frozen=True)
class SubsetLatticeResult:
    """Certified Stage 2C exact 2^K subset-lattice posterior and Pos-Split-A cone."""

    pp_shared: Lifted[float]
    pp_null: Lifted[float]
    pp_indep: Lifted[float]
    pp_subset_max: Lifted[float]
    best_subset: tuple[int, ...]
    lead_snp_index: Lifted[int]
    snp_posterior: np.ndarray
    polarity_cone: PolarityCone
    exact_enumeration: bool
    subsets_evaluated: int
    n_traits: int
    n_shared_snps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_refs": ["Enter-Coupled-Block-Split-A", "Pos-Split-A", "XI-E-Cone-A"],
            "pp_shared": self.pp_shared.to_dict(),
            "pp_null": self.pp_null.to_dict(),
            "pp_indep": self.pp_indep.to_dict(),
            "pp_subset_max": self.pp_subset_max.to_dict(),
            "best_subset": list(self.best_subset),
            "lead_snp_index": self.lead_snp_index.to_dict(),
            "polarity_cone": self.polarity_cone.value,
            "exact_enumeration": self.exact_enumeration,
            "subsets_evaluated": self.subsets_evaluated,
            "n_traits": self.n_traits,
            "n_shared_snps": self.n_shared_snps,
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
) -> SubsetLatticeResult:
    """Compute Enter-Coupled-Block-Split-A exact 2^K subset-lattice posterior.

    Args:
        z_matrix: shape (K, P) Z-scores; NaN indicates missing/quarantined SNP.
        config: LatticeConfig.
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
            n_traits=K,
            n_shared_snps=0,
        )

    obs_mask = np.isfinite(Z)
    shared_mask = np.all(obs_mask, axis=0)
    n_shared = int(np.sum(shared_mask))

    if n_shared < cfg.min_shared_snps:
        miss = Lifted.missing(
            MissingReason.UNDERPOWERED_OVERLAP,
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
            lead_snp_index=Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP),
            snp_posterior=np.full(P, np.nan, dtype=np.float64),
            polarity_cone=PolarityCone.NULL_CONE,
            exact_enumeration=K <= cfg.exact_k_limit,
            subsets_evaluated=0,
            n_traits=K,
            n_shared_snps=n_shared,
        )

    # Compute per-trait Wakefield log-ABF on observed SNPs
    log_abf = wakefield_log_abf_from_z(Z, prior_var=cfg.prior_var, se_var=cfg.se_var)
    shared_idx = np.where(shared_mask)[0]
    log_abf_shared = log_abf[:, shared_idx]  # shape (K, n_shared)

    # Marginal single-trait log-evidence sum_j exp(log_abf_{k,j}) over each trait's observed SNPs
    trait_marg_lbf = np.zeros(K, dtype=np.float64)
    for k in range(K):
        vk = log_abf[k, obs_mask[k]]
        trait_marg_lbf[k] = float(logsumexp(vk))

    # Prior weights (calibrated in log space)
    log_p1 = np.log(cfg.prior_p1)
    log_p12 = np.log(cfg.prior_p12)

    # 1) Null hypothesis H0: no trait has a causal variant -> log-evidence = 0
    l_0 = 0.0

    # 2) Shared hypothesis H_shared: all K traits share a single causal SNP j in shared_idx
    # Prior: p12 * (p1 / p1)^{K-2} scaling with conditional sharing probability
    cond_share = max(cfg.prior_p12 / max(cfg.prior_p1, 1e-12), 1e-6)
    log_prior_shared = log_p12 + max(0, K - 2) * np.log(cond_share)
    sum_lbf_all = np.sum(log_abf_shared, axis=0)  # shape (n_shared,)
    l_shared = float(log_prior_shared + logsumexp(sum_lbf_all))

    # 3) Independent causal variants hypothesis H_indep (all K traits causal at distinct SNPs)
    # For K=2: sum_{i != j} exp(lbf_{1,i} + lbf_{2,j})
    # For general K: product of marginals minus the all-same-SNP diagonal (bounded cleanly in log-space)
    log_prior_indep = K * log_p1
    sum_marg = float(np.sum(trait_marg_lbf))
    l_same_diag = float(logsumexp(sum_lbf_all))
    if sum_marg > l_same_diag + 1e-9:
        l_indep = float(log_prior_indep + sum_marg + np.log1p(-np.exp(l_same_diag - sum_marg)))
    else:
        l_indep = float(log_prior_indep + sum_marg - 10.0)

    # 4) Proper non-empty subsets empty < S < [K]
    exact_enum = K <= cfg.exact_k_limit
    subset_terms: list[tuple[tuple[int, ...], float]] = []

    if exact_enum:
        # Exact 2^K - 2 proper non-empty subset enumeration
        for r in range(1, K):
            for comb in combinations(range(K), r):
                if r == 1:
                    l_s = float(log_p1 + trait_marg_lbf[comb[0]])
                else:
                    # Subset S shares a causal SNP while complement is null
                    prior_s = log_p12 + (r - 2) * np.log(cond_share)
                    # Evaluate on SNPs observed in all traits of S
                    mask_s = np.all(obs_mask[list(comb), :], axis=0)
                    if np.any(mask_s):
                        l_s = float(prior_s + logsumexp(np.sum(log_abf[np.ix_(list(comb), np.where(mask_s)[0])], axis=0)))
                    else:
                        l_s = -np.inf
                subset_terms.append((comb, l_s))
    else:
        # Truncated-binomial pruning for K > 12:
        # Rank traits by marginal log-BF and evaluate all singletons, pairs, and top-L exact subsets
        rank_order = np.argsort(-trait_marg_lbf)
        top_traits = [int(i) for i in rank_order[: cfg.exact_k_limit]]
        seen_sets: set[tuple[int, ...]] = set()
        # All singletons
        for k in range(K):
            comb = (k,)
            seen_sets.add(comb)
            subset_terms.append((comb, float(log_p1 + trait_marg_lbf[k])))
        # Subsets of top_traits up to size min(4, len-1) and size K-1 drop-one subsets
        for r in range(2, min(5, len(top_traits))):
            for comb in combinations(top_traits, r):
                comb_sorted = tuple(sorted(comb))
                if comb_sorted in seen_sets:
                    continue
                seen_sets.add(comb_sorted)
                prior_s = log_p12 + (r - 2) * np.log(cond_share)
                mask_s = np.all(obs_mask[list(comb_sorted), :], axis=0)
                if np.any(mask_s):
                    l_s = float(prior_s + logsumexp(np.sum(log_abf[np.ix_(list(comb_sorted), np.where(mask_s)[0])], axis=0)))
                    subset_terms.append((comb_sorted, l_s))
        # All K-1 leave-one-trait-out subsets (critical to detect 1 null trait among K)
        for drop_k in range(K):
            comb_sorted = tuple(k for k in range(K) if k != drop_k)
            if comb_sorted in seen_sets:
                continue
            seen_sets.add(comb_sorted)
            prior_s = log_p12 + (len(comb_sorted) - 2) * np.log(cond_share)
            mask_s = np.all(obs_mask[list(comb_sorted), :], axis=0)
            if np.any(mask_s):
                l_s = float(prior_s + logsumexp(np.sum(log_abf[np.ix_(list(comb_sorted), np.where(mask_s)[0])], axis=0)))
                subset_terms.append((comb_sorted, l_s))

    subset_logs = np.array([val for _, val in subset_terms], dtype=np.float64)
    all_terms = np.concatenate([np.array([l_0, l_indep, l_shared], dtype=np.float64), subset_logs])
    log_denom = float(logsumexp(all_terms))

    pp_0 = float(np.exp(l_0 - log_denom))
    pp_indep = float(np.exp(l_indep - log_denom))
    pp_shared = float(np.exp(l_shared - log_denom))

    if subset_terms:
        best_pos = int(np.argmax(subset_logs))
        best_subset, best_sub_log = subset_terms[best_pos]
        pp_sub_max = float(np.exp(best_sub_log - log_denom))
    else:
        best_subset = ()
        pp_sub_max = 0.0

    # Per-SNP posterior conditional on H_shared
    snp_post_full = np.full(P, np.nan, dtype=np.float64)
    snp_post_shared = np.exp(sum_lbf_all - float(logsumexp(sum_lbf_all)))
    snp_post_full[shared_idx] = snp_post_shared
    lead_snp = int(shared_idx[int(np.argmax(snp_post_shared))])

    cone = classify_polarity_cone(Z[:, lead_snp], z_floor=cfg.concordance_z_floor)

    return SubsetLatticeResult(
        pp_shared=Lifted.observed(pp_shared),
        pp_null=Lifted.observed(pp_0),
        pp_indep=Lifted.observed(pp_indep),
        pp_subset_max=Lifted.observed(pp_sub_max),
        best_subset=best_subset,
        lead_snp_index=Lifted.observed(lead_snp),
        snp_posterior=snp_post_full,
        polarity_cone=cone,
        exact_enumeration=exact_enum,
        subsets_evaluated=len(subset_terms),
        n_traits=K,
        n_shared_snps=n_shared,
    )
