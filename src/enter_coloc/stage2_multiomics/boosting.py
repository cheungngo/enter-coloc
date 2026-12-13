"""Stage 2A: ColocBoost-inspired proximity-adaptive smoothing gradient boosting.

Produces candidate Colocalization Confidence Sets (CoS) and trait-specific
uncolocalized sets (uCoS) across K molecular xQTLs + GWAS with partial SNP
overlap (never silently zeroing missing SNPs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class ConfidenceSet:
    """A 95% variant confidence set (CoS if len(traits)>=2 else uCoS)."""

    set_id: str
    is_colocalized: bool
    trait_indices: tuple[int, ...]
    trait_names: tuple[str, ...]
    snp_indices: tuple[int, ...]
    lead_snp_index: int
    weights: tuple[float, ...]
    purity_min_r2: float
    coupled_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "kind": "CoS" if self.is_colocalized else "uCoS",
            "trait_indices": list(self.trait_indices),
            "trait_names": list(self.trait_names),
            "snp_indices": list(self.snp_indices),
            "lead_snp_index": int(self.lead_snp_index),
            "weights": [float(w) for w in self.weights],
            "purity_min_r2": float(self.purity_min_r2),
            "coupled_score": float(self.coupled_score),
        }


@dataclass(frozen=True)
class BoostingConfig:
    """Configuration for proximity-adaptive multi-trait gradient boosting."""

    max_rounds: int = 8
    learning_rate: float = 0.35
    z_entry_threshold: float = 3.0
    proximity_r2_threshold: float = 0.5
    coverage: float = 0.95
    min_purity_r2: float = 0.25
    temperature: float = 2.0


@dataclass(frozen=True)
class BoostingResult:
    """Outputs of proximity-adaptive multi-trait boosting."""

    cos_sets: tuple[ConfidenceSet, ...]
    ucos_sets: tuple[ConfidenceSet, ...]
    residual_z: np.ndarray
    rounds_executed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cos": len(self.cos_sets),
            "n_ucos": len(self.ucos_sets),
            "rounds_executed": self.rounds_executed,
            "cos_sets": [c.to_dict() for c in self.cos_sets],
            "ucos_sets": [u.to_dict() for u in self.ucos_sets],
        }


def _credible_set_from_log_weights(
    log_w: np.ndarray,
    valid_mask: np.ndarray,
    coverage: float = 0.95,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Build a minimal coverage credible set from unnormalized log-weights over valid SNPs."""
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size == 0:
        return (), ()
    lw = log_w[valid_idx]
    lw_norm = lw - float(logsumexp(lw))
    probs = np.exp(lw_norm)
    order = np.argsort(-probs)
    selected: list[int] = []
    sel_w: list[float] = []
    cum = 0.0
    for pos in order:
        selected.append(int(valid_idx[pos]))
        sel_w.append(float(probs[pos]))
        cum += float(probs[pos])
        if cum >= coverage:
            break
    return tuple(selected), tuple(sel_w)


def run_proximity_adaptive_boosting(
    z_matrix: np.ndarray,
    ld_matrix: np.ndarray,
    trait_names: Sequence[str] | None = None,
    config: BoostingConfig | None = None,
) -> BoostingResult:
    """Run ColocBoost-style proximity-adaptive smoothing gradient boosting.

    Args:
        z_matrix: shape (K, P) array of Z-scores; NaN indicates missing/quarantined SNP.
        ld_matrix: shape (P, P) symmetric LD correlation matrix.
        trait_names: optional names for the K traits.
        config: BoostingConfig.
    """
    cfg = config or BoostingConfig()
    Z = np.asarray(z_matrix, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError("z_matrix must be 2D of shape (K, P).")
    K, P = Z.shape
    if R.shape != (P, P):
        raise ValueError(f"LD matrix shape {R.shape} does not match P={P}.")

    names = tuple(trait_names) if trait_names is not None else tuple(f"trait_{k}" for k in range(K))
    obs_mask = np.isfinite(Z)
    resid = Z.copy()
    R2 = R ** 2

    cos_list: list[ConfidenceSet] = []
    ucos_list: list[ConfidenceSet] = []
    used_leads: set[tuple[int, tuple[int, ...]]] = set()
    rounds = 0

    for step in range(cfg.max_rounds):
        # Find strongest observed residual per trait
        trait_peaks: list[tuple[int, int, float]] = []
        for k in range(K):
            valid_k = np.where(obs_mask[k])[0]
            if valid_k.size == 0:
                continue
            abs_z = np.abs(resid[k, valid_k])
            best_pos = int(np.argmax(abs_z))
            best_snp = int(valid_k[best_pos])
            best_val = float(abs_z[best_pos])
            if best_val >= cfg.z_entry_threshold:
                trait_peaks.append((k, best_snp, best_val))

        if not trait_peaks:
            break

        rounds = step + 1
        # Select anchor trait with largest |z|
        trait_peaks.sort(key=lambda item: item[2], reverse=True)
        anchor_trait, anchor_snp, _ = trait_peaks[0]

        # Proximity-adaptive coupling: gather all traits whose peak is in LD proximity with anchor_snp
        # OR whose own observed Z at an LD-proximate SNP exceeds threshold.
        coupled_traits: list[int] = [anchor_trait]
        for k, snp_k, _ in trait_peaks[1:]:
            if R2[anchor_snp, snp_k] >= cfg.proximity_r2_threshold:
                coupled_traits.append(k)
            else:
                # Check if trait k has strong signal in the LD neighborhood of anchor_snp
                neigh = np.where((R2[anchor_snp] >= cfg.proximity_r2_threshold) & obs_mask[k])[0]
                if neigh.size > 0 and float(np.max(np.abs(resid[k, neigh]))) >= cfg.z_entry_threshold:
                    coupled_traits.append(k)

        coupled_traits = sorted(set(coupled_traits))
        key = (anchor_snp, tuple(coupled_traits))
        if key in used_leads:
            break
        used_leads.add(key)

        # Compute proximity-smoothed log-weights across SNPs observed in at least one coupled trait
        union_mask = np.any(obs_mask[coupled_traits, :], axis=0)
        log_w = np.full(P, -np.inf, dtype=np.float64)
        for j in np.where(union_mask)[0]:
            # Proximity-adaptive score: sum of squared residuals across coupled traits where observed
            # scaled by inverse temperature, with LD smoothing from anchor neighborhood
            contrib = 0.0
            n_obs_j = 0
            for k in coupled_traits:
                if obs_mask[k, j]:
                    contrib += float(resid[k, j] ** 2)
                    n_obs_j += 1
            if n_obs_j > 0:
                # Normalize slightly for partial overlap so observed-in-all SNPs are favored when equally strong
                log_w[j] = 0.5 * (contrib / cfg.temperature) + 0.25 * np.log(n_obs_j)

        cs_snps, cs_weights = _credible_set_from_log_weights(log_w, union_mask, coverage=cfg.coverage)
        if not cs_snps:
            break

        sub_r2 = R2[np.ix_(cs_snps, cs_snps)]
        purity = float(np.min(sub_r2)) if sub_r2.size > 0 else 1.0
        lead_snp = cs_snps[0]

        # Residualize coupled traits along the selected confidence set weighted LD profile
        w_vec = np.zeros(P, dtype=np.float64)
        for s_idx, w_val in zip(cs_snps, cs_weights):
            w_vec[s_idx] = w_val
        ld_profile = R @ w_vec
        denom = float(np.dot(w_vec, ld_profile))
        denom = max(denom, 1e-8)

        coupled_score = 0.0
        for k in coupled_traits:
            valid_k = obs_mask[k]
            # Weighted projection of trait k's observed residuals onto the CS
            obs_cs = [idx for idx in cs_snps if valid_k[idx]]
            if not obs_cs:
                continue
            w_k = np.array([w_vec[idx] for idx in obs_cs], dtype=np.float64)
            w_k_sum = float(np.sum(w_k))
            if w_k_sum <= 1e-12:
                continue
            z_proj = float(np.dot(w_k / w_k_sum, resid[k, obs_cs]))
            coupled_score += abs(z_proj)
            resid[k, valid_k] = resid[k, valid_k] - cfg.learning_rate * z_proj * (ld_profile[valid_k] / max(float(ld_profile[lead_snp]), 1e-6))

        is_coloc = len(coupled_traits) >= 2
        cs = ConfidenceSet(
            set_id=f"{'CoS' if is_coloc else 'uCoS'}_{rounds}",
            is_colocalized=is_coloc,
            trait_indices=tuple(coupled_traits),
            trait_names=tuple(names[k] for k in coupled_traits),
            snp_indices=cs_snps,
            lead_snp_index=lead_snp,
            weights=cs_weights,
            purity_min_r2=purity,
            coupled_score=coupled_score,
        )
        if is_coloc:
            cos_list.append(cs)
        else:
            ucos_list.append(cs)

    return BoostingResult(
        cos_sets=tuple(cos_list),
        ucos_sets=tuple(ucos_list),
        residual_z=resid,
        rounds_executed=rounds,
    )
