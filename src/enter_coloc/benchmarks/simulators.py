"""Synthetic genomic locus generators for Enter-Coloc Phases 0–5 benchmarks."""

from __future__ import annotations

import numpy as np

from enter_coloc.stage3_ancestry.susiex import AncestryLocus
from enter_coloc.types.rng import make_rng


def make_ar1_ld(n_snps: int, rho: float = 0.85) -> np.ndarray:
    """Create a symmetric Toeplitz AR(1) LD correlation matrix."""
    idx = np.arange(n_snps)
    return (float(rho) ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)


def make_block_ld(n_snps: int, block_size: int = 10, intra_r: float = 0.92, inter_r: float = 0.05) -> np.ndarray:
    """Create a block-structured LD matrix modeling tight European haplotype blocks."""
    R = np.full((n_snps, n_snps), inter_r, dtype=np.float64)
    for start in range(0, n_snps, block_size):
        end = min(n_snps, start + block_size)
        R[start:end, start:end] = intra_r
    np.fill_diagonal(R, 1.0)
    # Ensure strict PSD
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 1e-4)
    R_psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(R_psd))
    return R_psd / np.outer(d, d)


def simulate_allele_swap_locus(
    n_snps: int = 60,
    swap_fraction: float = 0.10,
    causal_snp: int = 30,
    signal_z: float = 9.0,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Simulate a GWAS locus with injected allele swaps (sign flips on strong LD-tagged SNPs)."""
    rng = make_rng(seed)
    R = make_ar1_ld(n_snps, rho=0.92)
    L = np.linalg.cholesky(R + 1e-6 * np.eye(n_snps))
    # Strong smooth signal around causal_snp so neighbors strongly predict each other
    z = signal_z * R[:, causal_snp] + 0.35 * (L @ rng.standard_normal(n_snps))

    # Choose well-tagged non-adjacent SNPs near the peak for allele-swap injection
    candidates = [i for i in range(max(2, causal_snp - 10), min(n_snps - 2, causal_snp + 11)) if abs(z[i]) >= 4.0]
    n_swaps = max(1, int(round(swap_fraction * len(candidates))))
    # Pick spaced indices so swaps don't cancel each other's Kriging neighborhood
    swapped: list[int] = []
    for idx in candidates[::3]:
        swapped.append(idx)
        if len(swapped) >= n_swaps:
            break
    z_corrupt = z.copy()
    for idx in swapped:
        z_corrupt[idx] = -z_corrupt[idx]
    return z_corrupt, R, tuple(sorted(swapped))


def simulate_multiomics_partial_overlap(
    n_traits: int = 10,
    n_snps: int = 60,
    causal_snps: tuple[int, ...] = (15, 42),
    missing_rate: float = 0.30,
    seed: int = 202,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Simulate K traits with 2+ causal SNPs and partial SNP overlap (NaN = ⊥_MISS)."""
    rng = make_rng(seed)
    R = make_ar1_ld(n_snps, rho=0.80)
    L = np.linalg.cholesky(R + 1e-6 * np.eye(n_snps))
    Z = np.zeros((n_traits, n_snps), dtype=np.float64)

    for k in range(n_traits):
        noise = L @ rng.standard_normal(n_snps)
        if k < n_traits // 2:
            # First half of traits share causal_snps[0]
            sig = 7.5 * R[:, causal_snps[0]]
        elif k < n_traits - 2:
            # Next group shares causal_snps[1] (with discordant sign on last trait of group)
            sign = -1.0 if k == n_traits - 3 else 1.0
            sig = sign * 7.0 * R[:, causal_snps[1]]
        else:
            # Last 2 traits are pure null
            sig = np.zeros(n_snps, dtype=np.float64)
        Z[k] = sig + noise

    # Inject random missingness (preserving causal SNPs in at least half of active traits)
    miss_mask = rng.random((n_traits, n_snps)) < missing_rate
    for c in causal_snps:
        miss_mask[:2, c] = False
    Z[miss_mask] = np.nan
    return Z, R, causal_snps


def simulate_multi_ancestry_shared(
    n_snps: int = 50,
    causal_snp: int = 25,
    seed: int = 303,
) -> dict[str, AncestryLocus]:
    """Simulate EUR (wide LD block) + AFR (short LD) + EAS (moderate LD) sharing causal_snp."""
    rng = make_rng(seed)
    # EUR has wide tight LD plateau around causal_snp -> large single-ancestry CS95
    R_eur = make_block_ld(n_snps, block_size=14, intra_r=0.96, inter_r=0.05)
    # AFR has rapid LD decay -> sharp pinpointing of causal_snp
    R_afr = make_ar1_ld(n_snps, rho=0.45)
    # EAS has intermediate LD decay
    R_eas = make_ar1_ld(n_snps, rho=0.65)

    strata: dict[str, AncestryLocus] = {}
    for anc, R, eff1, eff2 in [
        ("EUR", R_eur, 7.5, 7.2),
        ("AFR", R_afr, 6.2, 6.0),
        ("EAS", R_eas, 6.0, 5.8),
    ]:
        L = np.linalg.cholesky(R + 1e-6 * np.eye(n_snps))
        z1 = eff1 * R[:, causal_snp] + 0.5 * (L @ rng.standard_normal(n_snps))
        z2 = eff2 * R[:, causal_snp] + 0.5 * (L @ rng.standard_normal(n_snps))
        strata[anc] = AncestryLocus(ancestry=anc, z_trait1=z1, z_trait2=z2, ld_matrix=R)
    return strata


def simulate_eur_flatness_trap(
    n_snps: int = 50,
    causal_snp: int = 25,
    seed: int = 404,
) -> dict[str, AncestryLocus]:
    """Simulate an EUR LD plateau trap where AFR and EAS have pure-null noise."""
    rng = make_rng(seed)
    R_eur = make_block_ld(n_snps, block_size=16, intra_r=0.97, inter_r=0.05)
    R_afr = make_ar1_ld(n_snps, rho=0.45)
    R_eas = make_ar1_ld(n_snps, rho=0.65)

    L_eur = np.linalg.cholesky(R_eur + 1e-6 * np.eye(n_snps))
    L_afr = np.linalg.cholesky(R_afr + 1e-6 * np.eye(n_snps))
    L_eas = np.linalg.cholesky(R_eas + 1e-6 * np.eye(n_snps))

    strata = {
        "EUR": AncestryLocus(
            ancestry="EUR",
            z_trait1=6.0 * R_eur[:, causal_snp] + 0.4 * (L_eur @ rng.standard_normal(n_snps)),
            z_trait2=6.0 * R_eur[:, causal_snp] + 0.4 * (L_eur @ rng.standard_normal(n_snps)),
            ld_matrix=R_eur,
        ),
        "AFR": AncestryLocus(
            ancestry="AFR",
            z_trait1=0.6 * (L_afr @ rng.standard_normal(n_snps)),
            z_trait2=0.6 * (L_afr @ rng.standard_normal(n_snps)),
            ld_matrix=R_afr,
        ),
        "EAS": AncestryLocus(
            ancestry="EAS",
            z_trait1=0.6 * (L_eas @ rng.standard_normal(n_snps)),
            z_trait2=0.6 * (L_eas @ rng.standard_normal(n_snps)),
            ld_matrix=R_eas,
        ),
    }
    return strata
