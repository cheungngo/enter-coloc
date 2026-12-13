"""Stage 5B: Formal Gates — VPVNP-Bridge-0, Oai280-B/C Tier Lattice, VPVNP-Tower-Cut-A & Tier-1/Tier-2 Separation.

Implements:
- VPVNP-Bridge-0: Negative-control calibration harness (pure-null trait 2,
  permuted LD rows, shifted non-causal windows; must yield < 0.05 FP promotion).
- Oai280-B: Finite-confidence boundary margin envelopes around promotion thresholds.
- Oai280-C: Fail-closed monotonic tier lattice (H0 -> H1 / H3_DISTINCT_SIGNALS_IN_LD ->
  H2_COLOC_ONLY / H2_FINEMAPPED -> H2_FINEMAP_COLOC) with exhaustive 32-state verifier.
- v1.2.0 Tier-1 Regional vs. Tier-2 Effector adjudication preventing single-gene bias.
- v1.2.0 Empirical Cochran's Q_Het wired into classify_xanc_finemap_tier().
- VPVNP-Tower-Cut-A: Two-level dyadic FDR preserving colocalization power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import chi2

from enter_coloc.stage2_multiomics.lattice import exact_2k_subset_lattice
from enter_coloc.stage5_consensus.sensitivity import SensitivityGridResult
from enter_coloc.types.evidence import (
    BAR_INCREMENT,
    EffectorStatus,
    EffectorVerdict,
    EvidenceTier,
    RegionalVerdict,
    assert_bar_increment_zero,
)
from enter_coloc.types.rng import make_rng


@dataclass(frozen=True)
class BoundaryConfidenceMargin:
    """Oai280-B finite-confidence boundary envelope around a decision threshold."""

    observed_score: float
    threshold: float
    margin: float
    hoeffding_radius: float
    strictly_above_boundary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "Oai280-B",
            "observed_score": float(self.observed_score),
            "threshold": float(self.threshold),
            "margin": float(self.margin),
            "hoeffding_radius": float(self.hoeffding_radius),
            "strictly_above_boundary": bool(self.strictly_above_boundary),
        }


def compute_oai280b_boundary_margin(
    observed_score: float,
    threshold: float,
    n_effective_snps: int,
    alpha: float = 0.05,
) -> BoundaryConfidenceMargin:
    """Compute Oai280-B finite-confidence boundary margin using a Hoeffding envelope."""
    n_eff = max(int(n_effective_snps), 1)
    radius = float(np.sqrt(np.log(2.0 / max(alpha, 1e-12)) / (2.0 * n_eff)))
    margin = float(observed_score - threshold)
    return BoundaryConfidenceMargin(
        observed_score=float(observed_score),
        threshold=float(threshold),
        margin=margin,
        hoeffding_radius=radius,
        strictly_above_boundary=bool(margin > radius),
    )


def assign_evidence_tier(
    *,
    association_passed: bool,
    coloc_passed: bool,
    finemap_passed: bool,
    negative_control_passed: bool,
    ld_audit_passed: bool,
    thinning_warning: bool = False,
    sensitivity_passed: bool | None = None,
    pp_h3: float | None = None,
    h3_threshold: float = 0.80,
) -> EvidenceTier:
    """Fail-closed Oai280-C monotonic tier assignment with v1.2.0 anti-thinning & H3 guards.

    Enforces:
      - If ld_audit_passed or negative_control_passed or association_passed is False -> H0.
      - If pp_h3 >= h3_threshold -> H3_DISTINCT_SIGNALS_IN_LD (blocks H2 promotion).
      - If thinning_warning is True -> blocks H2 promotion (caps at H1).
      - If sensitivity_passed is False -> blocks H2_COLOC_ONLY / H2_FINEMAP_COLOC.
      - BAR_INCREMENT == 0 always asserted.
    """
    assert_bar_increment_zero()
    if not (ld_audit_passed and negative_control_passed and association_passed):
        return EvidenceTier.H0
    if pp_h3 is not None and math.isfinite(pp_h3) and pp_h3 >= h3_threshold:
        return EvidenceTier.H3_DISTINCT_SIGNALS_IN_LD
    if thinning_warning:
        return EvidenceTier.H1

    effective_coloc = bool(coloc_passed and (sensitivity_passed is not False))
    if effective_coloc and finemap_passed:
        return EvidenceTier.H2_FINEMAP_COLOC
    if effective_coloc:
        return EvidenceTier.H2_COLOC_ONLY
    if finemap_passed:
        return EvidenceTier.H2_FINEMAPPED
    return EvidenceTier.H1


def adjudicate_tier1_regional(
    *,
    sensitivity_grid: SensitivityGridResult | None,
    pp_shared: float,
    pp_h3: float = 0.0,
    thinning_flag: bool = False,
    coloc_threshold: float = 0.80,
    h3_threshold: float = 0.80,
) -> RegionalVerdict:
    """Adjudicate Tier-1 regional trait-to-trait colocalization verdict."""
    assert_bar_increment_zero()
    if thinning_flag:
        return RegionalVerdict.TIER1_UNRESOLVED
    if sensitivity_grid is not None:
        if sensitivity_grid.h3_distinct_signals_flagged:
            return RegionalVerdict.TIER1_H3_DISTINCT_SIGNALS
        if sensitivity_grid.sensitivity_passed:
            return RegionalVerdict.TIER1_REGIONAL_CERTIFIED
        return RegionalVerdict.TIER1_UNRESOLVED
    if math.isfinite(pp_h3) and pp_h3 >= h3_threshold:
        return RegionalVerdict.TIER1_H3_DISTINCT_SIGNALS
    if math.isfinite(pp_shared) and pp_shared >= coloc_threshold:
        return RegionalVerdict.TIER1_REGIONAL_CERTIFIED
    return RegionalVerdict.TIER1_UNRESOLVED


def adjudicate_tier2_effector(
    *,
    gene_coloc_pph4: Mapping[str, float | None],
    gene_heidi_p: Mapping[str, float | None],
    all_regional_genes_tested: bool = True,
    min_regional_genes_required: int = 2,
    coloc_threshold: float = 0.80,
    heidi_p_threshold: float = 0.05,
) -> EffectorVerdict:
    """Adjudicate Tier-2 causal effector gene across all protein-coding genes in ±1 Mb.

    Prevents single-gene bias (e.g., testing only CACNA1D without SFMBT1/ITIH3):
    requires ``all_regional_genes_tested=True`` and at least ``min_regional_genes_required``
    genes tested (unless the locus truly contains a single gene and caller confirms).
    """
    assert_bar_increment_zero()
    tested = tuple(sorted(set(gene_coloc_pph4.keys()) | set(gene_heidi_p.keys())))
    heidi_map: dict[str, float | None] = {
        g: (float(gene_heidi_p[g]) if g in gene_heidi_p and gene_heidi_p[g] is not None and math.isfinite(float(gene_heidi_p[g])) else None)
        for g in tested
    }

    if not tested:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
            effector_gene=None,
            tested_genes=(),
            passing_genes=(),
            heidi_p_by_gene={},
            all_regional_genes_tested=False,
            detail="No regional protein-coding genes evaluated for xQTL colocalization.",
        )

    if not all_regional_genes_tested or len(tested) < min_regional_genes_required:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
            effector_gene=None,
            tested_genes=tested,
            passing_genes=(),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=bool(all_regional_genes_tested),
            detail=(
                f"Single-gene or incomplete regional scan ({len(tested)} gene(s) tested); "
                f"all protein-coding genes within ±1 Mb must be evaluated before Tier-2 assignment."
            ),
        )

    passing: list[str] = []
    for g in tested:
        pph4 = gene_coloc_pph4.get(g)
        hp = heidi_map.get(g)
        if (
            pph4 is not None
            and math.isfinite(float(pph4))
            and float(pph4) >= coloc_threshold
            and hp is not None
            and hp > heidi_p_threshold
        ):
            passing.append(g)

    if len(passing) == 1:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_RESOLVED,
            effector_gene=passing[0],
            tested_genes=tested,
            passing_genes=tuple(passing),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=True,
            detail=f"Unique regional effector {passing[0]} passed xQTL PP.H4 >= {coloc_threshold} and P_HEIDI > {heidi_p_threshold}.",
        )
    if len(passing) > 1:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_AMBIGUOUS,
            effector_gene=None,
            tested_genes=tested,
            passing_genes=tuple(passing),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=True,
            detail=f"Multiple regional genes passed xQTL + SMR-HEIDI: {', '.join(passing)}.",
        )
    return EffectorVerdict(
        status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
        effector_gene=None,
        tested_genes=tested,
        passing_genes=(),
        heidi_p_by_gene=heidi_map,
        all_regional_genes_tested=True,
        detail="No regional gene passed both xQTL colocalization and SMR-HEIDI (P_HEIDI > 0.05).",
    )


def verify_oai280c_truth_table() -> dict[str, Any]:
    """Exhaustively verify Oai280-C monotonicity across all 2^5 = 32 input states."""
    assert_bar_increment_zero()
    states = list(product([False, True], repeat=5))
    results: dict[tuple[bool, ...], EvidenceTier] = {}
    for st in states:
        assoc, coloc, fm, nc, ld = st
        results[st] = assign_evidence_tier(
            association_passed=assoc,
            coloc_passed=coloc,
            finemap_passed=fm,
            negative_control_passed=nc,
            ld_audit_passed=ld,
        )

    violations: list[str] = []
    for st in states:
        base_rank = results[st].rank
        for i in range(5):
            if not st[i]:
                up = list(st)
                up[i] = True
                up_t = tuple(up)
                if results[up_t].rank < base_rank:
                    violations.append(f"{st} ({results[st]}) -> {up_t} ({results[up_t]})")

    for st, tier in results.items():
        assoc, _, _, nc, ld = st
        if (not assoc or not nc or not ld) and tier != EvidenceTier.H0:
            violations.append(f"Fail-closed breach at {st}: got {tier}")

    return {
        "sheet_ref": "Oai280-C",
        "states_checked": len(states),
        "violations": violations,
        "bar_increment": BAR_INCREMENT,
        "passed": len(violations) == 0 and BAR_INCREMENT == 0,
    }


@dataclass(frozen=True)
class TowerCutFDRResult:
    """VPVNP-Tower-Cut-A two-level dyadic FDR result."""

    level1_selected_loci: tuple[int, ...]
    level2_selected_signals: tuple[tuple[int, int], ...]
    effective_level2_alpha: float
    n_loci: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "VPVNP-Tower-Cut-A",
            "n_loci": self.n_loci,
            "n_level1_selected": len(self.level1_selected_loci),
            "n_level2_selected": len(self.level2_selected_signals),
            "effective_level2_alpha": float(self.effective_level2_alpha),
            "level1_selected_loci": list(self.level1_selected_loci),
            "level2_selected_signals": [list(x) for x in self.level2_selected_signals],
        }


def _bh_select(p_values: Sequence[float], alpha: float) -> list[int]:
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    sorted_p = arr[order]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passed = np.where(sorted_p <= thresholds)[0]
    if passed.size == 0:
        return []
    k_max = int(passed[-1])
    return sorted(int(order[i]) for i in range(k_max + 1))


def vpvnp_tower_cut_fdr(
    locus_screen_pvalues: Sequence[float],
    within_locus_signal_pvalues: Sequence[Sequence[float]],
    q1: float = 0.05,
    q2: float = 0.05,
) -> TowerCutFDRResult:
    """Run VPVNP-Tower-Cut-A two-level hierarchical dyadic BH-FDR."""
    M = len(locus_screen_pvalues)
    if len(within_locus_signal_pvalues) != M:
        raise ValueError("locus_screen_pvalues and within_locus_signal_pvalues must have same length.")

    sel_loci = _bh_select(locus_screen_pvalues, alpha=q1)
    R1 = len(sel_loci)
    if R1 == 0 or M == 0:
        return TowerCutFDRResult(
            level1_selected_loci=(),
            level2_selected_signals=(),
            effective_level2_alpha=0.0,
            n_loci=M,
        )

    eff_q2 = float(q2 * (R1 / M))
    sel_signals: list[tuple[int, int]] = []
    for locus_idx in sel_loci:
        sig_sel = _bh_select(within_locus_signal_pvalues[locus_idx], alpha=eff_q2)
        for s_idx in sig_sel:
            sel_signals.append((locus_idx, s_idx))

    return TowerCutFDRResult(
        level1_selected_loci=tuple(sel_loci),
        level2_selected_signals=tuple(sel_signals),
        effective_level2_alpha=eff_q2,
        n_loci=M,
    )


@dataclass(frozen=True)
class NegativeControlGateResult:
    """VPVNP-Bridge-0 negative-control calibration harness result."""

    n_replicates: int
    pure_null_fp_rate: float
    pure_null_max_pp: float
    permuted_ld_fp_rate: float
    shifted_window_fp_rate: float
    max_allowed_fp_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "VPVNP-Bridge-0",
            "n_replicates": self.n_replicates,
            "pure_null_fp_rate": float(self.pure_null_fp_rate),
            "pure_null_max_pp": float(self.pure_null_max_pp),
            "permuted_ld_fp_rate": float(self.permuted_ld_fp_rate),
            "shifted_window_fp_rate": float(self.shifted_window_fp_rate),
            "max_allowed_fp_rate": float(self.max_allowed_fp_rate),
            "passed": bool(self.passed),
        }


def run_vpvnp_bridge0_gate(
    n_replicates: int = 40,
    n_snps: int = 50,
    coloc_threshold: float = 0.80,
    max_fp_rate: float = 0.05,
    seed: int = 20261213,
) -> NegativeControlGateResult:
    """Run VPVNP-Bridge-0 negative-control gate across three adversarial null regimes."""
    rng = make_rng(seed)
    idx = np.arange(n_snps)
    R = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(R + 1e-6 * np.eye(n_snps))

    null_fp = 0
    null_max_pp = 0.0
    perm_fp = 0
    shift_fp = 0

    for _rep in range(n_replicates):
        z1 = L @ rng.standard_normal(n_snps) + 6.5 * R[:, n_snps // 2]
        z2_null = L @ rng.standard_normal(n_snps)
        res_null = exact_2k_subset_lattice(np.vstack([z1, z2_null]))
        pp_n = res_null.pp_shared.unwrap() if res_null.pp_shared.is_observed else 0.0
        null_max_pp = max(null_max_pp, pp_n)
        if pp_n >= coloc_threshold:
            null_fp += 1

        z2_sig = L @ rng.standard_normal(n_snps) + 6.0 * R[:, n_snps // 2]
        perm = rng.permutation(n_snps)
        if abs(int(np.where(perm == n_snps // 2)[0][0]) - n_snps // 2) <= 4:
            perm = np.roll(perm, n_snps // 3)
        res_perm = exact_2k_subset_lattice(np.vstack([z1, z2_sig[perm]]))
        pp_p = res_perm.pp_shared.unwrap() if res_perm.pp_shared.is_observed else 0.0
        if pp_p >= coloc_threshold:
            perm_fp += 1

        z1_left = L @ rng.standard_normal(n_snps) + 7.0 * R[:, 5]
        z2_right = L @ rng.standard_normal(n_snps) + 7.0 * R[:, n_snps - 6]
        res_shift = exact_2k_subset_lattice(np.vstack([z1_left, z2_right]))
        pp_s = res_shift.pp_shared.unwrap() if res_shift.pp_shared.is_observed else 0.0
        if pp_s >= coloc_threshold:
            shift_fp += 1

    r_null = null_fp / max(n_replicates, 1)
    r_perm = perm_fp / max(n_replicates, 1)
    r_shift = shift_fp / max(n_replicates, 1)
    passed = bool(r_null < max_fp_rate and r_perm < max_fp_rate and r_shift < max_fp_rate)

    return NegativeControlGateResult(
        n_replicates=n_replicates,
        pure_null_fp_rate=r_null,
        pure_null_max_pp=null_max_pp,
        permuted_ld_fp_rate=r_perm,
        shifted_window_fp_rate=r_shift,
        max_allowed_fp_rate=max_fp_rate,
        passed=passed,
    )


def compute_cochran_q_het(
    betas_by_ancestry: Mapping[str, float],
    ses_by_ancestry: Mapping[str, float],
) -> tuple[float, int, float]:
    """Compute empirical inverse-variance weighted Cochran's Q_Het across harmonized multi-ancestry betas."""
    common = [a for a in betas_by_ancestry if a in ses_by_ancestry]
    weights: list[float] = []
    betas: list[float] = []
    for a in common:
        b = float(betas_by_ancestry[a])
        s = float(ses_by_ancestry[a])
        if math.isfinite(b) and math.isfinite(s) and s > 0.0:
            weights.append(1.0 / (s * s))
            betas.append(b)
    k = len(betas)
    if k < 2:
        return float("nan"), 0, float("nan")
    w = np.asarray(weights, dtype=np.float64)
    b_arr = np.asarray(betas, dtype=np.float64)
    b_fe = float(np.sum(w * b_arr) / np.sum(w))
    q_stat = float(np.sum(w * ((b_arr - b_fe) ** 2)))
    df = k - 1
    p_het = float(chi2.sf(q_stat, df=df))
    return q_stat, df, p_het


@dataclass(frozen=True)
class StratifiedXAncFineMapOut:
    """Stratified cross-ancestry fine-mapping tier enforcing BAR_INCREMENT == 0."""

    locus: str
    cs95_eur: int
    cs95_xanc: int
    shrinkage: float
    max_pip: float
    p_het: float
    inverted_afr_ld: bool
    is_mhc: bool
    eps_op: float
    tier: str
    certified: bool
    cochran_q: float | None = None
    cochran_df: int | None = None


def classify_xanc_finemap_tier(
    *,
    locus: str,
    cs95_eur: int,
    cs95_xanc: int,
    max_pip: float,
    p_het: float | None = None,
    betas_by_ancestry: Mapping[str, float] | None = None,
    ses_by_ancestry: Mapping[str, float] | None = None,
    inverted_afr_ld: bool = False,
    is_mhc: bool = False,
    eps_op: float = 0.0,
    min_shrinkage: float = 0.25,
    min_pip: float = 0.80,
    min_p_het: float = 0.05,
    mhc_eps_op_threshold: float = 0.50,
) -> StratifiedXAncFineMapOut:
    """Assign stratified cross-ancestry fine-mapping outcome with empirical Cochran's Q_Het."""
    assert_bar_increment_zero()
    q_stat: float | None = None
    q_df: int | None = None
    eff_p_het = float(p_het) if p_het is not None else float("nan")
    if betas_by_ancestry is not None and ses_by_ancestry is not None:
        q_stat, q_df, eff_p_het = compute_cochran_q_het(betas_by_ancestry, ses_by_ancestry)

    shrink = float(1.0 - (cs95_xanc / cs95_eur)) if cs95_eur > 0 else 0.0

    if is_mhc and (eps_op > mhc_eps_op_threshold or shrink <= 0.0):
        tier, cert = "H1_MHC_UNSHRUNK", False
    elif inverted_afr_ld:
        tier, cert = "H1_HELD_AFR_INVERTED_LD", False
    elif not math.isfinite(eff_p_het) or eff_p_het < min_p_het:
        tier, cert = "H1_HET_NOMINAL", False
    elif shrink >= min_shrinkage and math.isfinite(max_pip) and max_pip >= min_pip:
        tier, cert = "H2_FINEMAP_XANC", True
    else:
        tier, cert = "H1_SUGGESTIVE", False

    return StratifiedXAncFineMapOut(
        locus=locus,
        cs95_eur=int(cs95_eur),
        cs95_xanc=int(cs95_xanc),
        shrinkage=round(shrink, 4),
        max_pip=float(max_pip),
        p_het=float(eff_p_het),
        inverted_afr_ld=bool(inverted_afr_ld),
        is_mhc=bool(is_mhc),
        eps_op=float(eps_op),
        tier=tier,
        certified=cert,
        cochran_q=q_stat,
        cochran_df=q_df,
    )
