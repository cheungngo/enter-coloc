"""Stage 5B: Formal Gates — VPVNP-Bridge-0, Oai280-B/C Tier Lattice, VPVNP-Tower-Cut-A.

Implements:
- VPVNP-Bridge-0: Negative-control calibration harness (pure-null trait 2,
  permuted LD rows, shifted non-causal windows; must yield < 0.05 FP promotion).
- Oai280-B: Finite-confidence boundary margin envelopes around promotion thresholds.
- Oai280-C: Fail-closed monotonic tier lattice (H0 -> H1 -> H2_COLOC_ONLY /
  H2_FINEMAPPED -> H2_FINEMAP_COLOC) with exhaustive 32-state truth-table verifier.
- VPVNP-Tower-Cut-A: Two-level dyadic FDR preserving colocalization power.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np

from enter_coloc.stage2_multiomics.lattice import exact_2k_subset_lattice
from enter_coloc.types.evidence import BAR_INCREMENT, EvidenceTier, assert_bar_increment_zero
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
) -> EvidenceTier:
    """Fail-closed Oai280-C monotonic tier assignment (all boolean inputs required).

    Enforces:
      - If ld_audit_passed or negative_control_passed is False -> H0.
      - If association_passed is False -> H0.
      - H1 requires association_passed (plus ld_audit & negative_control).
      - H2_COLOC_ONLY requires H1 + coloc_passed.
      - H2_FINEMAPPED requires H1 + finemap_passed.
      - H2_FINEMAP_COLOC requires H1 + coloc_passed + finemap_passed.
      - BAR_INCREMENT == 0 always asserted.
    """
    assert_bar_increment_zero()
    if not (ld_audit_passed and negative_control_passed and association_passed):
        return EvidenceTier.H0
    if coloc_passed and finemap_passed:
        return EvidenceTier.H2_FINEMAP_COLOC
    if coloc_passed:
        return EvidenceTier.H2_COLOC_ONLY
    if finemap_passed:
        return EvidenceTier.H2_FINEMAPPED
    return EvidenceTier.H1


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

    # Check monotonicity: flipping any False -> True must never decrease tier rank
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

    # Check fail-closed invariants: if ld_audit=False or neg_ctrl=False or assoc=False -> H0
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
    """Run VPVNP-Tower-Cut-A two-level hierarchical dyadic BH-FDR.

    Level 1 screens loci at BH(q1), yielding R1 selected loci out of M.
    Level 2 tests signals within each selected locus at BH(q2 * R1 / M),
    preserving selective FDR control while boosting colocalization power.
    """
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
    """Run VPVNP-Bridge-0 negative-control gate across three adversarial null regimes.

    1) Pure-null second trait: Trait 1 has strong causal signal (Z1 up to 8), Trait 2 ~ N(0, R).
    2) Permuted LD rows: Trait 1 & Trait 2 signals with randomly permuted variant alignment.
    3) Shifted non-causal window: Trait 1 causal at index 5, Trait 2 causal at distant index 45 (r^2 ~ 0).
    """
    rng = make_rng(seed)
    idx = np.arange(n_snps)
    R = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(R + 1e-6 * np.eye(n_snps))

    null_fp = 0
    null_max_pp = 0.0
    perm_fp = 0
    shift_fp = 0

    for rep in range(n_replicates):
        # Regime 1: Pure-null Trait 2
        z1 = L @ rng.standard_normal(n_snps) + 6.5 * R[:, n_snps // 2]
        z2_null = L @ rng.standard_normal(n_snps)
        res_null = exact_2k_subset_lattice(np.vstack([z1, z2_null]))
        pp_n = res_null.pp_shared.unwrap() if res_null.pp_shared.is_observed else 0.0
        null_max_pp = max(null_max_pp, pp_n)
        if pp_n >= coloc_threshold:
            null_fp += 1

        # Regime 2: Permuted LD/variant alignment (breaks shared causal locus)
        z2_sig = L @ rng.standard_normal(n_snps) + 6.0 * R[:, n_snps // 2]
        perm = rng.permutation(n_snps)
        # Ensure causal peak actually moved away from center block
        if abs(int(np.where(perm == n_snps // 2)[0][0]) - n_snps // 2) <= 4:
            perm = np.roll(perm, n_snps // 3)
        res_perm = exact_2k_subset_lattice(np.vstack([z1, z2_sig[perm]]))
        pp_p = res_perm.pp_shared.unwrap() if res_perm.pp_shared.is_observed else 0.0
        if pp_p >= coloc_threshold:
            perm_fp += 1

        # Regime 3: Shifted non-causal window (distinct causal loci far apart)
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


def classify_xanc_finemap_tier(
    *,
    locus: str,
    cs95_eur: int,
    cs95_xanc: int,
    max_pip: float,
    p_het: float,
    inverted_afr_ld: bool = False,
    is_mhc: bool = False,
    eps_op: float = 0.0,
    min_shrinkage: float = 0.25,
    min_pip: float = 0.80,
    min_p_het: float = 0.05,
    mhc_eps_op_threshold: float = 0.50,
) -> StratifiedXAncFineMapOut:
    """Assign stratified cross-ancestry fine-mapping outcome with structural quarantine gates.

    Tiers:
      - ``H1_MHC_UNSHRUNK``: MHC locus with eps_op > threshold or zero CS95 shrinkage.
      - ``H1_HELD_AFR_INVERTED_LD``: AFR LD exceeds EUR LD (inverted haplotype).
      - ``H1_HET_NOMINAL``: Cross-ancestry heterogeneity p_het < min_p_het.
      - ``H2_FINEMAP_XANC``: Non-quarantined locus with CS95 shrinkage >= min_shrinkage and PIP >= min_pip.
      - ``H1_SUGGESTIVE``: Otherwise.
    """
    assert_bar_increment_zero()
    shrink = float(1.0 - (cs95_xanc / cs95_eur)) if cs95_eur > 0 else 0.0

    if is_mhc and (eps_op > mhc_eps_op_threshold or shrink <= 0.0):
        tier, cert = "H1_MHC_UNSHRUNK", False
    elif inverted_afr_ld:
        tier, cert = "H1_HELD_AFR_INVERTED_LD", False
    elif not math.isfinite(p_het) or p_het < min_p_het:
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
        p_het=float(p_het),
        inverted_afr_ld=bool(inverted_afr_ld),
        is_mhc=bool(is_mhc),
        eps_op=float(eps_op),
        tier=tier,
        certified=cert,
    )
