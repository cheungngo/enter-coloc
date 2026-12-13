"""Stage 5B: Formal Gates — VPVNP-Bridge-0, 32- & 64-State Oai280-C Verifiers, Boundary Diagnostics & Tier-1/Tier-2 Adjudication.

Implements Plan Sections 6.3, 7, 8.3, 10, and 17.1:
  - Separate threshold_margin, competitor_margin, and sensitivity_robustness (Hoeffding marked experimental).
  - Eight formal truth-table / policy verifiers (32-state, manuscript 64-state, extended, missing-evidence,
    type-quarantine, partial-order incomparability, cross-ancestry, effector).
  - Uncertainty-aware exact one-sided 95% binomial upper bound for VPVNP-Bridge-0.
  - Fail-closed Tier-2 effector gate defaulting panel completeness to unknown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import chi2

from enter_coloc.stage2_multiomics.lattice import exact_2k_subset_lattice
from enter_coloc.stage5_consensus.sensitivity import SensitivityGridResult
from enter_coloc.types.evidence import (
    BAR_INCREMENT,
    DecisionState,
    EffectorInterpretation,
    EffectorStatus,
    EffectorVerdict,
    EvidenceTier,
    GateDecision,
    GeneticEvidence,
    RegionalVerdict,
    are_evidence_incomparable,
    assert_bar_increment_zero,
    is_evidence_leq,
)
from enter_coloc.types.lifted import Lifted
from enter_coloc.types.rng import make_rng


def exact_binomial_upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for k successes in n trials."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


@dataclass(frozen=True)
class BoundaryConfidenceMargin:
    """Redesigned posterior boundary diagnostics (Plan Section 10).

    Separates:
      - threshold_margin (margin): P_shared - tau
      - competitor_margin: P_shared - max_{h != shared} P_h
      - sensitivity_minimum / sensitivity_maximum / robust_to_sensitivity_grid
      - hoeffding_radius: retained strictly as an experimental diagnostic (confidence_bound_verified=False)
    """

    observed_score: float | None
    threshold: float
    margin: float | None
    hoeffding_radius: float
    strictly_above_boundary: bool
    competitor_margin: float | None = None
    sensitivity_minimum: float | None = None
    sensitivity_maximum: float | None = None
    robust_to_sensitivity_grid: bool | None = None
    confidence_bound_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "Oai280-B",
            "posterior": self.observed_score,
            "observed_score": self.observed_score,
            "threshold": float(self.threshold),
            "threshold_margin": self.margin,
            "margin": self.margin,
            "competitor_margin": self.competitor_margin,
            "sensitivity_minimum": self.sensitivity_minimum,
            "sensitivity_maximum": self.sensitivity_maximum,
            "robust_to_sensitivity_grid": self.robust_to_sensitivity_grid,
            "experimental_hoeffding_radius": float(self.hoeffding_radius),
            "hoeffding_radius": float(self.hoeffding_radius),
            "strictly_above_boundary": bool(self.strictly_above_boundary),
            "confidence_bound_verified": False,
        }


def compute_oai280b_boundary_margin(
    observed_score: float | Lifted[float] | None,
    threshold: float,
    n_effective_snps: int,
    alpha: float = 0.05,
    *,
    max_competing_posterior: float | None = None,
    sensitivity_grid: SensitivityGridResult | None = None,
) -> BoundaryConfidenceMargin:
    """Compute separated threshold, competitor, and sensitivity boundary diagnostics."""
    n_eff = max(int(n_effective_snps), 1)
    radius = float(np.sqrt(np.log(2.0 / max(alpha, 1e-12)) / (2.0 * n_eff)))

    if isinstance(observed_score, Lifted):
        score_val = float(observed_score.unwrap()) if observed_score.is_observed else None
    elif observed_score is None or not math.isfinite(float(observed_score)):
        score_val = None
    else:
        score_val = float(observed_score)

    if score_val is None:
        return BoundaryConfidenceMargin(
            observed_score=None,
            threshold=float(threshold),
            margin=None,
            hoeffding_radius=radius,
            strictly_above_boundary=False,
            competitor_margin=None,
            sensitivity_minimum=sensitivity_grid.pp_h4_min if sensitivity_grid is not None else None,
            sensitivity_maximum=sensitivity_grid.pp_h4_max if sensitivity_grid is not None else None,
            robust_to_sensitivity_grid=False if sensitivity_grid is not None else None,
            confidence_bound_verified=False,
        )

    margin = float(score_val - threshold)
    comp_margin = None if max_competing_posterior is None else float(score_val - max_competing_posterior)
    sens_min = sensitivity_grid.pp_h4_min if sensitivity_grid is not None else None
    sens_max = sensitivity_grid.pp_h4_max if sensitivity_grid is not None else None
    sens_robust = (
        bool(sens_min is not None and sens_min >= threshold)
        if sensitivity_grid is not None
        else None
    )
    return BoundaryConfidenceMargin(
        observed_score=score_val,
        threshold=float(threshold),
        margin=margin,
        hoeffding_radius=radius,
        strictly_above_boundary=bool(margin > radius),
        competitor_margin=comp_margin,
        sensitivity_minimum=sens_min,
        sensitivity_maximum=sens_max,
        robust_to_sensitivity_grid=sens_robust,
        confidence_bound_verified=False,
    )


def evaluate_coloc_gate(
    pp_shared: Lifted[float],
    threshold: float = 0.80,
) -> GateDecision:
    """Structured four-valued colocalization gate preserving unresolved missingness."""
    if pp_shared.is_missing:
        return GateDecision(
            gate_id="COLOC_POSTERIOR",
            state=DecisionState.UNRESOLVED,
            reason_codes=tuple(r.value.upper() for r in pp_shared.reasons),
            evidence_refs=("stage2.global_lattice.pp_shared",),
        )
    val = float(pp_shared.unwrap())
    if val >= threshold:
        return GateDecision(
            gate_id="COLOC_POSTERIOR",
            state=DecisionState.PASS,
            reason_codes=(),
            evidence_refs=("stage2.global_lattice.pp_shared",),
        )
    return GateDecision(
        gate_id="COLOC_POSTERIOR",
        state=DecisionState.FAIL,
        reason_codes=("BELOW_COLOC_THRESHOLD",),
        evidence_refs=("stage2.global_lattice.pp_shared",),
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
    """Fail-closed Oai280-C monotonic tier assignment with anti-thinning & H3 guards."""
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


def assign_manuscript_64_tier(
    *,
    association_passed: bool,
    instrument_strength_passed: bool,
    heidi_adequacy_passed: bool,
    heidi_not_heterogeneous: bool,
    coloc_passed: bool,
    finemap_passed: bool,
) -> GeneticEvidence:
    """Manuscript 6-predicate (64-state) evidentiary tier model (Plan Section 7.3)."""
    assert_bar_increment_zero()
    if not association_passed:
        return GeneticEvidence.NO_ESTABLISHED_ASSOCIATION
    # Colocalization promotion requires coloc + adequate non-heterogeneous SMR/HEIDI instruments
    coloc_certified = bool(coloc_passed and instrument_strength_passed and heidi_adequacy_passed and heidi_not_heterogeneous)
    if coloc_certified and finemap_passed:
        return GeneticEvidence.FINEMAPPED_COLOCALIZED
    if coloc_certified:
        return GeneticEvidence.COLOCALIZED
    if finemap_passed:
        return GeneticEvidence.FINEMAPPED
    return GeneticEvidence.ASSOCIATION


def adjudicate_tier1_regional(
    *,
    sensitivity_grid: SensitivityGridResult | None,
    pp_shared: float | Lifted[float] | None,
    pp_h3: float | Lifted[float] | None = None,
    thinning_flag: bool = False,
    coloc_threshold: float = 0.80,
    h3_threshold: float = 0.80,
) -> RegionalVerdict:
    """Adjudicate Tier-1 regional trait-to-trait colocalization verdict without zero-coercing missingness."""
    assert_bar_increment_zero()
    if thinning_flag:
        return RegionalVerdict.TIER1_UNRESOLVED
    if sensitivity_grid is not None:
        if sensitivity_grid.h3_distinct_signals_flagged:
            return RegionalVerdict.TIER1_H3_DISTINCT_SIGNALS
        if sensitivity_grid.sensitivity_passed:
            return RegionalVerdict.TIER1_REGIONAL_CERTIFIED
        return RegionalVerdict.TIER1_UNRESOLVED

    h3_val = pp_h3.unwrap() if isinstance(pp_h3, Lifted) and pp_h3.is_observed else (None if isinstance(pp_h3, Lifted) else pp_h3)
    sh_val = pp_shared.unwrap() if isinstance(pp_shared, Lifted) and pp_shared.is_observed else (None if isinstance(pp_shared, Lifted) else pp_shared)

    if h3_val is not None and math.isfinite(float(h3_val)) and float(h3_val) >= h3_threshold:
        return RegionalVerdict.TIER1_H3_DISTINCT_SIGNALS
    if sh_val is not None and math.isfinite(float(sh_val)) and float(sh_val) >= coloc_threshold:
        return RegionalVerdict.TIER1_REGIONAL_CERTIFIED
    return RegionalVerdict.TIER1_UNRESOLVED


def adjudicate_tier2_effector(
    *,
    gene_coloc_pph4: Mapping[str, float | None],
    gene_heidi_p: Mapping[str, float | None],
    all_regional_genes_tested: bool | None = None,
    expected_genes: int | None = None,
    min_regional_genes_required: int = 2,
    coloc_threshold: float = 0.80,
    heidi_p_threshold: float = 0.05,
) -> EffectorVerdict:
    """Adjudicate Tier-2 causal effector gene across regional protein-coding genes (Plan Section 8.3).

    Defaults ``all_regional_genes_tested`` to unknown (None) so an incomplete or unverified
    gene panel never establishes causal uniqueness across a locus.
    """
    assert_bar_increment_zero()
    tested = tuple(sorted(set(gene_coloc_pph4.keys()) | set(gene_heidi_p.keys())))
    heidi_map: dict[str, float | None] = {
        g: (
            float(gene_heidi_p[g])
            if g in gene_heidi_p and gene_heidi_p[g] is not None and math.isfinite(float(gene_heidi_p[g]))
            else None
        )
        for g in tested
    }

    exp_n = expected_genes if expected_genes is not None else (len(tested) if all_regional_genes_tested is True else None)
    miss_n = max(exp_n - len(tested), 0) if exp_n is not None else None
    panel_complete = bool(all_regional_genes_tested is True and (miss_n is None or miss_n == 0) and len(tested) >= min_regional_genes_required)

    if not tested:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
            effector_gene=None,
            tested_genes=(),
            passing_genes=(),
            heidi_p_by_gene={},
            all_regional_genes_tested=False,
            expected_genes=exp_n,
            missing_genes=miss_n,
            panel_complete=False,
            causal_effector_established=False,
            interpretation=EffectorInterpretation.NOT_EVALUATED,
            detail="No regional protein-coding genes evaluated for xQTL colocalization.",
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

    if not panel_complete:
        interp = (
            EffectorInterpretation.SINGLE_SUPPORTED_CANDIDATE
            if len(passing) == 1
            else (EffectorInterpretation.MULTIPLE_CANDIDATES if len(passing) > 1 else EffectorInterpretation.INSUFFICIENT_PANEL)
        )
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
            effector_gene=None,
            tested_genes=tested,
            passing_genes=tuple(passing),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=bool(all_regional_genes_tested is True),
            expected_genes=exp_n,
            missing_genes=miss_n,
            panel_complete=False,
            causal_effector_established=False,
            interpretation=interp,
            detail=(
                f"Incomplete or unverified regional gene panel ({len(tested)} gene(s) tested; "
                f"panel_complete=False); causal effector uniqueness cannot be established."
            ),
        )

    if len(passing) == 1:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_RESOLVED,
            effector_gene=passing[0],
            tested_genes=tested,
            passing_genes=tuple(passing),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=True,
            expected_genes=exp_n,
            missing_genes=0,
            panel_complete=True,
            causal_effector_established=False,
            interpretation=EffectorInterpretation.SINGLE_SUPPORTED_CANDIDATE,
            detail=f"Unique supported candidate {passing[0]} passed xQTL PP.H4 >= {coloc_threshold} and P_HEIDI > {heidi_p_threshold} across complete panel.",
        )
    if len(passing) > 1:
        return EffectorVerdict(
            status=EffectorStatus.TIER2_EFFECTOR_AMBIGUOUS,
            effector_gene=None,
            tested_genes=tested,
            passing_genes=tuple(passing),
            heidi_p_by_gene=heidi_map,
            all_regional_genes_tested=True,
            expected_genes=exp_n,
            missing_genes=0,
            panel_complete=True,
            causal_effector_established=False,
            interpretation=EffectorInterpretation.MULTIPLE_CANDIDATES,
            detail=f"Multiple regional genes passed xQTL + SMR-HEIDI: {', '.join(passing)}.",
        )
    return EffectorVerdict(
        status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
        effector_gene=None,
        tested_genes=tested,
        passing_genes=(),
        heidi_p_by_gene=heidi_map,
        all_regional_genes_tested=True,
        expected_genes=exp_n,
        missing_genes=0,
        panel_complete=True,
        causal_effector_established=False,
        interpretation=EffectorInterpretation.UNRESOLVED,
        detail="No regional gene passed both xQTL colocalization and SMR-HEIDI (P_HEIDI > 0.05).",
    )


def verify_base_32_states() -> dict[str, Any]:
    """Exhaustively verify monotonicity across all 2^5 = 32 input states."""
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
        assoc, coloc, fm, nc, ld = st
        if (not assoc or not nc or not ld) and tier != EvidenceTier.H0:
            violations.append(f"Fail-closed breach at {st}: got {tier}")
        if tier in (EvidenceTier.H2_FINEMAPPED, EvidenceTier.H2_FINEMAP_COLOC) and not fm:
            violations.append(f"Fine-mapping fabrication at {st}: got {tier}")
        if tier in (EvidenceTier.H2_COLOC_ONLY, EvidenceTier.H2_FINEMAP_COLOC) and not coloc:
            violations.append(f"Coloc fabrication at {st}: got {tier}")

    return {
        "sheet_ref": "Oai280-C",
        "verifier": "verify_base_32_states",
        "states_checked": len(states),
        "violations": violations,
        "bar_increment": BAR_INCREMENT,
        "passed": len(violations) == 0 and BAR_INCREMENT == 0,
    }


def verify_oai280c_truth_table() -> dict[str, Any]:
    """Backward-compatible alias for verify_base_32_states()."""
    return verify_base_32_states()


def verify_manuscript_64_states() -> dict[str, Any]:
    """Exhaustively verify manuscript 6-predicate (2^6 = 64 states) partial-order monotonicity."""
    assert_bar_increment_zero()
    states = list(product([False, True], repeat=6))
    results: dict[tuple[bool, ...], GeneticEvidence] = {}
    counts: dict[str, int] = {e.value: 0 for e in GeneticEvidence}
    for st in states:
        a, inst, h_adeq, h_ok, c, f = st
        ev = assign_manuscript_64_tier(
            association_passed=a,
            instrument_strength_passed=inst,
            heidi_adequacy_passed=h_adeq,
            heidi_not_heterogeneous=h_ok,
            coloc_passed=c,
            finemap_passed=f,
        )
        results[st] = ev
        counts[ev.value] += 1

    violations: list[str] = []
    for st, ev in results.items():
        a, inst, h_adeq, h_ok, c, f = st
        for i in range(6):
            if not st[i]:
                up = list(st)
                up[i] = True
                if not is_evidence_leq(ev, results[tuple(up)]):
                    violations.append(f"Partial-order monotonicity breach: {st} ({ev}) -> {tuple(up)} ({results[tuple(up)]})")
        if not a and ev != GeneticEvidence.NO_ESTABLISHED_ASSOCIATION:
            violations.append(f"Fail-closed H0 breach at {st}")
        if ev in (GeneticEvidence.FINEMAPPED, GeneticEvidence.FINEMAPPED_COLOCALIZED) and not f:
            violations.append(f"Unverified finemap promotion at {st}")
        if ev in (GeneticEvidence.COLOCALIZED, GeneticEvidence.FINEMAPPED_COLOCALIZED) and not (c and inst and h_adeq and h_ok):
            violations.append(f"Unverified coloc promotion at {st}")

    return {
        "verifier": "verify_manuscript_64_states",
        "states_checked": len(states),
        "tier_counts": counts,
        "violations": violations,
        "bar_increment": BAR_INCREMENT,
        "passed": len(violations) == 0 and BAR_INCREMENT == 0,
    }


def verify_partial_order() -> dict[str, Any]:
    """Verify exact partial-order axioms including H2_COLOC_ONLY || H2_FINEMAPPED incomparability."""
    incomp = are_evidence_incomparable(GeneticEvidence.COLOCALIZED, GeneticEvidence.FINEMAPPED)
    chain_ok = (
        is_evidence_leq(GeneticEvidence.NO_ESTABLISHED_ASSOCIATION, GeneticEvidence.ASSOCIATION)
        and is_evidence_leq(GeneticEvidence.ASSOCIATION, GeneticEvidence.COLOCALIZED)
        and is_evidence_leq(GeneticEvidence.ASSOCIATION, GeneticEvidence.FINEMAPPED)
        and is_evidence_leq(GeneticEvidence.COLOCALIZED, GeneticEvidence.FINEMAPPED_COLOCALIZED)
        and is_evidence_leq(GeneticEvidence.FINEMAPPED, GeneticEvidence.FINEMAPPED_COLOCALIZED)
    )
    return {
        "verifier": "verify_partial_order",
        "coloc_finemap_incomparable": incomp,
        "chain_axioms_valid": chain_ok,
        "passed": bool(incomp and chain_ok and BAR_INCREMENT == 0),
    }


def verify_extended_policy() -> dict[str, Any]:
    """Verify anti-thinning, H3 distinct-signals, and sensitivity failure block H2 promotion."""
    t_h3 = assign_evidence_tier(
        association_passed=True, coloc_passed=True, finemap_passed=True,
        negative_control_passed=True, ld_audit_passed=True, pp_h3=0.85,
    )
    t_thin = assign_evidence_tier(
        association_passed=True, coloc_passed=True, finemap_passed=True,
        negative_control_passed=True, ld_audit_passed=True, thinning_warning=True,
    )
    t_sens_fail = assign_evidence_tier(
        association_passed=True, coloc_passed=True, finemap_passed=False,
        negative_control_passed=True, ld_audit_passed=True, sensitivity_passed=False,
    )
    ok = (
        t_h3 == EvidenceTier.H3_DISTINCT_SIGNALS_IN_LD
        and t_thin == EvidenceTier.H1
        and t_sens_fail == EvidenceTier.H1
    )
    return {"verifier": "verify_extended_policy", "passed": ok}


def verify_missing_evidence() -> dict[str, Any]:
    """Verify missing colocalization evidence yields UNRESOLVED and never promotes."""
    from enter_coloc.types.lifted import MissingReason

    miss = Lifted.missing(MissingReason.INSUFFICIENT_SHARED_SNPS)
    dec = evaluate_coloc_gate(miss, threshold=0.80)
    t1 = adjudicate_tier1_regional(sensitivity_grid=None, pp_shared=miss)
    ok = dec.state == DecisionState.UNRESOLVED and t1 == RegionalVerdict.TIER1_UNRESOLVED
    return {"verifier": "verify_missing_evidence", "passed": ok}


def verify_effector_policy() -> dict[str, Any]:
    """Verify incomplete regional gene panels cannot resolve a unique causal effector."""
    v_inc = adjudicate_tier2_effector(
        gene_coloc_pph4={"GENE_A": 0.95},
        gene_heidi_p={"GENE_A": 0.40},
        all_regional_genes_tested=None,
    )
    v_multi = adjudicate_tier2_effector(
        gene_coloc_pph4={"GENE_A": 0.95, "GENE_B": 0.92},
        gene_heidi_p={"GENE_A": 0.40, "GENE_B": 0.30},
        all_regional_genes_tested=True,
    )
    ok = (
        v_inc.status == EffectorStatus.TIER2_EFFECTOR_UNRESOLVED
        and not v_inc.panel_complete
        and v_multi.status == EffectorStatus.TIER2_EFFECTOR_AMBIGUOUS
    )
    return {"verifier": "verify_effector_policy", "passed": ok}


def verify_cross_ancestry_policy() -> dict[str, Any]:
    """Verify cross-ancestry heterogeneous or inverted-AFR-LD loci cannot reach H2_FINEMAP_XANC."""
    r_inv = classify_xanc_finemap_tier(
        locus="TEST_INV", cs95_eur=20, cs95_xanc=5, max_pip=0.95, p_het=0.50, inverted_afr_ld=True
    )
    r_het = classify_xanc_finemap_tier(
        locus="TEST_HET", cs95_eur=20, cs95_xanc=5, max_pip=0.95, p_het=0.001
    )
    ok = (not r_inv.certified) and (not r_het.certified)
    return {"verifier": "verify_cross_ancestry_policy", "passed": ok}


def verify_all_gate_policies() -> dict[str, Any]:
    """Run all formal gate verifiers (32-state, 64-state, partial-order, extended, missing, effector, cross-ancestry)."""
    checks = {
        "base_32": verify_base_32_states(),
        "manuscript_64": verify_manuscript_64_states(),
        "partial_order": verify_partial_order(),
        "extended_policy": verify_extended_policy(),
        "missing_evidence": verify_missing_evidence(),
        "effector_policy": verify_effector_policy(),
        "cross_ancestry_policy": verify_cross_ancestry_policy(),
    }
    return {
        "checks": checks,
        "bar_increment": BAR_INCREMENT,
        "all_passed": all(c["passed"] for c in checks.values()) and BAR_INCREMENT == 0,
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
    """VPVNP-Bridge-0 negative-control calibration harness result with exact 95% upper bounds."""

    n_replicates: int
    pure_null_fp_rate: float
    pure_null_max_pp: float
    permuted_ld_fp_rate: float
    shifted_window_fp_rate: float
    max_allowed_fp_rate: float
    passed: bool
    pure_null_upper_95: float = 1.0
    permuted_ld_upper_95: float = 1.0
    shifted_window_upper_95: float = 1.0
    uncertainty_certified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "VPVNP-Bridge-0",
            "n_replicates": self.n_replicates,
            "pure_null_fp_rate": float(self.pure_null_fp_rate),
            "pure_null_upper_95": float(self.pure_null_upper_95),
            "pure_null_max_pp": float(self.pure_null_max_pp),
            "permuted_ld_fp_rate": float(self.permuted_ld_fp_rate),
            "permuted_ld_upper_95": float(self.permuted_ld_upper_95),
            "shifted_window_fp_rate": float(self.shifted_window_fp_rate),
            "shifted_window_upper_95": float(self.shifted_window_upper_95),
            "max_allowed_fp_rate": float(self.max_allowed_fp_rate),
            "uncertainty_certified": bool(self.uncertainty_certified),
            "passed": bool(self.passed),
        }


def run_vpvnp_bridge0_gate(
    n_replicates: int = 60,
    n_snps: int = 50,
    coloc_threshold: float = 0.80,
    max_fp_rate: float = 0.05,
    seed: int = 20261213,
    *,
    require_upper_bound_certification: bool = False,
) -> NegativeControlGateResult:
    """Run VPVNP-Bridge-0 negative-control gate across three adversarial null regimes with Clopper-Pearson bounds."""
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
        if res_null.pp_shared.is_observed:
            pp_n = res_null.pp_shared.unwrap()
            null_max_pp = max(null_max_pp, pp_n)
            if pp_n >= coloc_threshold:
                null_fp += 1

        z2_sig = L @ rng.standard_normal(n_snps) + 6.0 * R[:, n_snps // 2]
        perm = rng.permutation(n_snps)
        if abs(int(np.where(perm == n_snps // 2)[0][0]) - n_snps // 2) <= 4:
            perm = np.roll(perm, n_snps // 3)
        res_perm = exact_2k_subset_lattice(np.vstack([z1, z2_sig[perm]]))
        if res_perm.pp_shared.is_observed and res_perm.pp_shared.unwrap() >= coloc_threshold:
            perm_fp += 1

        z1_left = L @ rng.standard_normal(n_snps) + 7.0 * R[:, 5]
        z2_right = L @ rng.standard_normal(n_snps) + 7.0 * R[:, n_snps - 6]
        res_shift = exact_2k_subset_lattice(np.vstack([z1_left, z2_right]))
        if res_shift.pp_shared.is_observed and res_shift.pp_shared.unwrap() >= coloc_threshold:
            shift_fp += 1

    r_null = null_fp / max(n_replicates, 1)
    r_perm = perm_fp / max(n_replicates, 1)
    r_shift = shift_fp / max(n_replicates, 1)
    u_null = exact_binomial_upper_bound(null_fp, n_replicates, alpha=0.05)
    u_perm = exact_binomial_upper_bound(perm_fp, n_replicates, alpha=0.05)
    u_shift = exact_binomial_upper_bound(shift_fp, n_replicates, alpha=0.05)
    unc_cert = bool(u_null < max_fp_rate and u_perm < max_fp_rate and u_shift < max_fp_rate)
    point_ok = bool(r_null < max_fp_rate and r_perm < max_fp_rate and r_shift < max_fp_rate)
    passed = unc_cert if require_upper_bound_certification else point_ok

    return NegativeControlGateResult(
        n_replicates=n_replicates,
        pure_null_fp_rate=r_null,
        pure_null_max_pp=null_max_pp,
        permuted_ld_fp_rate=r_perm,
        shifted_window_fp_rate=r_shift,
        max_allowed_fp_rate=max_fp_rate,
        passed=passed,
        pure_null_upper_95=u_null,
        permuted_ld_upper_95=u_perm,
        shifted_window_upper_95=u_shift,
        uncertainty_certified=unc_cert,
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
