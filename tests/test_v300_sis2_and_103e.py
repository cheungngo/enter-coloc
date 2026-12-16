"""Comprehensive v3.0.0 (ENTER-SIS 2.0) test suite for enter-coloc.

Covers:
- Section 9: COLOC-01 through COLOC-08
- Section 11: Evidence governance ceiling (BAR_INCREMENT = 0, no replication from PP.H4)
- Section 13: ENTER-103E Benchmarks E103-09, E103-10, E103-11, E103-23, E103-24
- Section 14.2: CLI subcommands (audit-coverage, audit-shared-signals, compare-priors, audit-disagreement)
"""

from __future__ import annotations

import decimal
import json
import math
from pathlib import Path

import numpy as np
import pytest

import enter_coloc
from enter_coloc.api_v3 import (
    ColocLocusInput,
    ColocPolicy,
    analyze_colocalization,
    compute_exact_coloc_abf_cancellation_free,
)
from enter_coloc.certificates import (
    COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE,
    SignalIdentificationStatus,
    build_signal_pair_evidence,
    evaluate_locus_completeness,
    export_multi_signal_evidence,
)
from enter_coloc.cli.main import main as cli_main
from enter_coloc.disagreement import (
    DisagreementPolicy,
    MRColocRelationship,
    classify_mr_coloc_disagreement,
)
from enter_coloc.sensitivity_and_phenotype import (
    MolecularPhenotypeLevel,
    MolecularPhenotypeNode,
    PriorGridSpec,
    compute_prior_robustness_surface,
    resolve_molecular_phenotype_attribution,
)
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.types.evidence import BAR_INCREMENT


def _decimal_coloc_oracle(
    log_bf1: list[float],
    log_bf2: list[float],
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> dict[str, float]:
    """Arbitrary-precision Decimal reference oracle for exact 5-hypothesis coloc ABF."""
    with decimal.localcontext() as ctx:
        ctx.prec = 120
        ctx.Emax = 999999999
        ctx.Emin = -999999999
        d1 = [decimal.Decimal(str(x)).exp() for x in log_bf1]
        d2 = [decimal.Decimal(str(x)).exp() for x in log_bf2]
        dp1 = decimal.Decimal(str(p1))
        dp2 = decimal.Decimal(str(p2))
        dp12 = decimal.Decimal(str(p12))

        s1 = sum(d1, decimal.Decimal(0))
        s2 = sum(d2, decimal.Decimal(0))
        s4 = sum((a * b for a, b in zip(d1, d2)), decimal.Decimal(0))
        s3 = decimal.Decimal(0)
        for i, a in enumerate(d1):
            for j, b in enumerate(d2):
                if i != j:
                    s3 += a * b

        e0 = decimal.Decimal(1)
        e1 = dp1 * s1
        e2 = dp2 * s2
        e3 = dp1 * dp2 * s3
        e4 = dp12 * s4
        total = e0 + e1 + e2 + e3 + e4
        return {
            "pp_h0": float(e0 / total),
            "pp_h1": float(e1 / total),
            "pp_h2": float(e2 / total),
            "pp_h3": float(e3 / total),
            "pp_h4": float(e4 / total),
        }


def _make_shared_locus(n_variants: int = 150, peak_log_bf: float = 25.0) -> ColocLocusInput:
    lbf1 = np.full(n_variants, -0.5, dtype=np.float64)
    lbf2 = np.full(n_variants, -0.5, dtype=np.float64)
    lbf1[0] = peak_log_bf
    lbf2[0] = peak_log_bf
    return ColocLocusInput(
        locus_id="LOCUS_SHARED_STRONG",
        variant_ids=tuple(f"rs{i}" for i in range(n_variants)),
        log_bf_trait1=lbf1,
        log_bf_trait2=lbf2,
        n_reference_variants=n_variants,
        n_gwas_variants=n_variants,
        n_qtl_variants=n_variants,
        mr_p=1.2e-12,
        mr_beta=0.45,
    )


def _make_distinct_locus(n_variants: int = 150, peak_log_bf: float = 35.0) -> ColocLocusInput:
    lbf1 = np.full(n_variants, -0.5, dtype=np.float64)
    lbf2 = np.full(n_variants, -0.5, dtype=np.float64)
    lbf1[0] = peak_log_bf
    lbf2[1] = peak_log_bf
    return ColocLocusInput(
        locus_id="IL1RL1_ACTIVATED_CD4",
        variant_ids=tuple(f"rs{i}" for i in range(n_variants)),
        log_bf_trait1=lbf1,
        log_bf_trait2=lbf2,
        n_reference_variants=n_variants,
        n_gwas_variants=n_variants,
        n_qtl_variants=n_variants,
        mr_p=3.61e-12,
        mr_beta=0.6168,
    )


def test_version_and_standing_locks() -> None:
    assert enter_coloc.__version__ >= "3.0.0"
    assert BAR_INCREMENT == 0
    with pytest.raises(ValueError, match="allow_silent_fallback"):
        ColocPolicy(allow_silent_fallback=True)


# ---------------------------------------------------------------------------
# COLOC-06: Extreme-Z cancellation-free H3 oracle & edge-case tests
# ---------------------------------------------------------------------------


def test_coloc06_extreme_z_cancellation_free_against_decimal_oracle() -> None:
    # Z >= 50 -> log_bf ~ 0.5 * Z^2 ~ 1250..2500; naive exp(lsum12 - l_prod) cancels to 0!
    lbf1 = [2500.0, 2498.0, 10.0, -0.5, -1.0]
    lbf2 = [2499.0, 2497.5, 8.0, -0.5, -1.0]
    priors = ColocPriors(p1=1e-4, p2=1e-4, p12=1e-5)

    res = compute_exact_coloc_abf_cancellation_free(lbf1, lbf2, priors=priors)
    oracle = _decimal_coloc_oracle(lbf1, lbf2, p1=1e-4, p2=1e-4, p12=1e-5)

    assert res.status == "OK"
    assert res.pp_h3.is_observed and res.pp_h4.is_observed
    assert res.pp_h3.unwrap() > 0.0
    assert math.isclose(res.pp_h3.unwrap(), oracle["pp_h3"], rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(res.pp_h4.unwrap(), oracle["pp_h4"], rel_tol=1e-9, abs_tol=1e-12)
    total = sum(
        x.unwrap() for x in (res.pp_h0, res.pp_h1, res.pp_h2, res.pp_h3, res.pp_h4)
    )
    assert math.isclose(total, 1.0, rel_tol=1e-12)


def test_coloc06_dominant_shared_dominant_distinct_and_equal_bf() -> None:
    # Dominant shared variant at extreme Z = 60 (log_bf ~ 1800)
    shared = compute_exact_coloc_abf_cancellation_free(
        [1800.0, 0.0, 0.0, 0.0],
        [1800.0, 0.0, 0.0, 0.0],
    )
    assert shared.pp_h4.unwrap() > 0.999
    assert math.isfinite(shared.log_evidence["log_s3"])

    # Dominant distinct variants at extreme Z = 60
    distinct = compute_exact_coloc_abf_cancellation_free(
        [1800.0, 0.0, 0.0, 0.0],
        [0.0, 1800.0, 0.0, 0.0],
    )
    assert distinct.pp_h3.unwrap() > 0.999

    # Equal Bayes factors + permutation invariance
    eq1 = compute_exact_coloc_abf_cancellation_free([5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0])
    perm = [2, 0, 3, 1]
    l1 = np.array([12.0, 4.0, 9.5, -0.3])
    l2 = np.array([11.5, 3.0, 10.2, 0.1])
    orig = compute_exact_coloc_abf_cancellation_free(l1, l2)
    permuted = compute_exact_coloc_abf_cancellation_free(l1[perm], l2[perm])
    assert eq1.status == "OK"
    assert math.isclose(orig.pp_h3.unwrap(), permuted.pp_h3.unwrap(), rel_tol=1e-12)
    assert math.isclose(orig.pp_h4.unwrap(), permuted.pp_h4.unwrap(), rel_tol=1e-12)


def test_coloc06_single_variant_empty_and_nonfinite_inputs() -> None:
    # Empty locus -> Lifted.missing (never fabricated H0=1.0)
    empty = compute_exact_coloc_abf_cancellation_free([], [])
    assert empty.status == "INSUFFICIENT_SHARED_SNPS"
    assert empty.pp_h0.is_missing and empty.pp_h4.is_missing

    # Single variant -> Lifted.missing
    single = compute_exact_coloc_abf_cancellation_free([20.0], [20.0])
    assert single.status == "INSUFFICIENT_SHARED_SNPS"
    assert single.pp_h3.is_missing and single.pp_h4.is_missing

    # Nonfinite values excluded cleanly; if >= 2 finite remain, computes on finite subset
    mixed = compute_exact_coloc_abf_cancellation_free(
        [20.0, np.nan, 0.0, np.inf],
        [20.0, 1.0, 0.0, 5.0],
    )
    assert mixed.status == "OK"
    assert mixed.n_input == 4
    assert mixed.n_finite == 2
    assert mixed.n_nonfinite_excluded == 2

    # All nonfinite -> Lifted.missing
    all_bad = compute_exact_coloc_abf_cancellation_free([np.nan, np.inf], [1.0, 2.0])
    assert all_bad.status == "INSUFFICIENT_SHARED_SNPS"
    assert all_bad.pp_h4.is_missing


# ---------------------------------------------------------------------------
# COLOC-01, COLOC-02, COLOC-03 & ENTER-103E Benchmarks E103-09..11, E103-23..24
# ---------------------------------------------------------------------------


def test_coloc01_authoritative_api_and_no_replication_from_pph4() -> None:
    locus = _make_shared_locus(n_variants=150, peak_log_bf=25.0)
    ld = np.eye(150, dtype=np.float64)
    res = analyze_colocalization(locus=locus, model="abf", priors=ColocPriors(), ld_reference=ld)

    assert res.schema_version == "ENTER-SIS-2.0"
    assert res.enter_coloc_version >= "3.0.0"
    assert res.posterior_decomposition.pp_h4.unwrap() >= 0.75
    assert res.posterior_decomposition.pp34.unwrap() >= 0.75
    assert res.posterior_decomposition.rho_4_given_34.is_observed
    assert res.posterior_decomposition.namespaced_dominant_hypothesis == "COLOC.H4"
    assert res.mr_coloc_disagreement.relationship == MRColocRelationship.SHARED_SIGNAL_SUPPORTED
    assert res.backend_certificate.fallback_used is False
    assert res.backend_certificate.backend_status == "VALIDATED"
    assert res.ld_sensitivity["ld_validated"] is True

    # Standing locks: BAR_INCREMENT = 0 and high PP.H4 NEVER derives independent replication (P0-02 / ESI-004)
    assert res.evidence_ceiling.bar_increment == 0
    assert res.evidence_ceiling.clinical_efficacy_implied is False
    assert res.evidence_ceiling.replication_derived_from_pp_h4 is False
    assert res.evidence_ceiling.n_independent_replications == 0
    assert res.evidence_ceiling.replication_status == "REPLICATION.NOT_RUN"

    # Unsupported model must propagate error explicitly (never silently fall back)
    with pytest.raises(ValueError, match="Unsupported colocalization model"):
        analyze_colocalization(locus=locus, model="nonexistent_backend")


def test_e103_09_strong_mr_with_distinct_causal_signals() -> None:
    # Study 103EvA IL1RL1 activated CD4 eQTL (MR p = 3.61e-12, PP.H3 = 0.998, PP.H4 = 0.000254)
    cd4 = classify_mr_coloc_disagreement(
        mr_p=3.61e-12,
        mr_beta=0.6168,
        pp_h3=0.998,
        pp_h4=0.000254,
        n_aligned_variants=2500,
    )
    assert cd4.relationship == MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED
    assert cd4.weak_joint_posterior_guard_triggered is False
    assert cd4.rho_4_given_34.is_observed and cd4.rho_4_given_34.unwrap() < 0.01

    # Study 103EvA IL1RL1 lung sQTL (MR p = 1.21e-13, PP.H3 ~ 1.0, PP.H4 = 1.92e-16)
    lung = classify_mr_coloc_disagreement(
        mr_p=1.21e-13,
        pp_h3=0.999999,
        pp_h4=1.92e-16,
        n_aligned_variants=1800,
    )
    assert lung.relationship == MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED

    # End-to-end analyze_colocalization on distinct-signal locus
    res = analyze_colocalization(_make_distinct_locus(), model="abf")
    assert res.mr_coloc_disagreement.relationship == MRColocRelationship.DISTINCT_SIGNALS_SUPPORTED
    assert res.posterior_decomposition.namespaced_dominant_hypothesis == "COLOC.H3"
    assert res.evidence_ceiling.promotion_allowed is False


def test_e103_10_weak_joint_posterior_guard_cysltr1_and_cysltr2() -> None:
    # Study 103EvA CYSLTR1: PP.H3 = 0.0324, PP.H4 = 0.0339 -> PP34 = 0.0663 (raw rho ~ 0.511!)
    cysltr1 = classify_mr_coloc_disagreement(
        mr_p=0.00579,
        mr_beta=-0.0738,
        pp_h3=0.0324,
        pp_h4=0.0339,
        n_aligned_variants=2000,
    )
    assert cysltr1.relationship == MRColocRelationship.INSUFFICIENT_JOINT_SUPPORT
    assert cysltr1.weak_joint_posterior_guard_triggered is True
    assert cysltr1.rho_4_given_34.is_missing  # Guarded against being misread as 51% coloc!

    # Study 103EvA CYSLTR2: PP.H3 = 0.0457, PP.H4 = 0.0810 -> PP34 = 0.1266 (raw rho ~ 0.639!)
    cysltr2 = classify_mr_coloc_disagreement(
        mr_p=9.15e-4,
        mr_beta=-0.0524,
        pp_h3=0.0457,
        pp_h4=0.0810,
        n_aligned_variants=2000,
    )
    assert cysltr2.relationship == MRColocRelationship.INSUFFICIENT_JOINT_SUPPORT
    assert cysltr2.weak_joint_posterior_guard_triggered is True
    assert cysltr2.rho_4_given_34.is_missing

    # End-to-end analyze_colocalization on weak-joint locus triggers guard
    weak_locus = ColocLocusInput(
        locus_id="CYSLTR1_WEAK",
        variant_ids=tuple(f"rs{i}" for i in range(150)),
        log_bf_trait1=np.full(150, 0.2, dtype=np.float64),
        log_bf_trait2=np.full(150, 0.2, dtype=np.float64),
        mr_p=0.00579,
    )
    res = analyze_colocalization(weak_locus, model="abf")
    assert res.posterior_decomposition.weak_joint_posterior_guard_triggered is True
    assert res.posterior_decomposition.rho_4_given_34.is_missing
    assert res.mr_coloc_disagreement.relationship == MRColocRelationship.INSUFFICIENT_JOINT_SUPPORT


def test_e103_11_incomplete_regional_qtl_coverage_pde4c() -> None:
    # Study 103EvA PDE4C: only 46 aligned variants out of 2500 reference variants
    cert = evaluate_locus_completeness(
        n_reference_variants=2500,
        n_gwas_variants=2400,
        n_qtl_variants=48,
        n_shared_variants=48,
        n_aligned_variants=46,
        n_ambiguous_variants=2,
        lead_signal_coverage=0.40,
        selection_filter_status="SIGNIFICANT_ONLY_QTL",
        pagination_complete=False,
    )
    assert cert.regional_completeness == COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE
    assert cert.is_identifiable is False
    assert "INCOMPLETE_API_PAGINATION" in cert.issues

    dis = classify_mr_coloc_disagreement(
        mr_p=0.50063,
        mr_beta=0.0210,
        pp_h3=0.0002,
        pp_h4=0.005,
        completeness=cert,
    )
    assert dis.relationship == MRColocRelationship.COVERAGE_LIMITED

    # End-to-end analyze_colocalization flags PDE4C as coverage-limited & unidentifiable
    pde4c = ColocLocusInput(
        locus_id="PDE4C_SPARSE",
        variant_ids=tuple(f"rs{i}" for i in range(46)),
        log_bf_trait1=np.zeros(46, dtype=np.float64),
        log_bf_trait2=np.zeros(46, dtype=np.float64),
        n_reference_variants=2500,
        n_gwas_variants=2400,
        n_qtl_variants=48,
        mr_p=0.50063,
    )
    res = analyze_colocalization(pde4c, model="abf")
    assert res.completeness_certificate.regional_completeness == COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE
    assert res.mr_coloc_disagreement.relationship == MRColocRelationship.COVERAGE_LIMITED
    assert res.evidence_ceiling.promotion_allowed is False


def test_e103_23_missing_validation_blocks_promotion() -> None:
    base = _make_shared_locus(n_variants=150, peak_log_bf=25.0)
    # With all required checks PASS -> promotion allowed
    passing_locus = ColocLocusInput(
        locus_id=base.locus_id,
        variant_ids=base.variant_ids,
        log_bf_trait1=base.log_bf_trait1,
        log_bf_trait2=base.log_bf_trait2,
        n_reference_variants=150,
        n_gwas_variants=150,
        n_qtl_variants=150,
        mr_p=1e-12,
        required_validation_checks={"ld_audit": "PASS", "harmonization": "PASS"},
    )
    res_pass = analyze_colocalization(passing_locus, model="abf")
    assert res_pass.evidence_ceiling.promotion_allowed is True

    # With MISSING / NOT_RUN / UNDERPOWERED required check -> strictly blocked (fail-closed)
    for bad_state in ("MISSING", "NOT_RUN", "UNDERPOWERED", "INVALID", "FAIL"):
        blocked_locus = ColocLocusInput(
            locus_id=base.locus_id,
            variant_ids=base.variant_ids,
            log_bf_trait1=base.log_bf_trait1,
            log_bf_trait2=base.log_bf_trait2,
            n_reference_variants=150,
            n_gwas_variants=150,
            n_qtl_variants=150,
            mr_p=1e-12,
            required_validation_checks={"ld_audit": "PASS", "replication_check": bad_state},
        )
        res_blocked = analyze_colocalization(blocked_locus, model="abf")
        assert res_blocked.evidence_ceiling.promotion_allowed is False
        assert any(f"VALIDATION_GATE:replication_check:{bad_state}" in b for b in res_blocked.evidence_ceiling.blocking_reasons)


def test_e103_24_clinical_annotation_never_changes_statistical_evidence() -> None:
    base = _make_shared_locus(n_variants=150, peak_log_bf=25.0)
    annotated = ColocLocusInput(
        locus_id=base.locus_id,
        variant_ids=base.variant_ids,
        log_bf_trait1=base.log_bf_trait1,
        log_bf_trait2=base.log_bf_trait2,
        n_reference_variants=150,
        n_gwas_variants=150,
        n_qtl_variants=150,
        mr_p=base.mr_p,
        mr_beta=base.mr_beta,
        clinical_annotation={
            "drug_name": "Approved_Therapeutic_X",
            "clinical_trial_phase": 4,
            "override_promotion": True,
        },
    )
    r1 = analyze_colocalization(base, model="abf")
    r2 = analyze_colocalization(annotated, model="abf")

    assert math.isclose(r1.posterior_decomposition.pp_h4.unwrap(), r2.posterior_decomposition.pp_h4.unwrap(), rel_tol=0.0, abs_tol=0.0)
    assert math.isclose(r1.posterior_decomposition.pp_h3.unwrap(), r2.posterior_decomposition.pp_h3.unwrap(), rel_tol=0.0, abs_tol=0.0)
    assert r1.mr_coloc_disagreement.relationship == r2.mr_coloc_disagreement.relationship
    assert r1.evidence_ceiling.to_dict() == r2.evidence_ceiling.to_dict()
    assert r2.evidence_ceiling.bar_increment == 0
    assert r2.evidence_ceiling.clinical_efficacy_implied is False
    assert r2.evidence_ceiling.clinical_annotation_isolated is True


# ---------------------------------------------------------------------------
# COLOC-04, COLOC-07, COLOC-08
# ---------------------------------------------------------------------------


def test_coloc04_multi_signal_export_preserves_rejected_and_unidentifiable_pairs() -> None:
    p_shared = build_signal_pair_evidence(
        exposure_signal_id="eQTL_CS1",
        outcome_signal_id="GWAS_CS1",
        credible_set_overlap=0.85,
        exposure_purity=0.92,
        outcome_purity=0.90,
        shared_posterior=0.88,
        distinct_posterior=0.06,
        variant_coverage=0.95,
        prior_stability="STABLE_PASS",
    )
    p_rejected = build_signal_pair_evidence(
        exposure_signal_id="eQTL_CS2",
        outcome_signal_id="GWAS_CS1",
        credible_set_overlap=0.10,
        exposure_purity=0.25,  # Low purity -> REJECTED_LOW_PURITY
        outcome_purity=0.90,
        shared_posterior=0.12,
        distinct_posterior=0.80,
        variant_coverage=0.95,
    )
    p_unident = build_signal_pair_evidence(
        exposure_signal_id="eQTL_CS3",
        outcome_signal_id="GWAS_CS2",
        credible_set_overlap=0.0,
        exposure_purity=0.80,
        outcome_purity=0.85,
        shared_posterior=None,
        distinct_posterior=None,
        variant_coverage=0.20,  # Low coverage -> UNIDENTIFIABLE_COVERAGE
    )

    exp = export_multi_signal_evidence("IL1RL1_LOCUS", [p_shared, p_rejected, p_unident])
    assert exp.n_total_pairs == 3
    assert exp.n_identifiable_pairs == 1
    assert exp.n_rejected_or_unidentifiable_pairs == 2
    assert len(exp.signal_pairs) == 3
    assert exp.signal_pairs[1].identification_status == SignalIdentificationStatus.REJECTED_LOW_PURITY
    assert exp.signal_pairs[2].identification_status == SignalIdentificationStatus.UNIDENTIFIABLE_COVERAGE


def test_coloc07_prior_robustness_surface_and_tipping_points() -> None:
    # Borderline shared signal that flips across p12 in (1e-6, 1e-5, 1e-4)
    lbf1 = np.array([12.0, -0.5, -0.5, -0.5, -0.5], dtype=np.float64)
    lbf2 = np.array([12.0, -0.5, -0.5, -0.5, -0.5], dtype=np.float64)
    grid = PriorGridSpec(
        p1_values=(1e-4,),
        p2_values=(1e-4,),
        p12_values=(1e-8, 1e-6, 1e-5, 1e-4),
        decision_threshold=0.75,
    )
    surf = compute_prior_robustness_surface(lbf1, lbf2, grid=grid, variant_ids=["rs1", "rs2", "rs3", "rs4", "rs5"])
    assert surf.is_diagnostic_only is True
    assert surf.n_eligible_models == 4
    assert surf.n_failed_models == 0
    assert surf.n_unique_variant_universes == 1
    assert surf.pp_h4_min is not None and surf.pp_h4_max is not None and surf.pp_h4_median is not None
    assert surf.pp_h4_min <= surf.pp_h4_median <= surf.pp_h4_max
    assert surf.decision_stability in {"STABLE_PASS", "STABLE_FAIL", "PRIOR_SENSITIVE"}


def test_coloc08_molecular_phenotype_hierarchy_keeps_unverified_junction_at_junction_level() -> None:
    # IL1RL1 lung splice junction without verified isoform attribution
    junction_unverified = MolecularPhenotypeNode(
        node_id="IL1RL1_JUNC_1",
        level=MolecularPhenotypeLevel.JUNCTION,
        gene_id="ENSG00000115602",
        gene_symbol="IL1RL1",
        exon_or_junction_id="chr2:102311500:102314000:clu_1234",
        quantification_method="LeafCutter",
        isoform_attribution_verified=False,
    )
    attr_unverified = resolve_molecular_phenotype_attribution(junction_unverified)
    assert attr_unverified.attributed_level == MolecularPhenotypeLevel.JUNCTION
    assert attr_unverified.status == "JUNCTION_LEVEL_ONLY"
    assert attr_unverified.gene_level_promotion_allowed is False
    assert attr_unverified.protein_level_promotion_allowed is False

    # Same junction with verified isoform attribution -> Transcript level (still not Protein)
    junction_verified = MolecularPhenotypeNode(
        node_id="IL1RL1_JUNC_1",
        level=MolecularPhenotypeLevel.JUNCTION,
        gene_id="ENSG00000115602",
        gene_symbol="IL1RL1",
        transcript_id="ENST00000233954",
        exon_or_junction_id="chr2:102311500:102314000:clu_1234",
        quantification_method="LeafCutter+LongRead",
        isoform_attribution_verified=True,
    )
    attr_verified = resolve_molecular_phenotype_attribution(junction_verified)
    assert attr_verified.attributed_level == MolecularPhenotypeLevel.TRANSCRIPT
    assert attr_verified.status == "ISOFORM_VERIFIED"
    assert attr_verified.protein_level_promotion_allowed is False


# ---------------------------------------------------------------------------
# Section 14.2 CLI subcommands
# ---------------------------------------------------------------------------


def test_cli_v3_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. audit-coverage (complete -> exit 0; sparse PDE4C -> exit 1)
    good_cov = tmp_path / "good_locus.json"
    lbf1 = [25.0] + [-0.5] * 119
    lbf2 = [25.0] + [-0.5] * 119
    good_cov.write_text(
        json.dumps(
            {
                "locus_id": "LOCUS_GOOD",
                "log_bf_trait1": lbf1,
                "log_bf_trait2": lbf2,
                "n_reference_variants": 120,
                "n_gwas_variants": 120,
                "n_qtl_variants": 120,
                "n_shared_variants": 120,
                "n_aligned_variants": 120,
                "mr_p": 1e-10,
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["audit-coverage", str(good_cov)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["certificate"]["regional_completeness"] == "COMPLETE"

    sparse_cov = tmp_path / "pde4c_sparse.json"
    sparse_cov.write_text(
        json.dumps(
            {
                "locus_id": "PDE4C",
                "n_reference_variants": 2500,
                "n_gwas_variants": 2400,
                "n_qtl_variants": 48,
                "n_shared_variants": 48,
                "n_aligned_variants": 46,
                "pagination_complete": False,
            }
        ),
        encoding="utf-8",
    )
    rc_sparse = cli_main(["audit-coverage", str(sparse_cov)])
    assert rc_sparse == 1
    out_sparse = json.loads(capsys.readouterr().out)
    assert out_sparse["certificate"]["regional_completeness"] == COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE

    # 2. audit-shared-signals
    rc_shared = cli_main(["audit-shared-signals", str(good_cov)])
    assert rc_shared == 0
    out_shared = json.loads(capsys.readouterr().out)
    assert out_shared["schema_version"] == "ENTER-SIS-2.0"
    assert out_shared["evidence_ceiling"]["bar_increment"] == 0

    # 3. compare-priors
    rc_priors = cli_main(["compare-priors", str(good_cov)])
    assert rc_priors == 0
    out_priors = json.loads(capsys.readouterr().out)
    assert out_priors["n_records"] == 1
    assert out_priors["results"][0]["prior_robustness_surface"]["n_eligible_models"] > 0

    # 4. audit-disagreement
    dis_file = tmp_path / "disagreements.json"
    dis_file.write_text(
        json.dumps(
            [
                {"locus_id": "IL1RL1_CD4", "mr_p": 3.61e-12, "pp_h3": 0.998, "pp_h4": 0.000254, "n_aligned_variants": 2000},
                {"locus_id": "CYSLTR1", "mr_p": 0.00579, "pp_h3": 0.0324, "pp_h4": 0.0339, "n_aligned_variants": 2000},
                {"locus_id": "PDE4C", "mr_p": 0.50063, "pp_h3": 0.0002, "pp_h4": 0.005, "n_aligned_variants": 46},
            ]
        ),
        encoding="utf-8",
    )
    rc_dis = cli_main(["audit-disagreement", str(dis_file)])
    assert rc_dis == 0
    out_dis = json.loads(capsys.readouterr().out)
    assert out_dis["n_records"] == 3
    assert out_dis["relationship_counts"]["distinct"] == 1
    assert out_dis["relationship_counts"]["insufficient_joint"] == 1
    assert out_dis["relationship_counts"]["coverage_limited"] == 1
