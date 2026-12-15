"""Comprehensive v2.0.0 upgrade verification suite covering Plan Sections 3-23."""

from __future__ import annotations

import json
import math

import numpy as np

import enter_coloc
from enter_coloc.ancestry.models import (
    AncestryPoolingStatus,
    AncestryStratumEvidence,
    evaluate_credible_set_coverage,
)
from enter_coloc.benchmarks.runner import BenchmarkProfile, compute_calibration_metrics
from enter_coloc.compute.backend import (
    NumpyFP64Backend,
    threshold_aware_recompute,
)
from enter_coloc.compute.memory import plan_execution_chunks
from enter_coloc.governance.ast_guard import lint_source_text
from enter_coloc.governance.claims import (
    MATHEMATICAL_CLAIMS_REGISTER,
    ClaimStatus,
    validate_mathematical_claims,
)
from enter_coloc.ld.validation import validate_ld_matrix
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.power.seesaw import (
    compute_posterior_support,
    compute_seesaw_diagnostic,
    effective_sample_size_case_control,
    evaluate_seesaw_plugin_vs_expectation,
)
from enter_coloc.stage2_multiomics.lattice import (
    LatticeConfig,
    LatticeMode,
    compute_exact_partition_posteriors,
    exact_2k_subset_lattice,
)
from enter_coloc.stage5_consensus.gates import (
    adjudicate_tier2_effector,
    evaluate_coloc_gate,
    exact_binomial_upper_bound,
    verify_all_gate_policies,
)
from enter_coloc.stage5_consensus.methods import run_six_method_concordance
from enter_coloc.stage5_consensus.r_bridge import BackendKind
from enter_coloc.stage5_consensus.sensitivity import WindowPriorSensitivityGrid
from enter_coloc.types.dependence import DependenceStatus, TraitDependence
from enter_coloc.types.evidence import (
    BAR_INCREMENT,
    AnalysisQuality,
    ClinicalEvidence,
    ColocConfiguration,
    DecisionState,
    EffectorInterpretation,
    EffectorStatus,
    GeneticEvidence,
    MultiAxisEvidence,
    are_evidence_incomparable,
    is_evidence_leq,
)
from enter_coloc.types.lifted import Lifted, MissingReason, ObservationState
from enter_coloc.types.locus import HarmonizedLocus, InputProvenance, VariantKey


def test_version_and_bar_increment_lock() -> None:
    assert enter_coloc.__version__ == "2.1.0"
    assert BAR_INCREMENT == 0


def test_lifted_observation_states_and_lossless_json_roundtrip() -> None:
    obs = Lifted.observed(0.875)
    miss = Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP, sheet_ref="Oai290-A", detail="low N")
    nr = Lifted.not_run(MissingReason.SENSITIVITY_GRID_DISABLED, detail="optional module skipped")

    assert obs.state == ObservationState.OBSERVED
    assert miss.state == ObservationState.MISSING
    assert nr.state == ObservationState.NOT_RUN
    assert miss.is_missing and nr.is_missing
    assert miss != 0.0 and nr != 0.0

    for item in (obs, miss, nr):
        restored = Lifted.from_dict(json.loads(json.dumps(item.to_dict())))
        assert restored.state == item.state
        assert restored.is_observed == item.is_observed
        if item.is_observed:
            assert restored.unwrap() == item.unwrap()


def test_multi_axis_evidence_partial_order_and_incomparability() -> None:
    assert is_evidence_leq(GeneticEvidence.ASSOCIATION, GeneticEvidence.FINEMAPPED)
    assert is_evidence_leq(GeneticEvidence.ASSOCIATION, GeneticEvidence.COLOCALIZED)
    assert is_evidence_leq(GeneticEvidence.FINEMAPPED, GeneticEvidence.FINEMAPPED_COLOCALIZED)
    assert is_evidence_leq(GeneticEvidence.COLOCALIZED, GeneticEvidence.FINEMAPPED_COLOCALIZED)
    assert are_evidence_incomparable(GeneticEvidence.FINEMAPPED, GeneticEvidence.COLOCALIZED)

    ma = MultiAxisEvidence(
        configuration=ColocConfiguration.SHARED_SIGNAL,
        genetic_evidence=GeneticEvidence.FINEMAPPED_COLOCALIZED,
        analysis_quality=AnalysisQuality.VALID,
        effector_status=EffectorInterpretation.SINGLE_SUPPORTED_CANDIDATE,
        clinical_evidence=ClinicalEvidence.NO_CLINICAL_INFERENCE,
    )
    assert ma.bar_increment == 0
    assert ma.to_dict()["clinical_evidence"] == "no_clinical_inference"


def test_seesaw_and_posterior_support_strict_separation() -> None:
    ps = compute_posterior_support(Lifted.observed(0.10), Lifted.observed(0.85))
    assert ps.is_frequentist_power is False
    assert math.isclose(float(ps.posterior_both_traits_active.unwrap()), 0.95, rel_tol=1e-9)
    assert math.isclose(float(ps.conditional_shared_posterior.unwrap()), 0.85 / 0.95, rel_tol=1e-9)

    ps_miss = compute_posterior_support(
        Lifted.missing(MissingReason.MISSING_SNP), Lifted.observed(0.5)
    )
    assert ps_miss.posterior_both_traits_active.is_missing
    assert ps_miss.conditional_shared_posterior.is_missing

    assert math.isclose(effective_sample_size_case_control(1000, 1000), 2000.0)
    diag = compute_seesaw_diagnostic(n_trait1=100000, r2_trait1=0.001, n_trait2=200, r2_trait2=0.02)
    assert diag.bottleneck == "trait2"
    assert diag.underpowered_warning is True

    mc = evaluate_seesaw_plugin_vs_expectation(
        n1=50000, n2=5000, r2_1=0.001, r2_2=0.01, n_mc=20, seed=42
    )
    assert "pp_h4_deterministic_plugin" in mc and "pp_h4_mc_expectation" in mc


def test_exact_multi_trait_lattice_and_partition_posteriors() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 0.4, size=(3, 30))
    z[:, 4] = [6.0, 5.5, 5.0]
    res = exact_2k_subset_lattice(z, config=LatticeConfig(mode=LatticeMode.ACTIVE_SUBSET_EXACT))
    assert res.exact_enumeration is True
    assert res.pp_shared.is_observed and float(res.pp_shared.unwrap()) > 0.5

    part = compute_exact_partition_posteriors(z ** 2 * 0.4, max_k=4)
    assert math.isclose(sum(part.values()), 1.0, rel_tol=1e-9)


def test_ld_validation_and_repair_bounds() -> None:
    good = np.array([[1.0, 0.5], [0.5, 1.0]])
    repaired, rep = validate_ld_matrix(good, expected_n_variants=2)
    assert rep.psd_before_repair is True
    assert rep.symmetric is True
    assert repaired.shape == (2, 2)

    bad_non_psd = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    _, rep_bad = validate_ld_matrix(bad_non_psd, expected_n_variants=3)
    assert rep_bad.psd_before_repair is False


def test_ancestry_credible_set_coverage_and_stratum_evidence() -> None:
    cov = evaluate_credible_set_coverage([[0, 1], [3, 4], [5]], [1, 4, 9], target_coverage=0.9)
    assert math.isclose(cov["empirical_coverage"], 2.0 / 3.0, rel_tol=1e-9)
    assert cov["n_loci"] == 3
    stratum = AncestryStratumEvidence(
        ancestry="AFR",
        n_variants=50,
        sample_size=25000,
        ld_provenance=None,
        ld_quality_passed=True,
        pp_shared=Lifted.observed(0.88),
        credible_set_95=(1, 2),
        missing_fraction=0.02,
        effect_scale="beta_se",
        eligible_for_pooling=True,
    )
    assert stratum.ancestry == "AFR"
    assert AncestryPoolingStatus.POOLED_EVIDENCE_SUPPORTED.value


def test_compute_backend_threshold_recompute_and_memory_planner() -> None:
    be = NumpyFP64Backend()
    assert be.name == "numpy_cpu_fp64"
    rec = threshold_aware_recompute(
        0.795,
        initial_backend="torch_fp32",
        threshold=0.80,
        numerical_uncertainty_band=0.02,
        fp64_reference_fn=lambda: 0.804,
    )
    assert rec.recomputed_fp64 is True
    assert math.isclose(rec.final_posterior, 0.804, rel_tol=1e-12)

    plan = plan_execution_chunks(
        n_loci=200, n_snps_per_locus=500, n_traits=2, memory_budget_mb=16.0
    )
    assert plan.recommended_batch_size >= 1
    assert plan.n_chunks >= 1


def test_honest_backend_provenance_and_physical_window_sensitivity() -> None:
    rng = np.random.default_rng(11)
    n = 40
    z1 = rng.normal(0.0, 0.8, size=n)
    z2 = rng.normal(0.0, 0.8, size=n)
    z1[10] = 6.5
    z2[10] = 6.2
    ld = np.eye(n)
    audit = run_six_method_concordance(z1, z2, ld)
    for vote in audit.votes:
        assert isinstance(vote.backend_provenance.backend_kind, BackendKind)
        assert bool(vote.honest_label)

    pos_bp = np.arange(1_000_000, 1_000_000 + n * 25_000, 25_000)
    grid = WindowPriorSensitivityGrid().evaluate(z1, z2, positions_bp=pos_bp.tolist())
    assert len(grid.cells) >= 9
    assert grid.pp_h4_max >= grid.pp_h4_min


def test_formal_gates_clopper_pearson_and_tier2_fail_closed() -> None:
    all_pol = verify_all_gate_policies()
    assert all_pol["all_passed"] is True
    assert all_pol["bar_increment"] == 0
    assert len(all_pol["checks"]) >= 7

    assert exact_binomial_upper_bound(0, 30, alpha=0.05) < 0.12
    assert exact_binomial_upper_bound(0, 100, alpha=0.05) < 0.04

    gate_miss = evaluate_coloc_gate(Lifted.missing(MissingReason.MISSING_SNP), threshold=0.80)
    assert gate_miss.state == DecisionState.UNRESOLVED

    t2 = adjudicate_tier2_effector(
        gene_coloc_pph4={"GENE1": 0.92, "GENE2": 0.05},
        gene_heidi_p={"GENE1": 0.01, "GENE2": 0.80},
        all_regional_genes_tested=True,
    )
    assert t2.status != EffectorStatus.TIER2_EFFECTOR_RESOLVED


def test_ast_guard_ec005_ec006_and_mathematical_claims_register() -> None:
    bad_ec005 = "x = val.unwrap() if val.is_observed else 0.0\n"
    v5 = lint_source_text(bad_ec005, file_path="bad_ec005.py")
    assert any(v.code == "EC005" for v in v5)

    bad_ec006 = "def f():\n    return 1.0, 0.0, 0.0, 0.0, 0.0\n"
    v6 = lint_source_text(bad_ec006, file_path="bad_ec006.py")
    assert any(v.code == "EC006" for v in v6)

    assert len(MATHEMATICAL_CLAIMS_REGISTER) >= 5
    assert all(isinstance(c.lifecycle_status, ClaimStatus) for c in MATHEMATICAL_CLAIMS_REGISTER)
    report = validate_mathematical_claims()
    assert report["passed"] is True


def test_calibration_metrics_and_benchmark_profiles() -> None:
    probs = [0.95, 0.90, 0.10, 0.05]
    labels = [1, 1, 0, 0]
    cal = compute_calibration_metrics(probs, labels, n_bins=5)
    assert 0.0 <= cal["brier_score"] < 0.02
    assert 0.0 <= cal["ece"] < 0.15
    assert BenchmarkProfile.SMOKE.value == "smoke"
    assert BenchmarkProfile.PUBLICATION.value == "publication"


def test_harmonized_locus_and_trait_dependence_in_pipeline() -> None:
    rng = np.random.default_rng(99)
    n = 30
    z1 = rng.normal(0.0, 0.7, size=n)
    z2 = rng.normal(0.0, 0.7, size=n)
    z1[5] = 6.5
    z2[5] = 6.0
    ld = np.eye(n)
    hl = HarmonizedLocus(
        locus_id="LOCUS_V200",
        genome_build="GRCh38",
        variant_keys=tuple(
            VariantKey(
                genome_build="GRCh38",
                chromosome="1",
                position=1_000_000 + i * 1000,
                reference="A",
                alternate="G",
                rsid=f"rs{i}",
            )
            for i in range(n)
        ),
        trait_names=("trait1", "trait2"),
        z_scores=np.vstack([z1, z2]),
        observed_mask=np.ones((2, n), dtype=bool),
        ld_matrix=ld,
        n_input_variants=n,
        provenance=InputProvenance(
            analysis_mode="production",
            trait_dependence=TraitDependence(
                overlap_status=DependenceStatus.INDEPENDENCE_JUSTIFIED, verified=True
            ),
        ),
    )
    pipe = EnterColocPipeline()
    rep = pipe.run_harmonized_locus(hl)
    assert rep.locus_id == "LOCUS_V200"
    assert rep.multi_axis_evidence is not None
    assert rep.posterior_support is not None
    assert rep.trait_dependence is not None
    assert rep.trait_dependence.overlap_status == DependenceStatus.INDEPENDENCE_JUSTIFIED
