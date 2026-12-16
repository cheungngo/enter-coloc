"""Tests for enter-coloc v2.1.0 multi-locus adjudication, signal tracking, effector gating, and palindromic orientation."""

from __future__ import annotations

import enter_coloc
from enter_coloc.multilocus import (
    ColocBackendName,
    DensityClass,
    MolecularEvidenceKind,
    MultiWindowVerdict,
    SignalIdentity,
    SuSiEDiagnosticFlag,
    WindowColocObservation,
    adjudicate_molecular_effector,
    adjudicate_multi_window,
    audit_susie_fit,
    audit_variant_universe,
    orient_allele_sign_strict,
    track_signals_across_windows,
)
from enter_coloc.types.lifted import Lifted, MissingReason


def test_version_is_210() -> None:
    assert enter_coloc.__version__ == "3.0.0"


def test_anti_thinning_blocks_subsampled_locus_e097_06() -> None:
    sub = audit_variant_universe(
        n_reference_variants=5000,
        n_gwas_variants=4800,
        n_harmonized_variants=4746,
        n_subsampled_variants=4668,
        final_variant_ids=[f"rs{i}" for i in range(78)],
    )
    assert sub.density_class == DensityClass.SUBSAMPLED
    assert not sub.eligible_for_regional_certification

    dense = audit_variant_universe(
        n_reference_variants=5000,
        n_gwas_variants=4800,
        n_harmonized_variants=4746,
        n_subsampled_variants=0,
        final_variant_ids=[f"rs{i}" for i in range(4746)],
    )
    assert dense.density_class == DensityClass.DENSE_UNTHINNED
    assert dense.eligible_for_regional_certification


def test_cd40_localized_window_and_convergence_gate_e097_07_08_09() -> None:
    # E097-07: High H4 in 1 of 4 windows (CD40 pattern) -> LOCALIZED_SHARED_SIGNAL, NOT regional robust
    wins = [
        WindowColocObservation("±100kb", Lifted.observed(0.9837), Lifted.observed(0.8579), Lifted.observed(0.01), True, True, True),
        WindowColocObservation("±250kb", Lifted.observed(0.0939), Lifted.observed(0.02), Lifted.observed(0.85), True, True, True),
        WindowColocObservation("±500kb", Lifted.observed(0.0149), Lifted.observed(0.004), Lifted.observed(0.95), True, True, True),
        WindowColocObservation("±1Mb", Lifted.missing(MissingReason.NO_CREDIBLE_SET), Lifted.missing(MissingReason.NO_CREDIBLE_SET), Lifted.missing(MissingReason.NO_CREDIBLE_SET), True, True, False),
    ]
    adj = adjudicate_multi_window(wins)
    assert adj.verdict == MultiWindowVerdict.LOCALIZED_SHARED_SIGNAL
    assert adj.localized_signal_supported is True
    assert adj.regional_robustness_met is False
    assert adj.n_windows_with_credible_sets == 3

    # E097-08: No credible set -> MISS rather than 0.0
    no_cs = adjudicate_multi_window([
        WindowColocObservation("±250kb", Lifted.missing(MissingReason.NO_CREDIBLE_SET), Lifted.missing(MissingReason.NO_CREDIBLE_SET), Lifted.missing(MissingReason.NO_CREDIBLE_SET), True, True, False),
    ])
    assert no_cs.verdict == MultiWindowVerdict.NO_CREDIBLE_SET
    assert no_cs.max_promotable_h4.is_missing

    # E097-09: Non-converged high-H4 fit excluded from promotion
    non_conv = adjudicate_multi_window([
        WindowColocObservation("±250kb", Lifted.observed(0.99), Lifted.observed(0.95), Lifted.observed(0.01), False, True, True),
    ])
    assert non_conv.verdict == MultiWindowVerdict.NON_CONVERGED
    assert non_conv.max_promotable_h4.is_missing


def test_signal_tracking_and_susie_diagnostics() -> None:
    s1 = SignalIdentity.build(locus_id="20q13.12", trait="SCZ", window_label="±100kb", lead_variant="rs6065926", credible_set_variants=["rs6065926", "rs1883832"], variant_universe_digest="h1")
    s2 = SignalIdentity.build(locus_id="20q13.12", trait="SCZ", window_label="±250kb", lead_variant="rs6065926", credible_set_variants=["rs6065926", "rs1883832", "rs4239702"], variant_universe_digest="h2")
    rep = track_signals_across_windows([s1, s2])
    assert rep.consistent_signal_tracked
    assert rep.lead_persistence_fraction == 1.0
    assert rep.mean_pairwise_cs_jaccard > 0.6

    fit = audit_susie_fit(converged=True, iterations=50, max_L=10, credible_set_sizes=[1, 1, 1, 2, 3, 2, 4, 2, 1], estimated_s_rss=0.35)
    assert SuSiEDiagnosticFlag.L_SATURATION in fit.flags
    assert SuSiEDiagnosticFlag.EXCESS_SINGLETON_CS in fit.flags
    assert SuSiEDiagnosticFlag.LD_REFERENCE_MISMATCH in fit.flags
    assert not fit.passed_quality


def test_molecular_effector_and_palindromic_orientation_e097_10() -> None:
    # E097-10: Prediction weight without marginal SE -> DIRECTIONAL_ANNOTATION_ONLY
    pw = adjudicate_molecular_effector(
        "CD40",
        evidence_kind=MolecularEvidenceKind.PREDICTION_WEIGHT,
        has_marginal_se=False,
        regional_robustness_met=True,
        same_signal_verified=True,
        smr_p=Lifted.observed(1e-6),
        coloc_h4_trait1=Lifted.observed(0.95),
        coloc_h4_trait2=Lifted.observed(0.90),
        heidi_p_trait1=Lifted.observed(0.40),
        heidi_p_trait2=Lifted.observed(0.35),
    )
    assert not pw.eligible_for_abf_smr_heidi
    assert pw.verdict == "DIRECTIONAL_ANNOTATION_ONLY"

    # Dense marginal eQTL passing all hierarchical gates -> EFFECTOR_CANDIDATE
    eqtl = adjudicate_molecular_effector(
        "CD40",
        evidence_kind=MolecularEvidenceKind.MARGINAL_EQTL,
        has_marginal_se=True,
        regional_robustness_met=True,
        same_signal_verified=True,
        smr_p=Lifted.observed(1e-6),
        coloc_h4_trait1=Lifted.observed(0.95),
        coloc_h4_trait2=Lifted.observed(0.90),
        heidi_p_trait1=Lifted.observed(0.40),
        heidi_p_trait2=Lifted.observed(0.35),
    )
    assert eqtl.eligible_for_abf_smr_heidi
    assert eqtl.verdict == "EFFECTOR_CANDIDATE"

    # Strict palindromic allele-order swap: Ref A/T (EAF=0.20) vs GWAS T/A (EAF=0.80) -> -1.0
    sgn_swap = orient_allele_sign_strict("A", "T", "T", "A", ref_eaf=0.20, gwas_eaf=0.80)
    assert sgn_swap.unwrap() == -1.0
    # Ambiguous EAF near 0.50 -> missing (never +1.0 default)
    sgn_amb = orient_allele_sign_strict("A", "T", "T", "A", ref_eaf=0.49, gwas_eaf=0.51)
    assert sgn_amb.is_missing
    assert ColocBackendName.R_COLOC_SUSIE_REFERENCE.value == "R_COLOC_SUSIE_REFERENCE"
