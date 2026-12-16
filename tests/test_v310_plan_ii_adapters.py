"""Plan I (CO-1..CO-5) & Plan II (CO-6..CO-12) tests for enter-coloc v3.1.0."""

from __future__ import annotations

from pathlib import Path

import pytest

import enter_coloc
from enter_coloc._compat import MIN_ENTER_CORE_VERSION
from enter_coloc.adapters_v31 import (
    MethodExecutionRecord,
    SignalIdentity,
    SignalTrackStatus,
    audit_consensus_independence,
    coloc_abf_arrays,
    coloc_replication_gate,
    map_coloc_reason_to_core,
    map_core_reason_to_coloc,
    track_signal_identity,
)


def test_co1_co6_coloc_abf_arrays_validation_and_missingness() -> None:
    # Production VALIDATED mode requires snp_ids + alleles
    with pytest.raises(ValueError, match="CO-6"):
        coloc_abf_arrays([0.5, 0.0], [0.05, 0.05], [0.4, 0.0], [0.05, 0.05])

    res = coloc_abf_arrays(
        [0.5, 0.0, 0.0, 0.0],
        [0.05] * 4,
        [0.45, 0.0, 0.0, 0.0],
        [0.05] * 4,
        snp_ids=["rs0", "rs1", "rs2", "rs3"],
        a1=["A"] * 4,
        a2=["G"] * 4,
        mode="VALIDATED",
    )
    assert res.missing_reason is None
    assert res.pp_h4 is not None and res.pp_h4 > 0.99
    assert res.pp_34 is not None and res.rho_4_given_34 is not None

    # Insufficient overlap returns typed missing reason, not silent NaN
    low = coloc_abf_arrays([0.5], [0.05], [0.4], [0.05], mode="PREALIGNED_SYNTHETIC_FIXTURE")
    assert low.pp_h4 is None
    assert low.missing_reason == "insufficient_shared_snps"
    assert low.core_missing_reason == "OVERLAP.NONE"


def test_co2_pph4_never_increments_replication() -> None:
    g = coloc_replication_gate(pp_h4=0.98, n_replicated_cohorts=1)
    assert g.coloc_supported is True
    assert g.n_replicated_cohorts == 1
    assert g.pph4_contributed_to_replication is False


def test_co4_missing_reason_roundtrip() -> None:
    for r in ("insufficient_shared_snps", "palindromic_ambiguous", "source_unavailable"):
        core_r = map_coloc_reason_to_core(r)
        assert map_core_reason_to_coloc(core_r) == r


def test_co10_co12_signal_identity_and_consensus_independence() -> None:
    s_prev = SignalIdentity("loc1", frozenset({"rs1", "rs2"}), "IL1RL1", "1000G_EUR", "susie")
    s_same = SignalIdentity("loc1", frozenset({"rs2", "rs1"}), "IL1RL1", "1000G_EUR", "susie")
    assert s_prev.digest == s_same.digest
    assert track_signal_identity(s_prev, [s_same]) == SignalTrackStatus.MATCHED

    audit = audit_consensus_independence([
        MethodExecutionRecord("coloc_abf", "wakefield", "impl_a", "dom1", True),
        MethodExecutionRecord("hyprcoloc", "wakefield", "impl_b", "dom1", True),
        MethodExecutionRecord("susie_coloc", "finemap", "impl_c", "dom1", True),
    ])
    assert audit.n_executed_methods == 3
    assert audit.n_distinct_model_families == 2
    assert audit.n_shared_input_domains == 1
    assert audit.equals_independent_replications is False


def test_co3_co5_metadata_and_compat_v310() -> None:
    root = Path(__file__).resolve().parents[1]
    assert enter_coloc.__version__ == "3.1.0"
    assert MIN_ENTER_CORE_VERSION == "2.1.0"
    assert (root / "compatibility.toml").exists()
    assert (root / "CHANGELOG.md").exists()
    assert (root / ".github" / "workflows" / "ci.yml").exists()
    assert "3.1.0" in (root / "README.md").read_text(encoding="utf-8")
    assert "3.1.0" in (root / "CITATION.cff").read_text(encoding="utf-8")
