"""Tests for enter-coloc v1.1.0 upgrades and enter-core>=0.6.0 wiring."""

from __future__ import annotations

import math
import numpy as np

import enter_coloc
from enter_coloc._compat import (
    HAS_ENTER_CORE,
    from_core_lifted,
    parse_lifted_float,
    stratify_anchor_multitrait_coloc,
    to_core_lifted,
)
from enter_coloc.pipeline import from_enter_twas_locus
from enter_coloc.stage4_kernel.tensor_kernel import (
    run_batched_tensor_kernel,
    run_batched_tensor_kernel_chunked,
)
from enter_coloc.stage5_consensus.gates import classify_xanc_finemap_tier
from enter_coloc.types.lifted import Lifted


def test_version_110() -> None:
    assert tuple(int(x) for x in enter_coloc.__version__.split(".")[:2]) >= (1, 1)


def test_lifted_roundtrip_and_missing_sentinel_parsing() -> None:
    obs = Lifted.observed(2.5)
    core_v = to_core_lifted(obs)
    back = from_core_lifted(core_v)
    assert back.is_observed
    assert math.isclose(back.unwrap(), 2.5)

    miss = parse_lifted_float("MissingSentinel('NO_OVERLAP_SNPS')")
    assert not miss.is_observed

    val = parse_lifted_float("1.75")
    assert val.is_observed and math.isclose(val.unwrap(), 1.75)


def test_classify_xanc_finemap_tiers() -> None:
    cyp = classify_xanc_finemap_tier(
        locus="12q14.1_CYP27B1", cs95_eur=5, cs95_xanc=1, max_pip=0.984, p_het=0.578
    )
    assert cyp.tier == "H2_FINEMAP_XANC" and cyp.certified

    slc = classify_xanc_finemap_tier(
        locus="20q13.12_SLC12A5", cs95_eur=4, cs95_xanc=1, max_pip=0.994, p_het=0.924, inverted_afr_ld=True
    )
    assert slc.tier == "H1_HELD_AFR_INVERTED_LD" and not slc.certified

    rapsn = classify_xanc_finemap_tier(
        locus="11p11.2_RAPSN", cs95_eur=1, cs95_xanc=1, max_pip=1.0, p_het=0.033
    )
    assert rapsn.tier == "H1_HET_NOMINAL" and not rapsn.certified

    mhc = classify_xanc_finemap_tier(
        locus="6p22.1_GABBR1_MHC", cs95_eur=24, cs95_xanc=24, max_pip=0.599, p_het=0.057, is_mhc=True, eps_op=0.661
    )
    assert mhc.tier == "H1_MHC_UNSHRUNK" and not mhc.certified


def test_from_enter_twas_locus_adapter() -> None:
    n = 25
    se = np.full(n, 0.05)
    b_scz = np.zeros(n)
    b_ldl = np.zeros(n)
    b_scz[5] = 0.42
    b_ldl[5] = 0.45
    ld_eur = np.array([[1.0, 0.9], [0.9, 1.0]])
    ld_afr = np.array([[1.0, 0.2], [0.2, 1.0]])
    res = from_enter_twas_locus(
        locus_id="3p21.1_CACNA1D",
        betas_by_trait={"SCZ": b_scz, "LDL": b_ldl},
        ses_by_trait={"SCZ": se, "LDL": se},
        anchor_trait="SCZ",
        ld_by_ancestry={"EUR": ld_eur, "AFR": ld_afr},
        snp_ids=["rs1", "rs2"],
        lead_pair=("rs1", "rs2"),
        eps_op=0.33,
    )
    assert res["coloc_stratified"]["tier"] == "H2_CERTIFIED_ANCHOR_TRAIT"
    assert res["ld_decoupling_audit"]["classification"] == "HIGH_AFR_DECOUPLING"
    assert isinstance(res["enter_core_wired"], bool)
    assert res["enter_core_wired"] == HAS_ENTER_CORE


def test_chunked_tensor_kernel_exact_parity() -> None:
    rng = np.random.default_rng(123)
    lbf = rng.normal(0.0, 1.5, size=(10, 2, 2, 12))
    full = run_batched_tensor_kernel(lbf)
    chunked = run_batched_tensor_kernel_chunked(lbf, chunk_size=4)
    assert np.allclose(full.pp_h4, chunked.pp_h4, atol=1e-10)
    assert np.allclose(full.pp_h3, chunked.pp_h3, atol=1e-10)
    assert chunked.parity_passed
