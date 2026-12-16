"""Deterministic regression tests for enter-coloc v1.2.0 robustness upgrades.

Covers:
  1. Thinning-induced H4 -> H3 detection, Anti-Thinning Pre-Gate blocking H2 promotion,
     and kriging_rss LD-mismatch filter (logLR > 2 & |z| > 2).
  2. GLGC 2021 (POOLED_ALT_AF) & PGC3 (FCON/FCAS, IMPINFO) dense palindrome harmonization,
     PLINK1 .bed/.bim/.fam binary reader, and SHA-256 harmonization_audit.json.
  3. ZeroSimulationGuard rejection of parametric AR(1) inputs in production mode,
     AWAITING_EMPIRICAL_1000G_PLINK (⊥_MISS) when 1000G panels are unmounted,
     AST ZERO_SIMULATION_LOCK rule, explicit variant-pair LD, and empirical Cochran's Q_Het.
  4. Tier-1 Regional vs. Tier-2 Effector claim separation (preventing single-gene bias),
     4-window x 9-prior sensitivity grid, RColocVerifier provenance, and ResilientXQTLConnector
     HTTP 410/404 handling.
  5. Schema v2 (coloc_result_v2.json) conformance and enter-coloc audit-locus CLI emitting
     MASTER_summary.txt + SHA-256 cache_manifest.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from enter_coloc import (
    BAR_INCREMENT,
    AncestryLocus,
    DenseLocusHarmonizer,
    EffectorStatus,
    EnterColocPipeline,
    EvidenceTier,
    MissingReason,
    RColocVerifier,
    ReferenceVariant,
    RegionalVerdict,
    ResilientXQTLConnector,
    WindowPriorSensitivityGrid,
    ZeroSimulationGuardError,
    __version__,
    adjudicate_tier2_effector,
    assert_empirical_ld_matrix,
    assign_evidence_tier,
    check_locus_snp_density,
    classify_xanc_finemap_tier,
    compute_cochran_q_het,
    is_parametric_ar1_ld,
    read_plink1_bed_genotypes,
    schur_kriging_audit,
    validate_claims,
    validate_matched_pair_ld_across_ancestries,
)
from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.cli.main import main as cli_main
from enter_coloc.governance.ast_guard import lint_source_text
from enter_coloc.stage1_audit.kriging import LDPreAuditConfig


def _make_empirical_like_ld(p: int, seed: int = 42) -> np.ndarray:
    """Create a realistic non-Toeplitz empirical-style sample correlation matrix."""
    rng = np.random.default_rng(seed)
    n_samples = max(p * 4, 200)
    # Build block-structured haplotypes with non-uniform decay (not exact AR(1))
    latent = rng.standard_normal((n_samples, 6))
    loadings = rng.normal(0.0, 0.7, size=(p, 6))
    # Give adjacent SNPs local correlation with irregular jumps
    for i in range(1, p):
        loadings[i] = 0.65 * loadings[i - 1] + 0.35 * loadings[i]
    X = latent @ loadings.T + rng.normal(0.0, 0.45, size=(n_samples, p))
    R = np.corrcoef(X, rowvar=False)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def test_version_and_claims_register_v120() -> None:
    assert __version__ == "3.0.0"
    res = validate_claims()
    assert res["passed"] is True
    assert res["bar_increment"] == 0
    assert res["resolved_claims"] >= 18


def test_1_thinning_h4_to_h3_detection_and_anti_thinning_pre_gate() -> None:
    """(1) Thinning-induced H4->H3 detection & Anti-Thinning Pre-Gate blocking H2 promotion."""
    # 78 SNPs over 1 Mb (< 150 SNPs/Mb floor and < 50% of 1000G EUR 500 SNPs)
    thinned_audit = check_locus_snp_density(78, window_mb=1.0, ref_1000g_eur_n_snps=500)
    assert thinned_audit.thinning_flag is True
    assert thinned_audit.warning_code == "THINNED_DENSITY_WARNING"
    assert thinned_audit.passed is False

    # Even if coloc_passed=True and finemap_passed=True, thinning_warning blocks H2 promotion
    tier_blocked = assign_evidence_tier(
        association_passed=True,
        coloc_passed=True,
        finemap_passed=True,
        negative_control_passed=True,
        ld_audit_passed=True,
        thinning_warning=True,
    )
    assert tier_blocked == EvidenceTier.H1

    # Dense locus with two distinct causal signals in moderate LD -> H3 >= 0.80 -> H3_DISTINCT_SIGNALS_IN_LD
    p = 200
    R_dense = _make_empirical_like_ld(p, seed=97)
    idx1, idx2 = 55, 145
    z1 = 9.0 * R_dense[:, idx1]
    z2 = 8.5 * R_dense[:, idx2]
    positions = [49_000_000 + i * 5_000 for i in range(p)]

    grid = WindowPriorSensitivityGrid()
    sens = grid.evaluate(z1, z2, positions_bp=positions)
    assert len(sens.cells) == 36  # 4 windows x 9 priors
    assert sens.max_pp_h3_p12_1e5 >= 0.80
    assert sens.h3_distinct_signals_flagged is True
    assert sens.sensitivity_passed is False

    tier_h3 = assign_evidence_tier(
        association_passed=True,
        coloc_passed=True,
        finemap_passed=True,
        negative_control_passed=True,
        ld_audit_passed=True,
        pp_h3=sens.max_pp_h3_p12_1e5,
    )
    assert tier_h3 == EvidenceTier.H3_DISTINCT_SIGNALS_IN_LD

    # kriging_rss LD-mismatch filter (logLR > 2 & |z| > 2)
    z_corrupt = 7.5 * R_dense[:, 100].copy()
    z_corrupt[100] = -8.0  # stark LD mismatch at lead SNP
    aud = schur_kriging_audit(
        z_corrupt,
        R_dense,
        config=LDPreAuditConfig(enable_kriging_rss_filter=True, swap_z_threshold=99.0, kriging_z_threshold=99.0),
    )
    assert 100 in aud.kriging_loglr_mismatch_indices
    assert aud.lifted_z[100].is_missing
    assert aud.lifted_z[100].reason == MissingReason.KRIGING_LOGR_MISMATCH


def test_2_glgc_pooled_alt_af_pgc3_palindrome_harmonization_and_plink1_bed(tmp_path: Path) -> None:
    """(2) GLGC POOLED_ALT_AF & PGC3 FCON/FCAS palindrome harmonization + PLINK1 .bed reader."""
    ref = [
        ReferenceVariant("rs_pal_ok", "3", 49100000, "A", "T", ref_eaf=0.20),
        ReferenceVariant("rs_pal_ambig", "3", 49100500, "C", "G", ref_eaf=0.48),
        ReferenceVariant("rs_pal_flip", "3", 49101000, "A", "T", ref_eaf=0.22),
        ReferenceVariant("rs_nonpal_flip", "3", 49101500, "G", "A", ref_eaf=0.30),
        ReferenceVariant("rs_low_maf", "3", 49102000, "C", "T", ref_eaf=0.005),
    ]
    glgc_rows = [
        {"RSID": "rs_pal_ok", "CHROM": "3", "POS_b37": "49100000", "ALT": "A", "REF": "T", "EFFECT_SIZE": "0.12", "SE": "0.02", "POOLED_ALT_AF": "0.21", "INFO": "0.95"},
        {"RSID": "rs_pal_ambig", "CHROM": "3", "POS_b37": "49100500", "ALT": "C", "REF": "G", "EFFECT_SIZE": "0.10", "SE": "0.02", "POOLED_ALT_AF": "0.49", "INFO": "0.95"},
        {"RSID": "rs_pal_flip", "CHROM": "3", "POS_b37": "49101000", "ALT": "T", "REF": "A", "EFFECT_SIZE": "0.15", "SE": "0.03", "POOLED_ALT_AF": "0.78", "INFO": "0.92"},
        {"RSID": "rs_nonpal_flip", "CHROM": "3", "POS_b37": "49101500", "ALT": "A", "REF": "G", "EFFECT_SIZE": "0.20", "SE": "0.04", "POOLED_ALT_AF": "0.69", "INFO": "0.98"},
        {"RSID": "rs_low_maf", "CHROM": "3", "POS_b37": "49102000", "ALT": "C", "REF": "T", "EFFECT_SIZE": "0.08", "SE": "0.02", "POOLED_ALT_AF": "0.004", "INFO": "0.99"},
    ]
    audit_path = tmp_path / "harmonization_audit.json"
    harm = DenseLocusHarmonizer().harmonize_rows(glgc_rows, ref, audit_json_path=audit_path)
    assert harm.schema_detected == "GLGC_2021"
    assert harm.n_retained == 3
    assert harm.n_flipped == 2
    assert harm.dropped_by_reason["palindrome_ambiguous_maf"] == 1
    assert harm.dropped_by_reason["low_maf"] == 1
    assert audit_path.exists()
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(audit_doc["table_sha256"]) == 64

    # PGC3 FCON/FCAS + IMPINFO support (palindromic SNP retained via FCON/FCAS)
    pgc3_rows = [
        {"SNP": "rs_pal_ok", "CHR": "3", "BP": "49100000", "A1": "A", "A2": "T", "OR": "1.12", "SE": "0.02", "FCON": "0.20", "FCAS": "0.22", "IMPINFO": "0.91"},
        {"SNP": "rs_nonpal_flip", "CHR": "3", "BP": "49101500", "A1": "G", "A2": "A", "OR": "1.10", "SE": "0.02", "FCON": "0.31", "FCAS": "0.32", "IMPINFO": "0.65"},
    ]
    harm_pgc = DenseLocusHarmonizer().harmonize_rows(pgc3_rows, ref)
    assert harm_pgc.schema_detected == "PGC3"
    assert harm_pgc.n_retained == 1
    assert harm_pgc.dropped_by_reason["low_info"] == 1

    # Pure-Python PLINK1 .bed/.bim/.fam binary reader verification
    prefix = tmp_path / "panel_1000g"
    prefix.with_suffix(".bim").write_text("3 rs1 0 100 A G\n3 rs2 0 200 C T\n", encoding="utf-8")
    prefix.with_suffix(".fam").write_text("F1 I1 0 0 1 1\nF2 I2 0 0 2 1\nF3 I3 0 0 1 1\nF4 I4 0 0 2 1\n", encoding="utf-8")
    # 4 samples -> 1 byte per SNP. SNP1: codes [0, 2, 3, 1] => 0 + (2<<2) + (3<<4) + (1<<6) = 0+8+48+64 = 120
    # SNP2: codes [3, 3, 2, 0] => 3 + (3<<2) + (2<<4) + (0<<6) = 3+12+32+0 = 47
    prefix.with_suffix(".bed").write_bytes(bytes([0x6C, 0x1B, 0x01, 120, 47]))
    variants, geno, eafs = read_plink1_bed_genotypes(prefix)
    assert len(variants) == 2
    assert geno.shape == (4, 2)
    assert np.isnan(geno[3, 0])  # missing genotype stays NaN (never 0.0)
    assert abs(eafs[0] - 0.5) < 1e-6  # (2 + 1 + 0) / (2*3) = 0.5


def test_3_zero_simulation_guard_empirical_pair_ld_and_cochran_q() -> None:
    """(3) ZeroSimulationGuard rejects AR(1) in production; unmounted 1000G -> ⊥_MISS; Q_Het wired."""
    R_ar1 = make_ar1_ld(30, rho=0.85)
    assert is_parametric_ar1_ld(R_ar1) is True

    pipe_prod = EnterColocPipeline(production_mode=True)
    Z = np.vstack([8.0 * R_ar1[:, 15], 7.5 * R_ar1[:, 15]])
    with pytest.raises(ZeroSimulationGuardError):
        pipe_prod.run_locus("3p21_prod_test", Z, R_ar1)

    # Unmounted 1000G AFR panel -> Lifted.missing(AWAITING_EMPIRICAL_1000G_PLINK), never silent AR(1)
    unmounted = assert_empirical_ld_matrix(None, ancestry="AFR", ld_provenance="unmounted", production_mode=True)
    assert unmounted.is_missing
    assert unmounted.reason == MissingReason.AWAITING_EMPIRICAL_1000G_PLINK

    # AST guard rejects importing benchmarks.simulators in production code
    bad_code = "from enter_coloc.benchmarks.simulators import make_ar1_ld\nR = make_ar1_ld(20)\n"
    violations = lint_source_text(bad_code, file_path="src/enter_coloc/stage3_ancestry/bad.py")
    assert any(v.rule == "ZERO_SIMULATION_LOCK" for v in violations)

    # Explicit variant-pair LD reporting across EUR/EAS/AFR
    R_eur = _make_empirical_like_ld(10, seed=1)
    R_eur[0, 1] = R_eur[1, 0] = 0.90  # r^2 = 0.81
    R_afr = _make_empirical_like_ld(10, seed=2)
    R_afr[0, 1] = R_afr[1, 0] = 0.30  # r^2 = 0.09
    R_eas = _make_empirical_like_ld(10, seed=3)
    R_eas[0, 1] = R_eas[1, 0] = 0.60  # r^2 = 0.36
    snps = [f"rs{i}" for i in range(10)]
    pair_rep = validate_matched_pair_ld_across_ancestries(
        ld_by_ancestry={"EUR": R_eur, "AFR": R_afr, "EAS": R_eas},
        snp_ids=snps,
        snp_a="rs0",
        snp_b="rs1",
        positions_grch37={"rs0": 49100000, "rs1": 49105000},
        positions_grch38={"rs0": 49062568, "rs1": 49067568},
        eaf_by_ancestry={"EUR": {"rs0": 0.32, "rs1": 0.31}, "AFR": {"rs0": 0.14, "rs1": 0.45}},
        ld_source="PLINK_1000G",
    )
    assert pair_rep["snp1"] == "rs0"
    assert pair_rep["snp2"] == "rs1"
    assert pair_rep["ld_source"] == "PLINK_1000G"
    assert pair_rep["grch37_positions"]["rs0"] == 49100000
    assert pair_rep["grch38_positions"]["rs1"] == 49067568
    assert abs(pair_rep["relative_attenuation_afr_vs_eur"] - (1.0 - 0.09 / 0.81)) < 1e-3

    # Empirical Cochran's Q_Het wired into classify_xanc_finemap_tier
    q_hom, df_hom, p_hom = compute_cochran_q_het({"EUR": 0.20, "EAS": 0.21, "AFR": 0.19}, {"EUR": 0.03, "EAS": 0.04, "AFR": 0.05})
    assert df_hom == 2 and p_hom > 0.50
    out_hom = classify_xanc_finemap_tier(
        locus="CD40",
        cs95_eur=12,
        cs95_xanc=4,
        max_pip=0.92,
        betas_by_ancestry={"EUR": 0.20, "EAS": 0.21, "AFR": 0.19},
        ses_by_ancestry={"EUR": 0.03, "EAS": 0.04, "AFR": 0.05},
    )
    assert out_hom.tier == "H2_FINEMAP_XANC"
    assert out_hom.certified is True
    assert out_hom.cochran_df == 2

    out_het = classify_xanc_finemap_tier(
        locus="HET_LOCUS",
        cs95_eur=12,
        cs95_xanc=4,
        max_pip=0.92,
        betas_by_ancestry={"EUR": 0.30, "AFR": -0.25},
        ses_by_ancestry={"EUR": 0.03, "AFR": 0.04},
    )
    assert out_het.tier == "H1_HET_NOMINAL"
    assert out_het.certified is False


def test_4_tier1_vs_tier2_separation_r_bridge_and_resilient_xqtl() -> None:
    """(4) Tier-1 Regional vs. Tier-2 Effector separation, R bridge provenance, and xQTL HTTP 410/404."""
    # Single-gene bias guard: testing only CACNA1D without SFMBT1/ITIH3 cannot resolve Tier-2
    single_gene = adjudicate_tier2_effector(
        gene_coloc_pph4={"CACNA1D": 0.95},
        gene_heidi_p={"CACNA1D": 0.42},
        all_regional_genes_tested=True,
    )
    assert single_gene.status == EffectorStatus.TIER2_EFFECTOR_UNRESOLVED

    # Multi-gene scan with unique passing gene -> TIER2_EFFECTOR_RESOLVED(SFMBT1)
    resolved = adjudicate_tier2_effector(
        gene_coloc_pph4={"CACNA1D": 0.20, "SFMBT1": 0.93, "ITIH3": 0.15},
        gene_heidi_p={"CACNA1D": 0.01, "SFMBT1": 0.38, "ITIH3": 0.12},
        all_regional_genes_tested=True,
    )
    assert resolved.status == EffectorStatus.TIER2_EFFECTOR_RESOLVED
    assert resolved.label == "TIER2_EFFECTOR_RESOLVED(SFMBT1)"

    # Multiple passing genes -> TIER2_EFFECTOR_AMBIGUOUS
    ambig = adjudicate_tier2_effector(
        gene_coloc_pph4={"SFMBT1": 0.93, "ITIH3": 0.91},
        gene_heidi_p={"SFMBT1": 0.38, "ITIH3": 0.29},
        all_regional_genes_tested=True,
    )
    assert ambig.status == EffectorStatus.TIER2_EFFECTOR_AMBIGUOUS

    # RColocVerifier gracefully reports unavailable provenance without fabricating 0.0
    verifier = RColocVerifier(rscript_bin=None)
    verifier.rscript_bin = None
    r_res = verifier.run_coloc_susie(
        np.array([0.1, 0.2]), np.array([0.01, 0.01]),
        np.array([0.1, 0.2]), np.array([0.01, 0.01]),
        np.eye(2), ["rs1", "rs2"],
    )
    assert r_res.available is False
    assert r_res.pp_h4.is_missing
    assert r_res.provenance.function_name == "coloc::coloc.susie"

    # ResilientXQTLConnector: HTTP 410 on v3 falls back to v2; HTTP 404 on both returns Lifted.missing
    calls: list[str] = []

    def _mock_410_then_404(url: str) -> tuple[int, str]:
        calls.append(url)
        return (410, "Gone") if "/v3/" in url else (404, "Not Found")

    conn = ResilientXQTLConnector(http_fetcher=_mock_410_then_404)
    xq = conn.fetch_gene_xqtl("ENSG00000163930", ["rs1", "rs2", "rs3"], dataset_id="QTD000001")
    assert len(calls) == 2
    assert xq.z_vector.is_missing
    assert xq.z_vector.reason == MissingReason.XQTL_ENDPOINT_UNAVAILABLE


def test_5_schema_v2_and_audit_locus_cli(tmp_path: Path) -> None:
    """(5) coloc_result_v2.json schema conformance & enter-coloc audit-locus CLI outputs."""
    p = 180
    R = _make_empirical_like_ld(p, seed=120)
    snps = [f"rs{2000 + i}" for i in range(p)]
    positions = [49_000_000 + i * 5_000 for i in range(p)]
    z1 = 8.5 * R[:, 90]
    z2 = 8.0 * R[:, 90]
    z_gene_hit = 7.8 * R[:, 90]
    z_gene_null = 0.2 * R[:, 20]

    in_json = tmp_path / "locus_input.json"
    in_json.write_text(
        json.dumps(
            {
                "locus_id": "CHR3P21_DENSE_TEST",
                "snp_ids": snps,
                "snp_positions_bp": positions,
                "trait_names": ["SCZ", "HDL"],
                "z_matrix": [z1.tolist(), z2.tolist()],
                "ld_matrix": R.tolist(),
                "window_mb": 1.0,
                "ref_1000g_eur_n_snps": 200,
                "gene_xqtl_z_by_gene": {
                    "SFMBT1": z_gene_hit.tolist(),
                    "ITIH3": z_gene_null.tolist(),
                },
                "ld_by_ancestry": {"EUR": R.tolist(), "AFR": (0.5 * R + 0.5 * np.eye(p)).tolist()},
                "lead_pair": [snps[90], snps[91]],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "audit_out"
    rc = cli_main(["audit-locus", "--input-json", str(in_json), "--output-dir", str(out_dir)])
    assert rc == 0

    master = out_dir / "MASTER_summary.txt"
    manifest = out_dir / "cache_manifest.json"
    result_v2 = out_dir / "coloc_result_v2.json"
    assert master.exists() and manifest.exists() and result_v2.exists()

    doc = json.loads(result_v2.read_text(encoding="utf-8"))
    schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "coloc_result_v2.json").read_text(encoding="utf-8"))
    for req_key in schema["required"]:
        assert req_key in doc, f"Missing mandatory schema v2 key: {req_key}"

    assert doc["backend_name"] == "enter-coloc"
    assert doc["backend_version"] == "3.0.0"
    assert doc["n_snps_harmonized"] == p
    assert doc["thinning_flag"] is False
    assert doc["bar_increment"] == BAR_INCREMENT == 0
    assert doc["tier1_regional_verdict"] == RegionalVerdict.TIER1_REGIONAL_CERTIFIED.value

    man = json.loads(manifest.read_text(encoding="utf-8"))
    assert "MASTER_summary.txt" in man["files"]
    assert "coloc_result_v2.json" in man["files"]
    assert len(man["files"]["coloc_result_v2.json"]["sha256"]) == 64
