"""Enter-sheet, OpenAI & Mathematical Claims Register (v2.0.0).

Tracks:
  1. Legacy T665U / T666U corpus partition (1,518 surveyed files) and standing exclusion locks.
  2. v2.0.0 ClaimStatus lifecycle (`PROPOSED` -> `IMPLEMENTED` -> `TESTED` ->
     `REFERENCE_VERIFIED` -> `BENCHMARKED` -> `PUBLISHED` / `QUARANTINED` / `DEPRECATED`)
     binding mathematical propositions directly to code symbols, tests, and limitations.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

from enter_coloc.types.evidence import BAR_INCREMENT


class ClaimStatus(str, Enum):
    """Formal lifecycle status for mathematical and software claims."""

    PROPOSED = "PROPOSED"
    IMPLEMENTED = "IMPLEMENTED"
    TESTED = "TESTED"
    REFERENCE_VERIFIED = "REFERENCE_VERIFIED"
    BENCHMARKED = "BENCHMARKED"
    PUBLISHED = "PUBLISHED"
    QUARANTINED = "QUARANTINED"
    DEPRECATED = "DEPRECATED"


@dataclass(frozen=True)
class ClaimRecord:
    """Single audited claim linking an Enter sheet or OpenAI card to code."""

    claim_id: str
    family: str
    sheets: tuple[str, ...]
    status: str  # "INCORPORATED", "CERTIFIED_DOC", "EXCLUDED_LOCK", "INDEX_ONLY"
    stage: str
    module_path: str | None
    summary: str


@dataclass(frozen=True)
class MathematicalClaim:
    """Machine-verifiable mathematical claim binding manuscript propositions to code & tests."""

    claim_id: str
    title: str
    manuscript_ref: str
    lifecycle_status: ClaimStatus
    code_symbols: tuple[str, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    verification_artifact: str


CORPUS_PARTITION_COUNTS: dict[str, int] = {
    "Front-Matter & Auxiliary": 540,
    "Core Roman I-XX (Conic)": 490,
    "Non-Transfer / Host / Quarantine": 146,
    "X-* Spectral & Kernel": 101,
    "Dual-Ledger & Chrono-*": 76,
    "P1 / P2 / P9 / P12 Suite": 65,
    "OpenAI (Oai* & 372 Families)": 38,
    "Enter-*, GRH-* & Artin-*": 34,
    "Masullo-* Dispersion": 18,
    "VPVNP-* Audit Suite": 10,
}

TOTAL_SURVEYED_FILES = 1518

EXCLUDED_FAMILIES: tuple[str, ...] = (
    "Hawk07-*",
    "En08-*",
    "Host-C-*",
    "DS-OB-1",
    "Em01-*",
    "Red06-*",
    "Oai069",
    "Oai119",
    "Oai211",
    "Oai212",
    "Oai265",
    "Oai279",
    "Oai365",
)

CLAIMS_REGISTER: tuple[ClaimRecord, ...] = (
    ClaimRecord(
        claim_id="EC-001",
        family="P1 / P2 / P9 / P12 Suite",
        sheets=("P2-GramRate-ST",),
        status="INCORPORATED",
        stage="Stage 1",
        module_path="enter_coloc.stage1_audit.kriging:schur_kriging_audit",
        summary="Boxcar Gram-Schur positivity and ridge-regularized conditional Kriging LD pre-audit.",
    ),
    ClaimRecord(
        claim_id="EC-002",
        family="Enter-*, GRH-* & Artin-*",
        sheets=("Enter-Frame-Perturb-A",),
        status="INCORPORATED",
        stage="Stage 1",
        module_path="enter_coloc.stage1_audit.spectral:weyl_spectral_floor",
        summary="Weyl operator-norm perturbation spectral floor for LD matrices.",
    ),
    ClaimRecord(
        claim_id="EC-003",
        family="Masullo-* Dispersion",
        sheets=("Masullo-Causal-Disp-A", "Masullo-Enter-New-Results-A", "Top-Readout-A"),
        status="INCORPORATED",
        stage="Stage 1",
        module_path="enter_coloc.stage1_audit.spectral:masullo_cis_bleed_check",
        summary="Forward-cone microcausality dispersion check preventing flanking LD cis-window bleed.",
    ),
    ClaimRecord(
        claim_id="EC-004",
        family="X-* Spectral & Kernel",
        sheets=("X-Moment-Quotient-GS-A",),
        status="INCORPORATED",
        stage="Stage 1",
        module_path="enter_coloc.stage1_audit.spectral:moment_quotient_shrinkage",
        summary="Moment-quotient shrinkage for weak GWAS Z-scores.",
    ),
    ClaimRecord(
        claim_id="EC-005",
        family="OpenAI (Oai* & 372 Families)",
        sheets=("Oai290-A", "Oai282-A"),
        status="CERTIFIED_DOC",
        stage="Stage 1",
        module_path="enter_coloc.types.lifted:Lifted",
        summary="Witness-carrying Lifted[T] enforcing ⊥_MISS != 0.0 and Z-vs-beta scale separation.",
    ),
    ClaimRecord(
        claim_id="EC-006",
        family="Enter-*, GRH-* & Artin-*",
        sheets=("Enter-Coupled-Block-Split-A",),
        status="INCORPORATED",
        stage="Stage 2",
        module_path="enter_coloc.stage2_multiomics.lattice:exact_2k_subset_lattice",
        summary="Exact 2^K subset-lattice enumerating both shared and not_all_shared hypotheses.",
    ),
    ClaimRecord(
        claim_id="EC-007",
        family="Core Roman I-XX (Conic)",
        sheets=("Pos-Split-A", "XI-E-Cone-A", "I-B-G-Cert-A", "IX-A", "XVI-O1-CONE"),
        status="INCORPORATED",
        stage="Stage 2",
        module_path="enter_coloc.stage2_multiomics.lattice:classify_polarity_cone",
        summary="Domain-restricted biological positivity cones separating concordant vs discordant pleiotropy.",
    ),
    ClaimRecord(
        claim_id="EC-008",
        family="VPVNP-* Audit Suite",
        sheets=("VPVNP-CAT0-Price-A",),
        status="INCORPORATED",
        stage="Stage 3",
        module_path="enter_coloc.stage3_ancestry.geometry:compute_cat0_contraction",
        summary="Multi-ancestry CAT(0) Fréchet-mean contraction index κ_anc rejecting EUR LD flatness traps.",
    ),
    ClaimRecord(
        claim_id="EC-009",
        family="P1 / P2 / P9 / P12 Suite",
        sheets=("P1-Subspace-A", "X-Horizon-Slack-ST"),
        status="INCORPORATED",
        stage="Stage 3",
        module_path="enter_coloc.stage3_ancestry.geometry:compute_subspace_decoupling",
        summary="Codimension-bounded cross-ancestry LD subspace projection & decoupling diagnostics.",
    ),
    ClaimRecord(
        claim_id="EC-010",
        family="OpenAI (Oai* & 372 Families)",
        sheets=("Oai300-Paving-Audit-A",),
        status="CERTIFIED_DOC",
        stage="Stage 4",
        module_path="enter_coloc.stage4_kernel.paving:oai300_paving_audit",
        summary="Operator-norm vs Hilbert-Schmidt paving condition monitor for batched GPU tiles.",
    ),
    ClaimRecord(
        claim_id="EC-011",
        family="X-* Spectral & Kernel",
        sheets=("X-Kernel-IMS-A",),
        status="INCORPORATED",
        stage="Stage 4",
        module_path="enter_coloc.stage4_kernel.paving:build_ims_partition_of_unity",
        summary="Quadratic IMS partition-of-unity LD-block tiling with boundary-commutator error budget.",
    ),
    ClaimRecord(
        claim_id="EC-012",
        family="VPVNP-* Audit Suite",
        sheets=("VPVNP-Bridge-0", "VPVNP-Tower-Cut-A", "VPVNP-Border-Audit-A"),
        status="INCORPORATED",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.gates:run_vpvnp_bridge0_gate",
        summary="Mandatory negative-control calibration harness with Clopper-Pearson upper bounds and dyadic FDR.",
    ),
    ClaimRecord(
        claim_id="EC-013",
        family="OpenAI (Oai* & 372 Families)",
        sheets=("Oai280-B", "Oai280-C"),
        status="CERTIFIED_DOC",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.gates:verify_all_gate_policies",
        summary="Finite-confidence boundary margins and formal gate policy verifier (32-state, 64-state, partial order).",
    ),
    ClaimRecord(
        claim_id="EC-014",
        family="Dual-Ledger & Chrono-*",
        sheets=("Dual-Ledger-DM-Mind-Obs-A", "Dual-Ledger-DM-Mind-Obs-B", "Chrono-Extract-A", "X-Form-Index-v4"),
        status="INCORPORATED",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.ledger:MerkleColocLedger",
        summary="Append-only SHA-256 Merkle ledger enforcing BAR_INCREMENT = 0 (genetic coloc != clinical efficacy).",
    ),
    ClaimRecord(
        claim_id="EC-015",
        family="P1 / P2 / P9 / P12 Suite",
        sheets=("P2-GramRate-ST", "Oai290-A"),
        status="INCORPORATED",
        stage="Stage 1",
        module_path="enter_coloc.stage1_audit.harmonize:DenseLocusHarmonizer",
        summary="Dense unthinned biallelic harmonization (GLGC/PGC3/PLINK1), anti-thinning pre-gate, and kriging_rss logLR filter.",
    ),
    ClaimRecord(
        claim_id="EC-016",
        family="VPVNP-* Audit Suite",
        sheets=("VPVNP-Bridge-0", "Oai280-B"),
        status="INCORPORATED",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.sensitivity:WindowPriorSensitivityGrid",
        summary="4-window x 9-prior physical-coordinate sensitivity grid with universe deduplication and R coloc bridge.",
    ),
    ClaimRecord(
        claim_id="EC-017",
        family="Dual-Ledger & Chrono-*",
        sheets=("Dual-Ledger-DM-Mind-Obs-A", "Oai290-A"),
        status="INCORPORATED",
        stage="Stage 3",
        module_path="enter_coloc.stage3_ancestry.susiex:assert_empirical_ld_matrix",
        summary="Zero-Simulation Lock rejecting parametric AR(1) LD in production and emitting AWAITING_EMPIRICAL_1000G_PLINK.",
    ),
    ClaimRecord(
        claim_id="EC-018",
        family="OpenAI (Oai* & 372 Families)",
        sheets=("Oai280-C", "Dual-Ledger-DM-Mind-Obs-B"),
        status="INCORPORATED",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.gates:adjudicate_tier2_effector",
        summary="Tier-1 Regional vs. Tier-2 Effector claim separation requiring all-gene ±1 Mb xQTL + SMR-HEIDI.",
    ),
    ClaimRecord(
        claim_id="EC-019",
        family="Unified Statistical Kernel",
        sheets=("Wakefield-2009", "Giambartolomei-2014", "Foley-2021"),
        status="INCORPORATED",
        stage="Stats",
        module_path="enter_coloc.stats.pairwise:compute_coloc_abf",
        summary="Authoritative cancellation-free Wakefield ABF and pairwise H0-H4 posterior kernel.",
    ),
    ClaimRecord(
        claim_id="EC-020",
        family="Unified Statistical Kernel",
        sheets=("Zhu-2016-SMR-HEIDI", "Seesaw-Diagnostic"),
        status="INCORPORATED",
        stage="Stats",
        module_path="enter_coloc.stats.heterogeneity.heidi:compute_heidi_effect_scale",
        summary="LD-aware effect-scale SMR-HEIDI Satterthwaite test and seesaw power/support diagnostics.",
    ),
    ClaimRecord(
        claim_id="EC-LOCK-001",
        family="Non-Transfer / Host / Quarantine",
        sheets=EXCLUDED_FAMILIES,
        status="EXCLUDED_LOCK",
        stage="Governance",
        module_path=None,
        summary="Standing exclusion locks: BAR_INCREMENT=0, Host C uncreated, Em01 emergence rejected, non-bioinformatics OpenAI families frozen.",
    ),
)


MATHEMATICAL_CLAIMS_REGISTER: tuple[MathematicalClaim, ...] = (
    MathematicalClaim(
        claim_id="MC-001",
        title="Cancellation-free O(M) off-diagonal log-sum for H3",
        manuscript_ref="Prop. 1 (Pairwise H3 Stability)",
        lifecycle_status=ClaimStatus.REFERENCE_VERIFIED,
        code_symbols=(
            "enter_coloc.stats.logspace:log_offdiagonal_sum",
            "enter_coloc.stats.pairwise:compute_coloc_abf_from_log_bf",
        ),
        assumptions=("Finite log-BF vectors of equal length M >= 1", "Independent-trait ABF factorization"),
        limitations=("Single-causal-variant-per-trait assumption under standard coloc.abf",),
        verification_artifact="tests/reference/coloc/test_pairwise_equivalence.py",
    ),
    MathematicalClaim(
        claim_id="MC-002",
        title="Full 2^(K+1) - K - 1 subset-lattice enumeration (shared vs not_all_shared)",
        manuscript_ref="Theorem 1 / Benchmark 1 (Subset Leakage Elimination)",
        lifecycle_status=ClaimStatus.BENCHMARKED,
        code_symbols=(
            "enter_coloc.stats.logspace:log_not_all_shared_sum",
            "enter_coloc.stage2_multiomics.lattice:exact_2k_subset_lattice",
            "enter_coloc.stats.multivariate:compute_exact_partition_posteriors",
        ),
        assumptions=("At most one causal variant per trait in region", "Conditional independence across traits given configuration"),
        limitations=("Truncated binomial pruning required when K > 12; full Bell-number partitions tractable for K <= 8",),
        verification_artifact="benchmarks/manuscript/benchmark_01_subset_leakage.py",
    ),
    MathematicalClaim(
        claim_id="MC-003",
        title="Seesaw NCP bottleneck vs posterior support distinction",
        manuscript_ref="Prop. 2 / Benchmark 2 (Seesaw Power Diagnostics)",
        lifecycle_status=ClaimStatus.BENCHMARKED,
        code_symbols=(
            "enter_coloc.power.seesaw:compute_seesaw_diagnostic",
            "enter_coloc.power.seesaw:compute_posterior_support",
            "enter_coloc.power.seesaw:evaluate_seesaw_plugin_vs_expectation",
        ),
        assumptions=("Well-calibrated Z-statistics under non-central chi-square approximation",),
        limitations=("PP3+PP4 is posterior support, not frequentist power; plug-in Z^2 overestimates low-NCP expectation",),
        verification_artifact="benchmarks/manuscript/benchmark_02_seesaw.py",
    ),
    MathematicalClaim(
        claim_id="MC-004",
        title="Partial-order monotonicity and 64-state / 32-state evidence gate soundness",
        manuscript_ref="Theorem 2 / Benchmark 3 (Evidence Tier Lattice)",
        lifecycle_status=ClaimStatus.BENCHMARKED,
        code_symbols=(
            "enter_coloc.stage5_consensus.gates:verify_all_gate_policies",
            "enter_coloc.types.evidence:is_evidence_leq",
            "enter_coloc.types.evidence:are_evidence_incomparable",
        ),
        assumptions=("Explicit boolean/lifted inputs with no silent 0.0 coercion",),
        limitations=("H2_COLOC_ONLY and H2_FINEMAPPED are incomparable in the partial order",),
        verification_artifact="benchmarks/manuscript/benchmark_03_tier_lattice.py",
    ),
    MathematicalClaim(
        claim_id="MC-005",
        title="Effect-scale LD-aware SMR-HEIDI Satterthwaite heterogeneity test",
        manuscript_ref="Prop. 3 (Effector Heterogeneity)",
        lifecycle_status=ClaimStatus.TESTED,
        code_symbols=(
            "enter_coloc.stats.heterogeneity.heidi:compute_smr_effect_scale",
            "enter_coloc.stats.heterogeneity.heidi:compute_heidi_effect_scale",
        ),
        assumptions=("Matched reference LD matrix R on harmonized SNPs", "Effect-scale beta/SE inputs preferred over Z-only"),
        limitations=("Failure to reject HEIDI null never proves shared causality (shared_causality_proven=False)",),
        verification_artifact="tests/test_v200_comprehensive_upgrade.py",
    ),
)


def _check_symbol(symbol_path: str) -> str | None:
    if ":" not in symbol_path:
        return f"Invalid symbol path '{symbol_path}' (expected module:attr)."
    mod_name, attr_name = symbol_path.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, attr_name):
            return f"Symbol '{attr_name}' not found in '{mod_name}'."
    except Exception as exc:  # pragma: no cover
        return f"Import error for '{symbol_path}': {exc}"
    return None


def validate_mathematical_claims() -> dict[str, Any]:
    """Validate that all registered mathematical claims resolve to live Python symbols."""
    errors: list[str] = []
    resolved = 0
    for mc in MATHEMATICAL_CLAIMS_REGISTER:
        all_ok = True
        for sym in mc.code_symbols:
            err = _check_symbol(sym)
            if err is not None:
                errors.append(f"{mc.claim_id}: {err}")
                all_ok = False
        if all_ok:
            resolved += 1
    return {
        "total_mathematical_claims": len(MATHEMATICAL_CLAIMS_REGISTER),
        "resolved_mathematical_claims": resolved,
        "statuses": {mc.claim_id: mc.lifecycle_status.value for mc in MATHEMATICAL_CLAIMS_REGISTER},
        "errors": errors,
        "passed": len(errors) == 0,
    }


def validate_claims() -> dict[str, Any]:
    """Validate that all incorporated claims resolve to live callables and corpus totals match 1,518."""
    errors: list[str] = []

    if sum(CORPUS_PARTITION_COUNTS.values()) != TOTAL_SURVEYED_FILES:
        errors.append(
            f"Corpus partition sum {sum(CORPUS_PARTITION_COUNTS.values())} != {TOTAL_SURVEYED_FILES}."
        )

    if BAR_INCREMENT != 0:
        errors.append(f"BAR_INCREMENT={BAR_INCREMENT} != 0.")

    resolved = 0
    for rec in CLAIMS_REGISTER:
        if rec.status in ("INCORPORATED", "CERTIFIED_DOC"):
            if not rec.module_path or ":" not in rec.module_path:
                errors.append(f"Claim {rec.claim_id} missing valid module_path.")
                continue
            err = _check_symbol(rec.module_path)
            if err is not None:
                errors.append(f"Claim {rec.claim_id}: {err}")
            else:
                resolved += 1

    return {
        "total_surveyed_files": TOTAL_SURVEYED_FILES,
        "partition_sum": sum(CORPUS_PARTITION_COUNTS.values()),
        "total_claims": len(CLAIMS_REGISTER),
        "resolved_claims": resolved,
        "bar_increment": BAR_INCREMENT,
        "errors": errors,
        "passed": len(errors) == 0,
    }
