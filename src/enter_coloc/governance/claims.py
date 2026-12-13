"""Enter-sheet & OpenAI Audit Claims Register (T665U / T666U Partition, v1.2.0).

Tracks every incorporated sheet family, its bound implementation module, and
standing exclusion locks across all 1,518 surveyed files.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from enter_coloc.types.evidence import BAR_INCREMENT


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
        summary="Exact 2^K subset-lattice HyPrColoc with truncated-binomial pruning for K > 12.",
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
        summary="Mandatory negative-control calibration harness (<0.05 FP) and two-level dyadic FDR.",
    ),
    ClaimRecord(
        claim_id="EC-013",
        family="OpenAI (Oai* & 372 Families)",
        sheets=("Oai280-B", "Oai280-C"),
        status="CERTIFIED_DOC",
        stage="Stage 5",
        module_path="enter_coloc.stage5_consensus.gates:verify_oai280c_truth_table",
        summary="Finite-confidence CoS/CS boundary margins and monotonic evidence tier lattice verifier.",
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
        summary="4-window x 9-prior sensitivity grid with official R coloc::coloc.susie cross-verification bridge.",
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
        claim_id="EC-LOCK-001",
        family="Non-Transfer / Host / Quarantine",
        sheets=EXCLUDED_FAMILIES,
        status="EXCLUDED_LOCK",
        stage="Governance",
        module_path=None,
        summary="Standing exclusion locks: BAR_INCREMENT=0, Host C uncreated, Em01 emergence rejected, non-bioinformatics OpenAI families frozen.",
    ),
)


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
            mod_name, attr_name = rec.module_path.split(":", 1)
            try:
                mod = importlib.import_module(mod_name)
                if not hasattr(mod, attr_name):
                    errors.append(f"Claim {rec.claim_id} symbol {attr_name} not found in {mod_name}.")
                else:
                    resolved += 1
            except Exception as exc:  # pragma: no cover
                errors.append(f"Claim {rec.claim_id} import error: {exc}")

    return {
        "total_surveyed_files": TOTAL_SURVEYED_FILES,
        "partition_sum": sum(CORPUS_PARTITION_COUNTS.values()),
        "total_claims": len(CLAIMS_REGISTER),
        "resolved_claims": resolved,
        "bar_increment": BAR_INCREMENT,
        "errors": errors,
        "passed": len(errors) == 0,
    }
