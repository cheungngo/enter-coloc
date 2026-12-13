"""Stage 5: Six-Method Consensus, VPVNP Negative-Control Gate & Append-Only Ledger."""

from enter_coloc.stage5_consensus.gates import (
    BoundaryConfidenceMargin,
    NegativeControlGateResult,
    TowerCutFDRResult,
    assign_evidence_tier,
    compute_oai280b_boundary_margin,
    run_vpvnp_bridge0_gate,
    verify_oai280c_truth_table,
    vpvnp_tower_cut_fdr,
)
from enter_coloc.stage5_consensus.ledger import (
    LedgerEntry,
    MerkleColocLedger,
    compute_merkle_root,
    sha256_hex,
    strict_canonical_json,
)
from enter_coloc.stage5_consensus.methods import (
    MethodAuditVote,
    SixMethodConcordanceResult,
    run_six_method_concordance,
)

__all__ = [
    "BoundaryConfidenceMargin",
    "LedgerEntry",
    "MerkleColocLedger",
    "MethodAuditVote",
    "NegativeControlGateResult",
    "SixMethodConcordanceResult",
    "TowerCutFDRResult",
    "assign_evidence_tier",
    "compute_merkle_root",
    "compute_oai280b_boundary_margin",
    "run_six_method_concordance",
    "run_vpvnp_bridge0_gate",
    "sha256_hex",
    "strict_canonical_json",
    "verify_oai280c_truth_table",
    "vpvnp_tower_cut_fdr",
]
