"""Enter-Coloc: Five-stage, GPU-accelerated, formally audited genomic colocalization engine."""

from enter_coloc._version import __enter_core_compat__, __enter_twas_compat__, __version__
from enter_coloc.governance import validate_claims
from enter_coloc.pipeline import EnterColocPipeline, LocusAuditReport
from enter_coloc.stage1_audit import schur_kriging_audit, weyl_spectral_floor
from enter_coloc.stage2_multiomics import exact_2k_subset_lattice, run_stage2_multiomics
from enter_coloc.stage3_ancestry import AncestryLocus, run_stage3_multi_ancestry
from enter_coloc.stage4_kernel import (
    build_ims_partition_of_unity,
    oai300_paving_audit,
    run_batched_tensor_kernel,
)
from enter_coloc.stage5_consensus import (
    MerkleColocLedger,
    assign_evidence_tier,
    run_six_method_concordance,
    run_vpvnp_bridge0_gate,
    verify_oai280c_truth_table,
    vpvnp_tower_cut_fdr,
)
from enter_coloc.types import (
    BAR_INCREMENT,
    EvidenceTier,
    Lifted,
    MissingReason,
    PolarityCone,
    ScaledQuantity,
    ScaleTag,
)
from enter_coloc.viz import render_locuscompare_html

__all__ = [
    "BAR_INCREMENT",
    "AncestryLocus",
    "EnterColocPipeline",
    "EvidenceTier",
    "Lifted",
    "LocusAuditReport",
    "MerkleColocLedger",
    "MissingReason",
    "PolarityCone",
    "ScaleTag",
    "ScaledQuantity",
    "__enter_core_compat__",
    "__enter_twas_compat__",
    "__version__",
    "assign_evidence_tier",
    "build_ims_partition_of_unity",
    "exact_2k_subset_lattice",
    "oai300_paving_audit",
    "render_locuscompare_html",
    "run_batched_tensor_kernel",
    "run_six_method_concordance",
    "run_stage2_multiomics",
    "run_stage3_multi_ancestry",
    "run_vpvnp_bridge0_gate",
    "schur_kriging_audit",
    "validate_claims",
    "verify_oai280c_truth_table",
    "vpvnp_tower_cut_fdr",
    "weyl_spectral_floor",
]

from enter_coloc._compat import (
    ENTER_CORE_VERSION,
    HAS_ENTER_CORE,
    from_core_lifted,
    parse_lifted_float,
    stratify_anchor_multitrait_coloc,
    to_core_lifted,
)
from enter_coloc.pipeline import from_enter_twas_locus
from enter_coloc.stage1_audit.kriging import validate_matched_pair_ld_across_ancestries
from enter_coloc.stage4_kernel.tensor_kernel import run_batched_tensor_kernel_chunked
from enter_coloc.stage5_consensus.gates import StratifiedXAncFineMapOut, classify_xanc_finemap_tier
