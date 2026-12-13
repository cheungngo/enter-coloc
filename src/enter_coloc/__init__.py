"""Enter-Coloc: Five-stage, GPU-accelerated, formally audited genomic colocalization engine (v1.2.0)."""

from enter_coloc._compat import (
    ENTER_CORE_VERSION,
    HAS_ENTER_CORE,
    from_core_lifted,
    parse_lifted_float,
    stratify_anchor_multitrait_coloc,
    to_core_lifted,
)
from enter_coloc._version import __enter_core_compat__, __enter_twas_compat__, __version__
from enter_coloc.governance import validate_claims
from enter_coloc.pipeline import EnterColocPipeline, LocusAuditReport, from_enter_twas_locus
from enter_coloc.stage1_audit import schur_kriging_audit, weyl_spectral_floor
from enter_coloc.stage1_audit.harmonize import (
    DenseLocusHarmonizer,
    HarmonizationAudit,
    HarmonizationConfig,
    HarmonizedSNP,
    ReferenceVariant,
    read_plink1_bed_genotypes,
    read_plink1_bim,
)
from enter_coloc.stage1_audit.kriging import (
    AntiThinningAudit,
    AntiThinningConfig,
    check_locus_snp_density,
    kriging_rss_mismatch_filter,
    validate_matched_pair_ld_across_ancestries,
)
from enter_coloc.stage2_multiomics import exact_2k_subset_lattice, run_stage2_multiomics
from enter_coloc.stage2_multiomics.xqtl_io import ResilientXQTLConnector, XQTLLocusResult, XQTLRecord
from enter_coloc.stage3_ancestry import AncestryLocus, run_stage3_multi_ancestry
from enter_coloc.stage3_ancestry.susiex import (
    ZeroSimulationGuardError,
    assert_empirical_ld_matrix,
    is_parametric_ar1_ld,
)
from enter_coloc.stage4_kernel import (
    build_ims_partition_of_unity,
    oai300_paving_audit,
    run_batched_tensor_kernel,
)
from enter_coloc.stage4_kernel.tensor_kernel import run_batched_tensor_kernel_chunked
from enter_coloc.stage5_consensus import (
    MerkleColocLedger,
    assign_evidence_tier,
    run_six_method_concordance,
    run_vpvnp_bridge0_gate,
    verify_oai280c_truth_table,
    vpvnp_tower_cut_fdr,
)
from enter_coloc.stage5_consensus.gates import (
    StratifiedXAncFineMapOut,
    adjudicate_tier1_regional,
    adjudicate_tier2_effector,
    classify_xanc_finemap_tier,
    compute_cochran_q_het,
)
from enter_coloc.stage5_consensus.r_bridge import (
    BackendProvenance,
    RColocVerificationResult,
    RColocVerifier,
    native_python_provenance,
)
from enter_coloc.stage5_consensus.sensitivity import (
    SensitivityCell,
    SensitivityGridResult,
    WindowPriorSensitivityGrid,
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
from enter_coloc.types.evidence import EffectorStatus, EffectorVerdict, RegionalVerdict
from enter_coloc.viz import render_locuscompare_html

__all__ = [
    "AntiThinningAudit",
    "AntiThinningConfig",
    "BAR_INCREMENT",
    "AncestryLocus",
    "BackendProvenance",
    "DenseLocusHarmonizer",
    "ENTER_CORE_VERSION",
    "EffectorStatus",
    "EffectorVerdict",
    "EnterColocPipeline",
    "EvidenceTier",
    "HAS_ENTER_CORE",
    "HarmonizationAudit",
    "HarmonizationConfig",
    "HarmonizedSNP",
    "Lifted",
    "LocusAuditReport",
    "MerkleColocLedger",
    "MissingReason",
    "PolarityCone",
    "RColocVerificationResult",
    "RColocVerifier",
    "ReferenceVariant",
    "RegionalVerdict",
    "ResilientXQTLConnector",
    "ScaleTag",
    "ScaledQuantity",
    "SensitivityCell",
    "SensitivityGridResult",
    "StratifiedXAncFineMapOut",
    "WindowPriorSensitivityGrid",
    "XQTLLocusResult",
    "XQTLRecord",
    "ZeroSimulationGuardError",
    "__enter_core_compat__",
    "__enter_twas_compat__",
    "__version__",
    "adjudicate_tier1_regional",
    "adjudicate_tier2_effector",
    "assert_empirical_ld_matrix",
    "assign_evidence_tier",
    "build_ims_partition_of_unity",
    "check_locus_snp_density",
    "classify_xanc_finemap_tier",
    "compute_cochran_q_het",
    "exact_2k_subset_lattice",
    "from_core_lifted",
    "from_enter_twas_locus",
    "is_parametric_ar1_ld",
    "kriging_rss_mismatch_filter",
    "native_python_provenance",
    "oai300_paving_audit",
    "parse_lifted_float",
    "read_plink1_bed_genotypes",
    "read_plink1_bim",
    "render_locuscompare_html",
    "run_batched_tensor_kernel",
    "run_batched_tensor_kernel_chunked",
    "run_six_method_concordance",
    "run_stage2_multiomics",
    "run_stage3_multi_ancestry",
    "run_vpvnp_bridge0_gate",
    "schur_kriging_audit",
    "stratify_anchor_multitrait_coloc",
    "to_core_lifted",
    "validate_claims",
    "validate_matched_pair_ld_across_ancestries",
    "verify_oai280c_truth_table",
    "vpvnp_tower_cut_fdr",
    "weyl_spectral_floor",
]
