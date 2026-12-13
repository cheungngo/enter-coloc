"""Stage 3: Multi-Ancestry CAT(0) Contraction & Subspace Decoupling."""

from enter_coloc.stage3_ancestry.engine import Stage3AncestryResult, run_stage3_multi_ancestry
from enter_coloc.stage3_ancestry.geometry import (
    CAT0ContractionCertificate,
    SubspaceDecouplingCertificate,
    compute_cat0_contraction,
    compute_subspace_decoupling,
)
from enter_coloc.stage3_ancestry.susiex import (
    SUPPORTED_ANCESTRIES,
    AncestryLocus,
    SuSiExPoolingResult,
    run_susiex_maca_pooling,
)

__all__ = [
    "SUPPORTED_ANCESTRIES",
    "AncestryLocus",
    "CAT0ContractionCertificate",
    "Stage3AncestryResult",
    "SuSiExPoolingResult",
    "SubspaceDecouplingCertificate",
    "compute_cat0_contraction",
    "compute_subspace_decoupling",
    "run_stage3_multi_ancestry",
    "run_susiex_maca_pooling",
]
