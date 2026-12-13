"""Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Lattice."""

from enter_coloc.stage2_multiomics.boosting import (
    BoostingConfig,
    BoostingResult,
    ConfidenceSet,
    run_proximity_adaptive_boosting,
)
from enter_coloc.stage2_multiomics.engine import (
    CalibratedCoS,
    Stage2MultiOmicsResult,
    run_stage2_multiomics,
)
from enter_coloc.stage2_multiomics.lattice import (
    LatticeConfig,
    SubsetLatticeResult,
    classify_polarity_cone,
    exact_2k_subset_lattice,
)
from enter_coloc.stage2_multiomics.sharepro import (
    EffectGroupPosterior,
    ShareProConfig,
    ShareProResult,
    run_sharepro_variational,
    wakefield_log_abf_from_z,
)

__all__ = [
    "BoostingConfig",
    "BoostingResult",
    "CalibratedCoS",
    "ConfidenceSet",
    "EffectGroupPosterior",
    "LatticeConfig",
    "ShareProConfig",
    "ShareProResult",
    "Stage2MultiOmicsResult",
    "SubsetLatticeResult",
    "classify_polarity_cone",
    "exact_2k_subset_lattice",
    "run_proximity_adaptive_boosting",
    "run_sharepro_variational",
    "run_stage2_multiomics",
    "wakefield_log_abf_from_z",
]
