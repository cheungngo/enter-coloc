"""Authoritative unified statistical kernel for Enter-Coloc v2.0.0."""

from enter_coloc.stats.heterogeneity import (
    HeterogeneityInterpretation,
    HeterogeneityMethodKind,
    HeterogeneityResult,
    compute_heidi_effect_scale,
    compute_smr_effect_scale,
)
from enter_coloc.stats.logspace import (
    log_not_all_shared_sum,
    log_offdiagonal_sum,
    normalize_log_weights,
    safe_logsumexp,
)
from enter_coloc.stats.multivariate import (
    ApproximationAudit,
    LatticeMode,
    compute_exact_partition_posteriors,
)
from enter_coloc.stats.pairwise import (
    Diagnostic,
    PairwiseColocResult,
    compute_coloc_abf,
    compute_coloc_abf_from_log_bf,
)
from enter_coloc.stats.posterior import (
    build_credible_set,
    enumerate_set_partitions,
    normalize_posteriors,
)
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import (
    ABFInputMode,
    EffectScale,
    TraitSummary,
    WakefieldABFResult,
    wakefield_log_abf,
)

__all__ = [
    "ABFInputMode",
    "ApproximationAudit",
    "ColocPriors",
    "Diagnostic",
    "EffectScale",
    "HeterogeneityInterpretation",
    "HeterogeneityMethodKind",
    "HeterogeneityResult",
    "LatticeMode",
    "PairwiseColocResult",
    "TraitSummary",
    "WakefieldABFResult",
    "build_credible_set",
    "compute_coloc_abf",
    "compute_coloc_abf_from_log_bf",
    "compute_exact_partition_posteriors",
    "compute_heidi_effect_scale",
    "compute_smr_effect_scale",
    "enumerate_set_partitions",
    "log_not_all_shared_sum",
    "log_offdiagonal_sum",
    "normalize_log_weights",
    "normalize_posteriors",
    "safe_logsumexp",
    "wakefield_log_abf",
]
