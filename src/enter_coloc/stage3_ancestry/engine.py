"""Unified Stage 3: Multi-Ancestry CAT(0) Contraction & Subspace Decoupling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from enter_coloc.stage3_ancestry.geometry import (
    CAT0ContractionCertificate,
    SubspaceDecouplingCertificate,
    compute_cat0_contraction,
    compute_subspace_decoupling,
)
from enter_coloc.stage3_ancestry.susiex import (
    AncestryLocus,
    SuSiExPoolingResult,
    run_susiex_maca_pooling,
)
from enter_coloc.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class Stage3AncestryResult:
    """Certified Stage 3 multi-ancestry colocalization output."""

    pooling: SuSiExPoolingResult
    cat0_cert: CAT0ContractionCertificate
    subspace_cert: SubspaceDecouplingCertificate
    certified_cv_clpp_sum: Lifted[float]
    cs95_reduction_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pooling": self.pooling.to_dict(),
            "cat0_cert": self.cat0_cert.to_dict(),
            "subspace_cert": self.subspace_cert.to_dict(),
            "certified_cv_clpp_sum": self.certified_cv_clpp_sum.to_dict(),
            "cs95_reduction_fraction": float(self.cs95_reduction_fraction),
        }


def run_stage3_multi_ancestry(
    strata: Mapping[str, AncestryLocus],
    prior_var: float = 0.04,
    se_var: float = 0.01,
    min_non_eur_z: float = 2.5,
    subspace_rank: int = 5,
) -> Stage3AncestryResult:
    """Run Stage 3 multi-ancestry SuSiEx pooling with CAT(0) & Subspace certificates."""
    pooling = run_susiex_maca_pooling(strata, prior_var=prior_var, se_var=se_var)

    # Joint per-ancestry posterior profiles for CAT(0) Fréchet-mean contraction
    joint_per_anc = {
        anc: pooling.per_ancestry_pip1[anc] * pooling.per_ancestry_pip2[anc]
        for anc in pooling.ancestries
    }
    cat0 = compute_cat0_contraction(
        per_ancestry_posteriors=joint_per_anc,
        pooled_posterior=pooling.cv_clpp,
        non_eur_support_max_z=pooling.non_eur_support_max_z,
        min_non_eur_z=min_non_eur_z,
    )

    ld_map = {anc: locus.ld_matrix for anc, locus in strata.items()}
    subspace = compute_subspace_decoupling(ld_map, subspace_rank=subspace_rank)

    # Compute CS95 size reduction vs single-ancestry EUR
    eur_cs = pooling.single_ancestry_cs95.get("EUR", next(iter(pooling.single_ancestry_cs95.values())))
    eur_sz = max(len(eur_cs), 1)
    pooled_sz = len(pooling.credible_set_95)
    reduction = float((eur_sz - pooled_sz) / eur_sz)

    if cat0.eur_flatness_trap_flagged:
        cert_clpp: Lifted[float] = Lifted.missing(
            MissingReason.EUR_LD_FLATNESS_REJECTED,
            sheet_ref="VPVNP-CAT0-Price-A",
            detail="EUR LD flatness trap detected without non-EUR causal support.",
            metrics={
                "kappa_anc": cat0.kappa_anc,
                "non_eur_support_max_z": pooling.non_eur_support_max_z,
                "raw_cv_clpp_sum": pooling.cv_clpp_sum,
            },
        )
    else:
        cert_clpp = Lifted.observed(pooling.cv_clpp_sum)

    return Stage3AncestryResult(
        pooling=pooling,
        cat0_cert=cat0,
        subspace_cert=subspace,
        certified_cv_clpp_sum=cert_clpp,
        cs95_reduction_fraction=reduction,
    )
