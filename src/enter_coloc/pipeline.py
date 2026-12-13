"""End-to-End Five-Stage Enter-Coloc Pipeline Orchestrator.

Connects:
  Stage 1: P2-GramRate-ST Schur-Kriging LD Pre-Audit & Oai290-A Witness Lifting
  Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Subset Lattice
  Stage 3: Multi-Ancestry SuSiEx/MACA + VPVNP-CAT0-Price-A & P1-Subspace-A
  Stage 4: Paving-Certified Batched 3D Tensor Kernel + X-Kernel-IMS-A Tiling
  Stage 5: Six-Method Consensus + VPVNP-Bridge-0 + Oai280-B/C + X-Form-Index-v4 Ledger
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enter_coloc.stage1_audit.kriging import LDPreAuditResult, schur_kriging_audit
from enter_coloc.stage1_audit.spectral import WeylSpectralCertificate, weyl_spectral_floor
from enter_coloc.stage2_multiomics.engine import Stage2MultiOmicsResult, run_stage2_multiomics
from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.stage3_ancestry.engine import Stage3AncestryResult, run_stage3_multi_ancestry
from enter_coloc.stage3_ancestry.susiex import AncestryLocus
from enter_coloc.stage4_kernel.tensor_kernel import BatchedKernelResult, run_batched_tensor_kernel
from enter_coloc.stage5_consensus.gates import (
    BoundaryConfidenceMargin,
    assign_evidence_tier,
    compute_oai280b_boundary_margin,
)
from enter_coloc.stage5_consensus.ledger import MerkleColocLedger
from enter_coloc.stage5_consensus.methods import SixMethodConcordanceResult, run_six_method_concordance
from enter_coloc.types.evidence import BAR_INCREMENT, EvidenceTier


@dataclass(frozen=True)
class LocusAuditReport:
    """Complete five-stage audited colocalization report for a genomic locus."""

    locus_id: str
    stage1_audits: dict[str, LDPreAuditResult]
    weyl_cert: WeylSpectralCertificate
    stage2: Stage2MultiOmicsResult
    stage3: Stage3AncestryResult | None
    stage4: BatchedKernelResult
    stage5_concordance: SixMethodConcordanceResult
    boundary_margin: BoundaryConfidenceMargin
    evidence_tier: EvidenceTier
    merkle_entry_hash: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "locus_id": self.locus_id,
            "evidence_tier": self.evidence_tier.value,
            "bar_increment": self.bar_increment,
            "clinical_efficacy_implied": False,
            "merkle_entry_hash": self.merkle_entry_hash,
            "weyl_cert": self.weyl_cert.to_dict(),
            "stage1_audits": {k: v.to_summary_dict() for k, v in self.stage1_audits.items()},
            "stage2": self.stage2.to_dict(),
            "stage3": self.stage3.to_dict() if self.stage3 is not None else None,
            "stage4": self.stage4.to_dict(),
            "stage5_concordance": self.stage5_concordance.to_dict(),
            "boundary_margin": self.boundary_margin.to_dict(),
        }


class EnterColocPipeline:
    """Stateful five-stage Enter-Coloc runner with an append-only Merkle ledger."""

    def __init__(
        self,
        coloc_threshold: float = 0.80,
        finemap_pip_threshold: float = 0.50,
        association_z_threshold: float = 4.0,
        negative_control_passed: bool = True,
    ) -> None:
        self.coloc_threshold = float(coloc_threshold)
        self.finemap_pip_threshold = float(finemap_pip_threshold)
        self.association_z_threshold = float(association_z_threshold)
        self.negative_control_passed = bool(negative_control_passed)
        self.ledger = MerkleColocLedger()

    def run_locus(
        self,
        locus_id: str,
        z_matrix: np.ndarray,
        ld_matrix: np.ndarray,
        trait_names: Sequence[str] | None = None,
        snp_ids: Sequence[str] | None = None,
        ancestry_strata: Mapping[str, AncestryLocus] | None = None,
    ) -> LocusAuditReport:
        """Execute all five Enter-Coloc stages on a locus and record to the Merkle ledger."""
        Z = np.asarray(z_matrix, dtype=np.float64)
        R = np.asarray(ld_matrix, dtype=np.float64)
        K, P = Z.shape
        names = tuple(trait_names) if trait_names is not None else tuple(f"trait_{k}" for k in range(K))
        ids = tuple(snp_ids) if snp_ids is not None else tuple(f"rs{j}" for j in range(P))

        # Stage 1: Schur-Kriging LD Pre-Audit & Weyl spectral floor
        weyl_cert = weyl_spectral_floor(R)
        stage1_audits: dict[str, LDPreAuditResult] = {}
        Z_clean = np.full_like(Z, np.nan, dtype=np.float64)

        for k, tname in enumerate(names):
            aud = schur_kriging_audit(Z[k], R, snp_ids=ids)
            stage1_audits[tname] = aud
            # Only copy observed non-quarantined values; quarantined stay NaN (⊥_MISS != 0.0)
            for j in range(P):
                if aud.lifted_z[j].is_observed:
                    Z_clean[k, j] = aud.lifted_z[j].unwrap()

        ld_audit_ok = bool(weyl_cert.passed and all(a.gram_schur_passed for a in stage1_audits.values()))

        # Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Subset Lattice
        stage2 = run_stage2_multiomics(Z_clean, R, trait_names=names)

        # Stage 3: Optional Multi-Ancestry CAT(0) Contraction & Subspace Decoupling
        stage3: Stage3AncestryResult | None = None
        if ancestry_strata:
            stage3 = run_stage3_multi_ancestry(ancestry_strata)

        # Stage 4: Paving-Certified Batched 3D Tensor Kernel
        lbf = wakefield_log_abf_from_z(Z_clean)  # shape (K, P)
        lbf_4d = lbf[None, :, None, :]           # shape (1, K, 1, P)
        stage4 = run_batched_tensor_kernel(lbf_4d, ld_blocks=[R])

        # Stage 5: Six-Method Consensus & Oai280-B/C Tier Lattice
        stage5 = run_six_method_concordance(
            Z_clean[0], Z_clean[1], R, coloc_threshold=self.coloc_threshold
        )

        # Determine primary colocalization posterior and fine-mapping PIP
        pp_shared = (
            stage2.global_lattice.pp_shared.unwrap()
            if stage2.global_lattice.pp_shared.is_observed
            else 0.0
        )
        # If multi-ancestry Stage 3 ran and flagged EUR-flatness trap, gate coloc_passed to False
        ancestry_ok = True
        if stage3 is not None and stage3.certified_cv_clpp_sum.is_missing:
            ancestry_ok = False

        max_z_gwas = float(np.nanmax(np.abs(Z_clean[0]))) if np.any(np.isfinite(Z_clean[0])) else 0.0
        assoc_ok = bool(max_z_gwas >= self.association_z_threshold)
        coloc_ok = bool(ancestry_ok and pp_shared >= self.coloc_threshold)
        max_pip = float(np.max(stage2.sharepro.trait_pip[0])) if stage2.sharepro.trait_pip.size > 0 else 0.0
        if stage3 is not None and stage3.certified_cv_clpp_sum.is_observed and stage3.pooling.pooled_pip1.size > 0:
            max_pip = max(max_pip, float(np.max(stage3.pooling.pooled_pip1)))
        finemap_ok = bool(max_pip >= self.finemap_pip_threshold)

        n_eff = max(int(np.sum(np.isfinite(Z_clean[0]))), 1)
        boundary_margin = compute_oai280b_boundary_margin(
            observed_score=pp_shared,
            threshold=self.coloc_threshold,
            n_effective_snps=n_eff,
        )

        tier = assign_evidence_tier(
            association_passed=assoc_ok,
            coloc_passed=coloc_ok,
            finemap_passed=finemap_ok,
            negative_control_passed=self.negative_control_passed,
            ld_audit_passed=ld_audit_ok,
        )

        # Append to X-Form-Index-v4 SHA-256 Merkle ledger
        entry = self.ledger.append(
            locus_id=locus_id,
            payload={
                "evidence_tier": tier.value,
                "pp_shared": pp_shared,
                "polarity_cone": stage2.global_lattice.polarity_cone.value,
                "six_method_concordance": stage5.concordance_fraction,
                "ld_audit_passed": ld_audit_ok,
                "paving_parity_passed": stage4.parity_passed,
            },
        )

        return LocusAuditReport(
            locus_id=locus_id,
            stage1_audits=stage1_audits,
            weyl_cert=weyl_cert,
            stage2=stage2,
            stage3=stage3,
            stage4=stage4,
            stage5_concordance=stage5,
            boundary_margin=boundary_margin,
            evidence_tier=tier,
            merkle_entry_hash=entry.entry_hash,
        )


def from_enter_twas_locus(
    *,
    locus_id: str,
    betas_by_trait: dict[str, np.ndarray],
    ses_by_trait: dict[str, np.ndarray],
    anchor_trait: str,
    ld_by_ancestry: dict[str, np.ndarray] | None = None,
    snp_ids: list[str] | None = None,
    lead_pair: tuple[str, str] | None = None,
    eps_op: float = 0.0,
    is_mhc: bool = False,
    min_coloc_pph4: float = 0.80,
) -> dict[str, Any]:
    """Adapter converting an Enter-TWAS locus summary into stratified coloc + LD audit output."""
    from enter_coloc._compat import HAS_ENTER_CORE, ENTER_CORE_VERSION, stratify_anchor_multitrait_coloc
    from enter_coloc.stage1_audit.kriging import validate_matched_pair_ld_across_ancestries

    coloc_strat = stratify_anchor_multitrait_coloc(
        betas_by_trait,
        ses_by_trait,
        anchor_trait=anchor_trait,
        min_coloc_pph4=min_coloc_pph4,
    )
    ld_audit: dict[str, Any] | None = None
    if ld_by_ancestry is not None and snp_ids is not None and lead_pair is not None:
        ld_audit = validate_matched_pair_ld_across_ancestries(
            ld_by_ancestry=ld_by_ancestry,
            snp_ids=snp_ids,
            snp_a=lead_pair[0],
            snp_b=lead_pair[1],
            eps_op=eps_op,
            is_mhc=is_mhc,
        )
    return {
        "locus_id": locus_id,
        "enter_core_wired": HAS_ENTER_CORE,
        "enter_core_version": ENTER_CORE_VERSION,
        "coloc_stratified": coloc_strat,
        "ld_decoupling_audit": ld_audit,
    }
