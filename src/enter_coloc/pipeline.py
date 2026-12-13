"""End-to-End Five-Stage Enter-Coloc Pipeline Orchestrator (v2.0.0).

Connects:
  Stage 1: Dense Harmonization, Anti-Thinning Pre-Gate, LD QC/Validation,
           P2-GramRate-ST Schur-Kriging & Oai290-A Witness-Carrying Lifted Types
  Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Subset Lattice
           (full shared vs. not_all_shared enumeration) + Resilient xQTL
  Stage 3: Multi-Ancestry SuSiEx/MACA + Zero-Simulation Lock + VPVNP-CAT0-Price-A & P1-Subspace-A
  Stage 4: Paving-Certified Batched 3D Tensor Kernel + X-Kernel-IMS-A Tiling + Memory Planner
  Stage 5: Six-Method Consensus (honest BackendKind provenance) + 4x9 Sensitivity Grid +
           R Bridge + Tier-1/Tier-2 Separation + Multi-Axis Evidence + Merkle Ledger
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.ld.validation import LDProvenance, LDValidationReport, compute_ld_hashes, validate_ld_matrix
from enter_coloc.power.seesaw import (
    PosteriorSupportDiagnostics,
    SeesawDiagnostic,
    compute_posterior_support,
    compute_seesaw_diagnostic,
)
from enter_coloc.stage1_audit.kriging import (
    AntiThinningAudit,
    AntiThinningConfig,
    LDPreAuditConfig,
    LDPreAuditResult,
    check_locus_snp_density,
    schur_kriging_audit,
)
from enter_coloc.stage1_audit.spectral import WeylSpectralCertificate, weyl_spectral_floor
from enter_coloc.stage2_multiomics.engine import Stage2MultiOmicsResult, run_stage2_multiomics
from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.stage3_ancestry.engine import Stage3AncestryResult, run_stage3_multi_ancestry
from enter_coloc.stage3_ancestry.susiex import (
    AncestryLocus,
    assert_empirical_ld_matrix,
)
from enter_coloc.stage4_kernel.tensor_kernel import BatchedKernelResult, run_batched_tensor_kernel
from enter_coloc.stage5_consensus.gates import (
    BoundaryConfidenceMargin,
    adjudicate_tier1_regional,
    adjudicate_tier2_effector,
    assign_evidence_tier,
    compute_oai280b_boundary_margin,
    evaluate_coloc_gate,
)
from enter_coloc.stage5_consensus.ledger import MerkleColocLedger
from enter_coloc.stage5_consensus.methods import (
    SixMethodConcordanceResult,
    _run_smr_heidi,
    run_six_method_concordance,
)
from enter_coloc.stage5_consensus.r_bridge import RColocVerifier
from enter_coloc.stage5_consensus.sensitivity import (
    SensitivityGridResult,
    WindowPriorSensitivityGrid,
)
from enter_coloc.stats.pairwise import compute_coloc_abf
from enter_coloc.stats.wakefield import TraitSummary
from enter_coloc.types.dependence import DependenceStatus, TraitDependence
from enter_coloc.types.evidence import (
    BAR_INCREMENT,
    AnalysisQuality,
    ClinicalEvidence,
    ColocConfiguration,
    DecisionState,
    EffectorInterpretation,
    EffectorStatus,
    EffectorVerdict,
    EvidenceTier,
    GateDecision,
    GeneticEvidence,
    MultiAxisEvidence,
    RegionalVerdict,
)
from enter_coloc.types.lifted import Lifted, MissingReason
from enter_coloc.types.locus import HarmonizedLocus


def _default_unresolved_effector() -> EffectorVerdict:
    return EffectorVerdict(
        status=EffectorStatus.TIER2_EFFECTOR_UNRESOLVED,
        effector_gene=None,
        tested_genes=(),
        passing_genes=(),
        heidi_p_by_gene={},
        all_regional_genes_tested=False,
        detail="No regional all-gene xQTL panel supplied.",
        causal_effector_established=False,
    )


@dataclass(frozen=True)
class LocusAuditReport:
    """Complete five-stage audited colocalization report for a genomic locus (schema v2)."""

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
    backend_name: str = "enter-coloc"
    backend_version: str = __version__
    n_snps_harmonized: int = 0
    thinning_flag: bool = False
    thinning_audit: AntiThinningAudit | None = None
    window_sensitivity_pass: bool | None = None
    sensitivity_grid: SensitivityGridResult | None = None
    tier1_regional_verdict: RegionalVerdict = RegionalVerdict.TIER1_UNRESOLVED
    tier2_effector_verdict: EffectorVerdict = field(default_factory=_default_unresolved_effector)
    # v2.0.0 epistemic & statistical diagnostics
    coloc_gate: GateDecision | None = None
    multi_axis_evidence: MultiAxisEvidence | None = None
    posterior_support: PosteriorSupportDiagnostics | None = None
    seesaw_diagnostic: SeesawDiagnostic | None = None
    ld_validation: LDValidationReport | None = None
    trait_dependence: TraitDependence | None = None
    primary_ancestry: str | None = None
    analysis_mode: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.0",
            "locus_id": self.locus_id,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "analysis_mode": self.analysis_mode,
            "primary_ancestry": self.primary_ancestry,
            "n_snps_harmonized": int(self.n_snps_harmonized),
            "thinning_flag": bool(self.thinning_flag),
            "thinning_audit": self.thinning_audit.to_dict() if self.thinning_audit is not None else None,
            "window_sensitivity_pass": self.window_sensitivity_pass,
            "tier1_regional_verdict": self.tier1_regional_verdict.value,
            "tier2_effector_verdict": self.tier2_effector_verdict.to_dict(),
            "evidence_tier": self.evidence_tier.value,
            "bar_increment": self.bar_increment,
            "clinical_efficacy_implied": False,
            "merkle_entry_hash": self.merkle_entry_hash,
            "coloc_gate": self.coloc_gate.to_dict() if self.coloc_gate is not None else None,
            "multi_axis_evidence": self.multi_axis_evidence.to_dict() if self.multi_axis_evidence is not None else None,
            "posterior_support": self.posterior_support.to_dict() if self.posterior_support is not None else None,
            "seesaw_diagnostic": self.seesaw_diagnostic.to_dict() if self.seesaw_diagnostic is not None else None,
            "ld_validation": self.ld_validation.to_dict() if self.ld_validation is not None else None,
            "trait_dependence": self.trait_dependence.to_dict() if self.trait_dependence is not None else None,
            "weyl_cert": self.weyl_cert.to_dict(),
            "stage1_audits": {k: v.to_summary_dict() for k, v in self.stage1_audits.items()},
            "stage2": self.stage2.to_dict(),
            "stage3": self.stage3.to_dict() if self.stage3 is not None else None,
            "stage4": self.stage4.to_dict(),
            "stage5_concordance": self.stage5_concordance.to_dict(),
            "sensitivity_grid": self.sensitivity_grid.to_dict() if self.sensitivity_grid is not None else None,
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
        *,
        production_mode: bool = False,
        anti_thinning_config: AntiThinningConfig | None = None,
        ld_audit_config: LDPreAuditConfig | None = None,
        use_r_bridge: bool = False,
    ) -> None:
        self.coloc_threshold = float(coloc_threshold)
        self.finemap_pip_threshold = float(finemap_pip_threshold)
        self.association_z_threshold = float(association_z_threshold)
        self.negative_control_passed = bool(negative_control_passed)
        self.production_mode = bool(production_mode)
        self.anti_thinning_config = anti_thinning_config
        self.ld_audit_config = ld_audit_config
        self.r_verifier = RColocVerifier() if use_r_bridge else None
        self.ledger = MerkleColocLedger()

    def run_harmonized_locus(
        self,
        locus: HarmonizedLocus,
        *,
        ancestry_strata: Mapping[str, AncestryLocus] | None = None,
        window_mb: float | None = None,
        ref_1000g_eur_n_snps: int | None = None,
        berisa_block_bounds_bp: tuple[int, int] | None = None,
        gene_xqtl_z_by_gene: Mapping[str, np.ndarray] | None = None,
        all_regional_genes_tested: bool | None = None,
        run_sensitivity_grid: bool = False,
        trait_dependence: TraitDependence | None = None,
    ) -> LocusAuditReport:
        """Execute all five Enter-Coloc stages on a canonical HarmonizedLocus."""
        if locus.ld_matrix is None:
            raise ValueError("HarmonizedLocus.ld_matrix is required for full 5-stage pipeline execution.")
        positions = [vk.position for vk in locus.variant_keys]
        snp_ids = [vk.rsid or f"{vk.chromosome}:{vk.position}:{vk.reference}:{vk.alternate}" for vk in locus.variant_keys]
        ld_prov = locus.provenance.ld_provenance
        ld_prov_str = ld_prov.source_type if ld_prov is not None else "empirical"
        inferred_anc = ld_prov.ancestry if ld_prov is not None else None
        eff_dep = trait_dependence if trait_dependence is not None else locus.provenance.trait_dependence
        return self.run_locus(
            locus_id=locus.locus_id,
            z_matrix=locus.z_scores,
            ld_matrix=locus.ld_matrix,
            trait_names=locus.trait_names,
            snp_ids=snp_ids,
            ancestry_strata=ancestry_strata,
            ld_provenance=ld_prov_str,
            primary_ancestry=inferred_anc,
            window_mb=window_mb,
            ref_1000g_eur_n_snps=ref_1000g_eur_n_snps,
            snp_positions_bp=positions,
            berisa_block_bounds_bp=berisa_block_bounds_bp,
            gene_xqtl_z_by_gene=gene_xqtl_z_by_gene,
            all_regional_genes_tested=all_regional_genes_tested,
            run_sensitivity_grid=run_sensitivity_grid,
            trait_dependence=eff_dep,
        )

    def run_locus(
        self,
        locus_id: str,
        z_matrix: np.ndarray,
        ld_matrix: np.ndarray,
        trait_names: Sequence[str] | None = None,
        snp_ids: Sequence[str] | None = None,
        ancestry_strata: Mapping[str, AncestryLocus] | None = None,
        *,
        ld_provenance: str = "empirical",
        primary_ancestry: str | None = None,
        window_mb: float | None = None,
        ref_1000g_eur_n_snps: int | None = None,
        snp_positions_bp: Sequence[int] | None = None,
        berisa_block_bounds_bp: tuple[int, int] | None = None,
        gene_xqtl_z_by_gene: Mapping[str, np.ndarray] | None = None,
        all_regional_genes_tested: bool | None = None,
        run_sensitivity_grid: bool = False,
        trait_dependence: TraitDependence | None = None,
        analysis_mode: str = "standard",
    ) -> LocusAuditReport:
        """Execute all five Enter-Coloc stages on a locus and record to the Merkle ledger."""
        Z = np.asarray(z_matrix, dtype=np.float64)
        R = np.asarray(ld_matrix, dtype=np.float64)
        K, P = Z.shape
        names = tuple(trait_names) if trait_names is not None else tuple(f"trait_{k}" for k in range(K))
        ids = tuple(snp_ids) if snp_ids is not None else tuple(f"rs{j}" for j in range(P))
        anc_label = primary_ancestry or (next(iter(ancestry_strata.keys())) if ancestry_strata else None)

        # Stage 3 / Governance Zero-Simulation Lock in production mode
        if self.production_mode:
            assert_empirical_ld_matrix(
                R,
                ancestry=anc_label or "UNSPECIFIED",
                ld_provenance=ld_provenance,
                production_mode=True,
            )

        # Stage 1A: Anti-Thinning Pre-Gate & LD QC Validation
        v_order_hash, mat_hash = compute_ld_hashes(R, ids)
        ld_source_type = (
            "simulation_synthetic"
            if ("synthetic" in ld_provenance.lower() or "ar1" in ld_provenance.lower())
            else "empirical_reference"
        )
        ld_prov_obj = LDProvenance(
            source_type=ld_source_type,
            reference_panel=ld_provenance,
            reference_version="unspecified",
            genome_build="unspecified",
            ancestry_label=anc_label or "UNSPECIFIED",
            variant_order_hash=v_order_hash,
            matrix_hash=mat_hash,
            reference_sample_count=0,
            verified=(ld_source_type == "empirical_reference"),
        )
        _R_checked, ld_val = validate_ld_matrix(
            R,
            expected_n_variants=P,
            provenance=ld_prov_obj,
        )

        thinning_audit: AntiThinningAudit | None = None
        thinning_flag = False
        if window_mb is not None or ref_1000g_eur_n_snps is not None:
            thinning_audit = check_locus_snp_density(
                P,
                window_mb=window_mb if window_mb is not None else 1.0,
                ref_1000g_eur_n_snps=ref_1000g_eur_n_snps,
                config=self.anti_thinning_config,
            )
            thinning_flag = thinning_audit.thinning_flag

        # Stage 1B: Schur-Kriging LD Pre-Audit & Weyl spectral floor
        weyl_cert = weyl_spectral_floor(R)
        stage1_audits: dict[str, LDPreAuditResult] = {}
        Z_clean = np.full_like(Z, np.nan, dtype=np.float64)

        for k, tname in enumerate(names):
            aud = schur_kriging_audit(Z[k], R, snp_ids=ids, config=self.ld_audit_config)
            stage1_audits[tname] = aud
            for j in range(P):
                if aud.lifted_z[j].is_observed:
                    Z_clean[k, j] = aud.lifted_z[j].unwrap()

        ld_audit_ok = bool(weyl_cert.passed and all(a.gram_schur_passed for a in stage1_audits.values()))

        # Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Subset Lattice
        stage2 = run_stage2_multiomics(Z_clean, R, trait_names=names)

        # Stage 3: Optional Multi-Ancestry CAT(0) Contraction & Subspace Decoupling
        stage3: Stage3AncestryResult | None = None
        if ancestry_strata:
            if self.production_mode:
                for anc, loc in ancestry_strata.items():
                    assert_empirical_ld_matrix(
                        loc.ld_matrix,
                        ancestry=anc,
                        ld_provenance=loc.ld_provenance,
                        production_mode=True,
                    )
            stage3 = run_stage3_multi_ancestry(ancestry_strata)

        # Stage 4: Paving-Certified Batched 3D Tensor Kernel
        lbf = wakefield_log_abf_from_z(Z_clean)
        lbf_4d = lbf[None, :, None, :]
        stage4 = run_batched_tensor_kernel(lbf_4d, ld_blocks=[R])

        # Stage 5A: Six-Method Consensus
        stage5 = run_six_method_concordance(
            Z_clean[0], Z_clean[1], R, coloc_threshold=self.coloc_threshold
        )

        # Stage 5B: Optional 4-window x 9-prior Sensitivity Grid
        sens_res: SensitivityGridResult | None = None
        if run_sensitivity_grid or snp_positions_bp is not None or self.production_mode:
            grid = WindowPriorSensitivityGrid(
                r_verifier=self.r_verifier,
                allow_exploratory_index_slices=(snp_positions_bp is None and not self.production_mode),
            )
            sens_res = grid.evaluate(
                Z_clean[0],
                Z_clean[1],
                positions_bp=snp_positions_bp,
                berisa_block_bounds_bp=berisa_block_bounds_bp,
                ld_matrix=R,
                snp_ids=ids,
            )

        # Epistemic missingness-preserving gate evaluation (NO silent `else 0.0`)
        pp_shared_lifted: Lifted[float] = stage2.global_lattice.pp_shared
        coloc_gate = evaluate_coloc_gate(
            pp_shared_lifted,
            threshold=self.coloc_threshold,
        )

        pp_h3_opt: float | None = sens_res.max_pp_h3_p12_1e5 if sens_res is not None else None
        ancestry_ok = not (stage3 is not None and stage3.certified_cv_clpp_sum.is_missing)

        finite_z0 = Z_clean[0][np.isfinite(Z_clean[0])]
        max_z_gwas_lifted: Lifted[float] = (
            Lifted.observed(float(np.max(np.abs(finite_z0))))
            if finite_z0.size > 0
            else Lifted.missing(MissingReason.ALL_SNPS_MISSING, "No finite GWAS Z-scores after Stage 1 audit.")
        )
        assoc_ok = bool(max_z_gwas_lifted.is_observed and max_z_gwas_lifted.unwrap() >= self.association_z_threshold)
        coloc_ok = bool(ancestry_ok and coloc_gate.state == DecisionState.PASS)

        max_pip_val: Lifted[float] = (
            Lifted.observed(float(np.max(stage2.sharepro.trait_pip[0])))
            if stage2.sharepro.trait_pip.size > 0
            else Lifted.missing(MissingReason.EMPTY_LOCUS, "No SharePro PIPs computed.")
        )
        if stage3 is not None and stage3.certified_cv_clpp_sum.is_observed and stage3.pooling.pooled_pip1.size > 0:
            pooled_max = float(np.max(stage3.pooling.pooled_pip1))
            if max_pip_val.is_observed:
                max_pip_val = Lifted.observed(max(max_pip_val.unwrap(), pooled_max))
            else:
                max_pip_val = Lifted.observed(pooled_max)
        finemap_ok = bool(max_pip_val.is_observed and max_pip_val.unwrap() >= self.finemap_pip_threshold)

        # Posterior support & seesaw diagnostics (Sections 9)
        pw_res = compute_coloc_abf(
            TraitSummary(trait_id=names[0], snp_ids=ids, z=Z_clean[0]),
            TraitSummary(trait_id=names[1], snp_ids=ids, z=Z_clean[1]),
        )
        posterior_support = compute_posterior_support(pw_res.pp_h3, pw_res.pp_h4)

        fin_0 = Z_clean[0][np.isfinite(Z_clean[0])]
        fin_1 = Z_clean[1][np.isfinite(Z_clean[1])] if K >= 2 else np.array([], dtype=np.float64)
        z_max_1 = float(np.max(np.abs(fin_0))) if fin_0.size > 0 else None
        z_max_2 = float(np.max(np.abs(fin_1))) if fin_1.size > 0 else None
        overlap_flagged = bool(
            trait_dependence is not None
            and trait_dependence.overlap_status in (
                DependenceStatus.KNOWN_SAMPLE_OVERLAP,
                DependenceStatus.KNOWN_CORRELATED_ERRORS,
            )
        )
        seesaw_diag = compute_seesaw_diagnostic(
            z_max_trait1=z_max_1,
            z_max_trait2=z_max_2,
            sample_overlap_flagged=overlap_flagged,
        )

        n_eff = max(int(finite_z0.size), 1)
        competing_pp = (
            stage2.global_lattice.max_competing_posterior.unwrap()
            if stage2.global_lattice.max_competing_posterior.is_observed
            else None
        )
        boundary_margin = compute_oai280b_boundary_margin(
            observed_score=pp_shared_lifted,
            threshold=self.coloc_threshold,
            n_effective_snps=n_eff,
            max_competing_posterior=competing_pp,
            sensitivity_grid=sens_res,
        )

        # Tier-1 Regional Verdict
        tier1_verdict = adjudicate_tier1_regional(
            sensitivity_grid=sens_res,
            pp_shared=pp_shared_lifted.unwrap() if pp_shared_lifted.is_observed else None,
            pp_h3=pp_h3_opt,
            thinning_flag=thinning_flag,
            coloc_threshold=self.coloc_threshold,
        )

        # Tier-2 Effector Verdict (all-gene xQTL + SMR-HEIDI across ±1 Mb)
        if gene_xqtl_z_by_gene:
            gene_pph4: dict[str, float | None] = {}
            gene_heidi: dict[str, float | None] = {}
            for gname, z_gene in gene_xqtl_z_by_gene.items():
                zg_arr = np.asarray(z_gene, dtype=np.float64)
                pw_g = compute_coloc_abf(
                    TraitSummary(trait_id=names[0], snp_ids=ids, z=Z_clean[0]),
                    TraitSummary(trait_id=gname, snp_ids=ids, z=zg_arr),
                )
                _smr_p, heidi_p_l, _nh, _hp = _run_smr_heidi(Z_clean[0], zg_arr, R)
                gene_pph4[gname] = pw_g.pp_h4.unwrap() if pw_g.pp_h4.is_observed else None
                gene_heidi[gname] = heidi_p_l.unwrap() if heidi_p_l.is_observed else None
            # Preserve backward compatibility if caller explicitly passed bool; fail closed if None
            panel_flag = all_regional_genes_tested if all_regional_genes_tested is not None else False
            tier2_verdict = adjudicate_tier2_effector(
                gene_coloc_pph4=gene_pph4,
                gene_heidi_p=gene_heidi,
                all_regional_genes_tested=panel_flag,
                coloc_threshold=self.coloc_threshold,
            )
        else:
            tier2_verdict = _default_unresolved_effector()

        tier = assign_evidence_tier(
            association_passed=assoc_ok,
            coloc_passed=coloc_ok,
            finemap_passed=finemap_ok,
            negative_control_passed=self.negative_control_passed,
            ld_audit_passed=ld_audit_ok,
            thinning_warning=thinning_flag,
            sensitivity_passed=sens_res.sensitivity_passed if sens_res is not None else None,
            pp_h3=pp_h3_opt,
        )

        # Never fabricate window_sensitivity_pass = True when sensitivity was not run
        win_sens_pass: bool | None = bool(sens_res.sensitivity_passed) if sens_res is not None else None

        # Multi-axis evidence object (Section 12)
        coloc_cfg = ColocConfiguration.UNRESOLVED
        if pp_h3_opt is not None and pp_h3_opt >= self.coloc_threshold:
            coloc_cfg = ColocConfiguration.DISTINCT_SIGNALS
        elif coloc_ok:
            coloc_cfg = ColocConfiguration.SHARED_SIGNAL
        elif pp_shared_lifted.is_missing:
            coloc_cfg = ColocConfiguration.UNRESOLVED

        if tier == EvidenceTier.H2_FINEMAP_COLOC:
            gen_ev = GeneticEvidence.FINEMAPPED_COLOCALIZED
        elif tier == EvidenceTier.H2_COLOC_ONLY:
            gen_ev = GeneticEvidence.COLOCALIZED
        elif tier == EvidenceTier.H2_FINEMAPPED:
            gen_ev = GeneticEvidence.FINEMAPPED
        elif assoc_ok:
            gen_ev = GeneticEvidence.ASSOCIATION
        else:
            gen_ev = GeneticEvidence.NO_ESTABLISHED_ASSOCIATION

        if not ld_audit_ok:
            aq = AnalysisQuality.LD_MISMATCH
        elif thinning_flag or not self.negative_control_passed:
            aq = AnalysisQuality.FAILED_QC
        elif seesaw_diag is not None and seesaw_diag.underpowered_warning:
            aq = AnalysisQuality.UNDERPOWERED
        elif win_sens_pass is None:
            aq = AnalysisQuality.INCOMPLETE
        else:
            aq = AnalysisQuality.VALID

        if tier2_verdict.status == EffectorStatus.TIER2_EFFECTOR_RESOLVED:
            eff_interp = EffectorInterpretation.SINGLE_SUPPORTED_CANDIDATE
        elif tier2_verdict.status == EffectorStatus.TIER2_EFFECTOR_AMBIGUOUS:
            eff_interp = EffectorInterpretation.MULTIPLE_CANDIDATES
        elif gene_xqtl_z_by_gene:
            eff_interp = (
                EffectorInterpretation.UNRESOLVED
                if tier2_verdict.panel_complete
                else EffectorInterpretation.INSUFFICIENT_PANEL
            )
        else:
            eff_interp = EffectorInterpretation.NOT_EVALUATED

        multi_axis = MultiAxisEvidence(
            configuration=coloc_cfg,
            genetic_evidence=gen_ev,
            analysis_quality=aq,
            effector_status=eff_interp,
            clinical_evidence=ClinicalEvidence.NO_CLINICAL_INFERENCE,
            bar_increment=BAR_INCREMENT,
        )

        dep = trait_dependence or TraitDependence(
            overlap_status=DependenceStatus.DEPENDENCE_UNKNOWN,
        )

        entry = self.ledger.append(
            locus_id=locus_id,
            payload={
                "evidence_tier": tier.value,
                "tier1_regional_verdict": tier1_verdict.value,
                "tier2_effector_verdict": tier2_verdict.label,
                "pp_shared": pp_shared_lifted.unwrap() if pp_shared_lifted.is_observed else None,
                "coloc_gate_state": coloc_gate.state.value,
                "thinning_flag": thinning_flag,
                "window_sensitivity_pass": win_sens_pass,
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
            backend_name="enter-coloc",
            backend_version=__version__,
            n_snps_harmonized=int(P),
            thinning_flag=thinning_flag,
            thinning_audit=thinning_audit,
            window_sensitivity_pass=win_sens_pass,
            sensitivity_grid=sens_res,
            tier1_regional_verdict=tier1_verdict,
            tier2_effector_verdict=tier2_verdict,
            coloc_gate=coloc_gate,
            multi_axis_evidence=multi_axis,
            posterior_support=posterior_support,
            seesaw_diagnostic=seesaw_diag,
            ld_validation=ld_val,
            trait_dependence=dep,
            primary_ancestry=anc_label,
            analysis_mode=analysis_mode,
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
    from enter_coloc._compat import ENTER_CORE_VERSION, HAS_ENTER_CORE, stratify_anchor_multitrait_coloc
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
