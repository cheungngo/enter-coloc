"""Hierarchical molecular effector adjudication and strict palindromic allele harmonization (enter-coloc v2.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from enter_coloc.types.lifted import Lifted, MissingReason


class MolecularEvidenceKind(str, Enum):
    """Distinguishes marginal QTL summary stats from prediction weights and annotations."""

    MARGINAL_EQTL = "MARGINAL_EQTL"
    MARGINAL_SQTL = "MARGINAL_SQTL"
    MARGINAL_PQTL = "MARGINAL_PQTL"
    PREDICTION_WEIGHT = "PREDICTION_WEIGHT"
    LEAD_ONLY_ASSOCIATION = "LEAD_ONLY_ASSOCIATION"
    CELL_TYPE_ANNOTATION = "CELL_TYPE_ANNOTATION"


_ABF_ELIGIBLE: frozenset[MolecularEvidenceKind] = frozenset(
    {
        MolecularEvidenceKind.MARGINAL_EQTL,
        MolecularEvidenceKind.MARGINAL_SQTL,
        MolecularEvidenceKind.MARGINAL_PQTL,
    }
)


@dataclass(frozen=True)
class EffectorAdjudicationResult:
    """Hierarchical molecular effector verdict preventing premature causal claims."""

    gene_id: str
    evidence_kind: MolecularEvidenceKind
    eligible_for_abf_smr_heidi: bool
    verdict: str
    flags: tuple[str, ...] = ()


def adjudicate_molecular_effector(
    gene_id: str,
    *,
    evidence_kind: MolecularEvidenceKind,
    has_marginal_se: bool,
    regional_robustness_met: bool,
    same_signal_verified: bool,
    smr_p: Lifted[float],
    coloc_h4_trait1: Lifted[float],
    coloc_h4_trait2: Lifted[float],
    heidi_p_trait1: Lifted[float],
    heidi_p_trait2: Lifted[float],
    smr_alpha: float = 0.05,
    h4_threshold: float = 0.80,
    heidi_threshold: float = 0.05,
) -> EffectorAdjudicationResult:
    """Enforce molecular evidence provenance and hierarchical effector gating (E097-10).

    Prediction weights without marginal SE and cell-type annotations are ineligible
    for Wakefield ABF, SMR, or HEIDI inference. Passing candidates are labelled
    ``EFFECTOR_CANDIDATE`` (never automatically resolved causal effectors).
    """
    flags: list[str] = []
    eligible = (evidence_kind in _ABF_ELIGIBLE) and has_marginal_se
    if not eligible:
        flags.append(f"INELIGIBLE_MOLECULAR_KIND:{evidence_kind.value}")
        return EffectorAdjudicationResult(
            gene_id=gene_id,
            evidence_kind=evidence_kind,
            eligible_for_abf_smr_heidi=False,
            verdict="DIRECTIONAL_ANNOTATION_ONLY",
            flags=tuple(flags),
        )

    if not regional_robustness_met:
        flags.append("REGIONAL_ROBUSTNESS_NOT_MET")
        return EffectorAdjudicationResult(
            gene_id=gene_id,
            evidence_kind=evidence_kind,
            eligible_for_abf_smr_heidi=True,
            verdict="EFFECTOR_UNRESOLVED",
            flags=tuple(flags),
        )

    if not same_signal_verified:
        flags.append("SIGNAL_COMPATIBILITY_UNVERIFIED")
        return EffectorAdjudicationResult(
            gene_id=gene_id,
            evidence_kind=evidence_kind,
            eligible_for_abf_smr_heidi=True,
            verdict="EFFECTOR_UNRESOLVED",
            flags=tuple(flags),
        )

    if (
        smr_p.is_missing
        or coloc_h4_trait1.is_missing
        or coloc_h4_trait2.is_missing
        or heidi_p_trait1.is_missing
        or heidi_p_trait2.is_missing
    ):
        flags.append("INCOMPLETE_MOLECULAR_EVIDENCE")
        return EffectorAdjudicationResult(
            gene_id=gene_id,
            evidence_kind=evidence_kind,
            eligible_for_abf_smr_heidi=True,
            verdict="EFFECTOR_UNRESOLVED",
            flags=tuple(flags),
        )

    passed = (
        float(smr_p.unwrap()) < smr_alpha
        and float(coloc_h4_trait1.unwrap()) >= h4_threshold
        and float(coloc_h4_trait2.unwrap()) >= h4_threshold
        and float(heidi_p_trait1.unwrap()) >= heidi_threshold
        and float(heidi_p_trait2.unwrap()) >= heidi_threshold
    )
    return EffectorAdjudicationResult(
        gene_id=gene_id,
        evidence_kind=evidence_kind,
        eligible_for_abf_smr_heidi=True,
        verdict="EFFECTOR_CANDIDATE" if passed else "EFFECTOR_NOT_SUPPORTED",
        flags=tuple(flags),
    )


_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def orient_allele_sign_strict(
    ref_a1: str,
    ref_a2: str,
    gwas_a1: str,
    gwas_a2: str,
    *,
    ref_eaf: float | None = None,
    gwas_eaf: float | None = None,
    palindromic_maf_ambiguous_band: tuple[float, float] = (0.42, 0.58),
    eaf_tol: float = 0.15,
) -> Lifted[float]:
    """Strictly orient GWAS effect sign to reference A1 without defaulting unresolved alleles to +1.0.

    Correctly handles palindromic allele-order swaps:
    Ref A/T (EAF=0.20) vs GWAS T/A (EAF=0.80) -> -1.0 (GWAS A1='T' is ref A2, so effect flips).
    Ref A/T (EAF=0.20) vs GWAS T/A (EAF=0.20) -> +1.0 (strand-flipped A->T with matching EAF).
    Ambiguous or missing EAF on palindromic SNPs -> Lifted.missing(PALINDROMIC_DROPPED).
    """
    ra1, ra2 = ref_a1.strip().upper(), ref_a2.strip().upper()
    ga1, ga2 = gwas_a1.strip().upper(), gwas_a2.strip().upper()
    if not ({ra1, ra2} <= {"A", "C", "G", "T"} and {ga1, ga2} <= {"A", "C", "G", "T"}):
        return Lifted.missing(MissingReason.ALLELE_UNRESOLVED)

    is_pal = (_COMPLEMENT.get(ra1) == ra2)
    if is_pal:
        if {ra1, ra2} != {ga1, ga2}:
            return Lifted.missing(MissingReason.ALLELE_UNRESOLVED)
        if ref_eaf is None or gwas_eaf is None or not (math.isfinite(ref_eaf) and math.isfinite(gwas_eaf)):
            return Lifted.missing(MissingReason.PALINDROMIC_DROPPED)
        lo, hi = palindromic_maf_ambiguous_band
        if (lo <= ref_eaf <= hi) or (lo <= gwas_eaf <= hi):
            return Lifted.missing(MissingReason.PALINDROMIC_DROPPED)
        same_freq = abs(ref_eaf - gwas_eaf) <= eaf_tol
        comp_freq = abs(ref_eaf - (1.0 - gwas_eaf)) <= eaf_tol
        if same_freq and not comp_freq:
            return Lifted.observed(1.0)
        if comp_freq and not same_freq:
            return Lifted.observed(-1.0)
        return Lifted.missing(MissingReason.PALINDROMIC_DROPPED)

    if ra1 == ga1 and ra2 == ga2:
        return Lifted.observed(1.0)
    if ra1 == ga2 and ra2 == ga1:
        return Lifted.observed(-1.0)
    cra1, cra2 = _COMPLEMENT[ra1], _COMPLEMENT[ra2]
    if cra1 == ga1 and cra2 == ga2:
        return Lifted.observed(1.0)
    if cra1 == ga2 and cra2 == ga1:
        return Lifted.observed(-1.0)
    return Lifted.missing(MissingReason.ALLELE_UNRESOLVED)
