"""Multi-axis evidence governance, partial-order lattice (Oai280-C), structured GateDecisions, and BAR_INCREMENT = 0 lock.

Standing Ledger Lock (Dual-Ledger-DM-Mind-Obs-A/B):
    BAR_INCREMENT = 0 is a structural invariant. Genetic colocalization evidence
    never increments clinical efficacy claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

# Structural standing lock: genetic colocalization never implies clinical efficacy.
BAR_INCREMENT: Final[int] = 0


class DecisionState(str, Enum):
    """Structured four-valued gate decision replacing bare Booleans."""

    PASS = "pass"
    FAIL = "fail"
    UNRESOLVED = "unresolved"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class GateDecision:
    """Auditable structured gate decision preserving missing/unresolved states."""

    gate_id: str
    state: DecisionState
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "state": self.state.value,
            "reason_codes": list(self.reason_codes),
            "evidence_refs": list(self.evidence_refs),
        }


class ColocConfiguration(str, Enum):
    """Axis A: Statistical colocalization configuration (separated from evidence tiers)."""

    GLOBAL_NULL = "global_null"
    TRAIT1_ONLY = "trait1_only"
    TRAIT2_ONLY = "trait2_only"
    DISTINCT_SIGNALS = "distinct_signals"
    SHARED_SIGNAL = "shared_signal"
    PARTIAL_SHARING = "partial_sharing"
    UNRESOLVED = "unresolved"


class GeneticEvidence(str, Enum):
    """Axis B: Partial-order genetic evidence classification.

    Partial order E = (a, c, f):
        H0 < H1 < {H2_COLOC_ONLY, H2_FINEMAPPED} < H2_FINEMAP_COLOC
    where H2_COLOC_ONLY and H2_FINEMAPPED are strictly incomparable.
    """

    NO_ESTABLISHED_ASSOCIATION = "H0"
    ASSOCIATION = "H1"
    COLOCALIZED = "H2_COLOC_ONLY"
    FINEMAPPED = "H2_FINEMAPPED"
    FINEMAPPED_COLOCALIZED = "H2_FINEMAP_COLOC"

    @property
    def components(self) -> tuple[int, int, int]:
        return _GENETIC_COMPONENTS[self]


_GENETIC_COMPONENTS: Final[dict[GeneticEvidence, tuple[int, int, int]]] = {
    GeneticEvidence.NO_ESTABLISHED_ASSOCIATION: (0, 0, 0),
    GeneticEvidence.ASSOCIATION: (1, 0, 0),
    GeneticEvidence.COLOCALIZED: (1, 1, 0),
    GeneticEvidence.FINEMAPPED: (1, 0, 1),
    GeneticEvidence.FINEMAPPED_COLOCALIZED: (1, 1, 1),
}


def is_evidence_leq(a: GeneticEvidence, b: GeneticEvidence) -> bool:
    """Return True iff a <= b in the partial order (a_assoc <= b_assoc, a_coloc <= b_coloc, a_fm <= b_fm)."""
    ca = a.components
    cb = b.components
    return ca[0] <= cb[0] and ca[1] <= cb[1] and ca[2] <= cb[2]


def are_evidence_incomparable(a: GeneticEvidence, b: GeneticEvidence) -> bool:
    """Return True iff neither a <= b nor b <= a in the evidence partial order."""
    return (not is_evidence_leq(a, b)) and (not is_evidence_leq(b, a))


class AnalysisQuality(str, Enum):
    """Axis C: Statistical and QC quality of the analysis."""

    VALID = "valid"
    UNDERPOWERED = "underpowered"
    INCOMPLETE = "incomplete"
    LD_MISMATCH = "ld_mismatch"
    APPROXIMATE = "approximate"
    FAILED_QC = "failed_qc"


class EffectorInterpretation(str, Enum):
    """Axis D: Effector-gene interpretation separating candidate support from causal proof."""

    NOT_EVALUATED = "not_evaluated"
    UNRESOLVED = "unresolved"
    MULTIPLE_CANDIDATES = "multiple_candidates"
    SINGLE_SUPPORTED_CANDIDATE = "single_supported_candidate"
    INSUFFICIENT_PANEL = "insufficient_panel"


class ClinicalEvidence(str, Enum):
    """Axis E: Clinical evidence axis (locked to no clinical inference from genetics alone)."""

    NOT_EVALUATED = "not_evaluated"
    NO_CLINICAL_INFERENCE = "no_clinical_inference"


@dataclass(frozen=True)
class MultiAxisEvidence:
    """Five-axis structured evidentiary record separating statistical, genetic, QC, effector, and clinical axes."""

    configuration: ColocConfiguration
    genetic_evidence: GeneticEvidence
    analysis_quality: AnalysisQuality
    effector_status: EffectorInterpretation
    clinical_evidence: ClinicalEvidence = ClinicalEvidence.NO_CLINICAL_INFERENCE
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        assert_bar_increment_zero()
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain strictly 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "configuration": self.configuration.value,
            "genetic_evidence": self.genetic_evidence.value,
            "analysis_quality": self.analysis_quality.value,
            "effector_status": self.effector_status.value,
            "clinical_evidence": self.clinical_evidence.value,
            "bar_increment": self.bar_increment,
        }


class EvidenceTier(str, Enum):
    """Monotonic evidence tier lattice per Oai280-C (+ v1.2.0 H3 distinct-signals flag)."""

    H0 = "H0"
    H1 = "H1"
    H3_DISTINCT_SIGNALS_IN_LD = "H3_DISTINCT_SIGNALS_IN_LD"
    H2_COLOC_ONLY = "H2_COLOC_ONLY"
    H2_FINEMAPPED = "H2_FINEMAPPED"
    H2_FINEMAP_COLOC = "H2_FINEMAP_COLOC"

    @property
    def rank(self) -> int:
        return _TIER_RANK[self]

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank <= other.rank


_TIER_RANK: Final[dict[EvidenceTier, int]] = {
    EvidenceTier.H0: 0,
    EvidenceTier.H1: 1,
    EvidenceTier.H3_DISTINCT_SIGNALS_IN_LD: 1,
    EvidenceTier.H2_COLOC_ONLY: 2,
    EvidenceTier.H2_FINEMAPPED: 2,
    EvidenceTier.H2_FINEMAP_COLOC: 3,
}


class RegionalVerdict(str, Enum):
    """Tier-1 regional trait-to-trait colocalization verdict."""

    TIER1_REGIONAL_CERTIFIED = "TIER1_REGIONAL_CERTIFIED"
    TIER1_H3_DISTINCT_SIGNALS = "TIER1_H3_DISTINCT_SIGNALS"
    TIER1_UNRESOLVED = "TIER1_UNRESOLVED"


class EffectorStatus(str, Enum):
    """Tier-2 causal effector gene verdict status."""

    TIER2_EFFECTOR_RESOLVED = "TIER2_EFFECTOR_RESOLVED"
    TIER2_EFFECTOR_AMBIGUOUS = "TIER2_EFFECTOR_AMBIGUOUS"
    TIER2_EFFECTOR_UNRESOLVED = "TIER2_EFFECTOR_UNRESOLVED"


@dataclass(frozen=True)
class EffectorVerdict:
    """Tier-2 causal effector gene adjudication across protein-coding genes in ±1 Mb."""

    status: EffectorStatus
    effector_gene: str | None
    tested_genes: tuple[str, ...]
    passing_genes: tuple[str, ...]
    heidi_p_by_gene: dict[str, float | None]
    all_regional_genes_tested: bool
    detail: str = ""
    expected_genes: int | None = None
    missing_genes: int | None = None
    panel_complete: bool = False
    causal_effector_established: bool = False
    interpretation: EffectorInterpretation = EffectorInterpretation.UNRESOLVED

    @property
    def label(self) -> str:
        if self.status == EffectorStatus.TIER2_EFFECTOR_RESOLVED and self.effector_gene:
            return f"TIER2_EFFECTOR_RESOLVED({self.effector_gene})"
        return self.status.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "effector_status": self.interpretation.value,
            "label": self.label,
            "effector_gene": self.effector_gene,
            "expected_genes": self.expected_genes,
            "tested_genes": list(self.tested_genes),
            "missing_genes": self.missing_genes,
            "panel_complete": bool(self.panel_complete),
            "causal_effector_established": bool(self.causal_effector_established),
            "passing_genes": list(self.passing_genes),
            "heidi_p_by_gene": dict(self.heidi_p_by_gene),
            "all_regional_genes_tested": bool(self.all_regional_genes_tested),
            "detail": self.detail,
        }


class PolarityCone(str, Enum):
    """Biological sign-cone separation per Pos-Split-A / XI-E-Cone-A."""

    CONCORDANT_POSITIVE = "concordant_positive"
    CONCORDANT_NEGATIVE = "concordant_negative"
    DISCORDANT = "discordant"
    NULL_CONE = "null_cone"


def assert_bar_increment_zero() -> None:
    """Runtime guard asserting the structural BAR_INCREMENT == 0 lock."""
    if BAR_INCREMENT != 0:
        raise RuntimeError(f"Standing lock violation: BAR_INCREMENT={BAR_INCREMENT} != 0.")
