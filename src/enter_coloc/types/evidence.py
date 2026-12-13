"""Evidence tier lattice (Oai280-C), Polarity Cones (Pos-Split-A), Tier-1/Tier-2 verdicts, and BAR_INCREMENT = 0 lock.

Standing Ledger Lock (Dual-Ledger-DM-Mind-Obs-A/B):
    BAR_INCREMENT = 0 is a structural invariant. Genetic colocalization evidence
    never increments clinical efficacy claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

# Structural standing lock: genetic colocalization never implies clinical efficacy.
BAR_INCREMENT: Final[int] = 0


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
    """Tier-1 regional trait-to-trait colocalization verdict (v1.2.0)."""

    TIER1_REGIONAL_CERTIFIED = "TIER1_REGIONAL_CERTIFIED"
    TIER1_H3_DISTINCT_SIGNALS = "TIER1_H3_DISTINCT_SIGNALS"
    TIER1_UNRESOLVED = "TIER1_UNRESOLVED"


class EffectorStatus(str, Enum):
    """Tier-2 causal effector gene verdict status (v1.2.0)."""

    TIER2_EFFECTOR_RESOLVED = "TIER2_EFFECTOR_RESOLVED"
    TIER2_EFFECTOR_AMBIGUOUS = "TIER2_EFFECTOR_AMBIGUOUS"
    TIER2_EFFECTOR_UNRESOLVED = "TIER2_EFFECTOR_UNRESOLVED"


@dataclass(frozen=True)
class EffectorVerdict:
    """Tier-2 causal effector gene adjudication across all protein-coding genes in ±1 Mb."""

    status: EffectorStatus
    effector_gene: str | None
    tested_genes: tuple[str, ...]
    passing_genes: tuple[str, ...]
    heidi_p_by_gene: dict[str, float | None]
    all_regional_genes_tested: bool
    detail: str = ""

    @property
    def label(self) -> str:
        if self.status == EffectorStatus.TIER2_EFFECTOR_RESOLVED and self.effector_gene:
            return f"TIER2_EFFECTOR_RESOLVED({self.effector_gene})"
        return self.status.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "label": self.label,
            "effector_gene": self.effector_gene,
            "tested_genes": list(self.tested_genes),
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
