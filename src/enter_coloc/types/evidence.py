"""Evidence tier lattice (Oai280-C), Polarity Cones (Pos-Split-A), and BAR_INCREMENT = 0 lock.

Standing Ledger Lock (Dual-Ledger-DM-Mind-Obs-A/B):
    BAR_INCREMENT = 0 is a structural invariant. Genetic colocalization evidence
    never increments clinical efficacy claims.
"""

from __future__ import annotations

from enum import Enum
from typing import Final

# Structural standing lock: genetic colocalization never implies clinical efficacy.
BAR_INCREMENT: Final[int] = 0


class EvidenceTier(str, Enum):
    """Monotonic evidence tier lattice per Oai280-C."""

    H0 = "H0"
    H1 = "H1"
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
    EvidenceTier.H2_COLOC_ONLY: 2,
    EvidenceTier.H2_FINEMAPPED: 2,
    EvidenceTier.H2_FINEMAP_COLOC: 3,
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
