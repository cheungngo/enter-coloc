"""Canonical VariantKey and HarmonizedLocus objects (Plan Section 12).

Ensures harmonization is directly connected to statistical execution so the audit
describes the exact variant universe consumed by every downstream engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from enter_coloc.ld.validation import LDProvenance
from enter_coloc.types.dependence import TraitDependence


@dataclass(frozen=True)
class VariantKey:
    """Canonical variant identity independent of rsID drift: build:chr:pos:ref:alt."""

    genome_build: str
    chromosome: str
    position: int
    reference: str
    alternate: str
    rsid: str | None = None

    @property
    def canonical_id(self) -> str:
        return f"{self.genome_build}:{self.chromosome}:{self.position}:{self.reference.upper()}:{self.alternate.upper()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "genome_build": self.genome_build,
            "chromosome": self.chromosome,
            "position": int(self.position),
            "reference": self.reference.upper(),
            "alternate": self.alternate.upper(),
            "rsid": self.rsid,
        }


@dataclass(frozen=True)
class InputProvenance:
    """Provenance record for a HarmonizedLocus."""

    analysis_mode: str = "production"  # "production", "simulation", "demo"
    ld_provenance: LDProvenance | None = None
    trait_dependence: TraitDependence = field(default_factory=TraitDependence)
    source_files: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_mode": self.analysis_mode,
            "ld_provenance": self.ld_provenance.to_dict() if self.ld_provenance is not None else None,
            "trait_dependence": self.trait_dependence.to_dict(),
            "source_files": list(self.source_files),
        }


@dataclass(frozen=True)
class HarmonizedLocus:
    """Canonical immutable harmonized locus passed directly to statistical engines."""

    locus_id: str
    genome_build: str
    variant_keys: tuple[VariantKey, ...]
    trait_names: tuple[str, ...]
    z_scores: np.ndarray
    observed_mask: np.ndarray
    beta: np.ndarray | None = None
    standard_error: np.ndarray | None = None
    ld_matrix: np.ndarray | None = None
    exclusions_by_reason: Mapping[str, int] = field(default_factory=dict)
    n_input_variants: int | None = None
    provenance: InputProvenance = field(default_factory=InputProvenance)

    def __post_init__(self) -> None:
        Z = np.asarray(self.z_scores, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("z_scores must be 2D of shape (K, M).")
        K, M = Z.shape
        if len(self.trait_names) != K:
            raise ValueError("trait_names length must match z_scores rows.")
        if len(self.variant_keys) != M:
            raise ValueError("variant_keys length must match z_scores columns.")
        if self.ld_matrix is not None and np.asarray(self.ld_matrix).shape != (M, M):
            raise ValueError("ld_matrix shape must match (M, M).")

    @property
    def snp_ids(self) -> tuple[str, ...]:
        return tuple(v.rsid or v.canonical_id for v in self.variant_keys)

    @property
    def positions_bp(self) -> tuple[int, ...]:
        return tuple(int(v.position) for v in self.variant_keys)

    def audit_summary(self) -> dict[str, Any]:
        n_harm = len(self.variant_keys)
        n_in = int(self.n_input_variants) if self.n_input_variants is not None else n_harm + sum(self.exclusions_by_reason.values())
        return {
            "locus_id": self.locus_id,
            "genome_build": self.genome_build,
            "n_input": n_in,
            "n_harmonized": n_harm,
            "n_excluded": max(n_in - n_harm, 0),
            "exclusions_by_reason": dict(self.exclusions_by_reason),
            "provenance": self.provenance.to_dict(),
        }
