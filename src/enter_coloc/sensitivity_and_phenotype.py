"""COLOC-07 & COLOC-08: Prior robustness surfaces and molecular phenotype identity hierarchy.

Implements ENTER-SIS 2.0 Section 9.7 (COLOC-07) and Section 9.8 (COLOC-08):
- PriorRobustnessSurface: evaluates colocalization across a prespecified prior grid,
  reporting pp_h4_min, pp_h4_max, pp_h4_median, decision_stability, n_unique_variant_universes,
  n_eligible_models, n_failed_models, and prior_tipping_points.
- MolecularPhenotypeNode: explicit Gene -> Transcript -> Exon/Junction -> Protein hierarchy
  keeping splice-junction colocalization at junction level unless isoform attribution is verified.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np

from enter_coloc.stats.pairwise import compute_coloc_abf_from_log_bf
from enter_coloc.stats.priors import ColocPriors


@dataclass(frozen=True)
class PriorGridSpec:
    """Prespecified prior sensitivity grid configuration (COLOC-07)."""

    p1_values: tuple[float, ...] = (1e-5, 1e-4, 1e-3)
    p2_values: tuple[float, ...] = (1e-5, 1e-4, 1e-3)
    p12_values: tuple[float, ...] = (1e-6, 1e-5, 1e-4)
    decision_threshold: float = 0.75
    pp34_threshold: float = 0.50

    def __post_init__(self) -> None:
        for name in ("p1_values", "p2_values", "p12_values"):
            vals = getattr(self, name)
            if not vals:
                raise ValueError(f"{name} must be non-empty.")
            for v in vals:
                if not math.isfinite(float(v)) or not (0.0 < float(v) < 1.0):
                    raise ValueError(f"All values in {name} must lie in (0, 1); got {v!r}.")
        if not (0.0 < self.decision_threshold < 1.0):
            raise ValueError("decision_threshold must lie in (0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return {
            "p1_values": [float(v) for v in self.p1_values],
            "p2_values": [float(v) for v in self.p2_values],
            "p12_values": [float(v) for v in self.p12_values],
            "decision_threshold": float(self.decision_threshold),
            "pp34_threshold": float(self.pp34_threshold),
        }


@dataclass(frozen=True)
class PriorTippingPoint:
    """Prior boundary where the colocalization decision flips across adjacent grid values."""

    parameter: str
    lower_value: float
    upper_value: float
    pp_h4_lower: float
    pp_h4_upper: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "lower_value": float(self.lower_value),
            "upper_value": float(self.upper_value),
            "pp_h4_lower": float(self.pp_h4_lower),
            "pp_h4_upper": float(self.pp_h4_upper),
            "direction": self.direction,
        }


@dataclass(frozen=True)
class PriorRobustnessSurface:
    """COLOC-07 prior sensitivity diagnostic surface (never misrepresented as an independent posterior)."""

    pp_h4_min: float | None
    pp_h4_max: float | None
    pp_h4_median: float | None
    decision_stability: str
    n_unique_variant_universes: int
    n_eligible_models: int
    n_failed_models: int
    prior_tipping_points: tuple[PriorTippingPoint, ...] = field(default_factory=tuple)
    is_diagnostic_only: bool = True
    cells: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pp_h4_min": None if self.pp_h4_min is None else float(self.pp_h4_min),
            "pp_h4_max": None if self.pp_h4_max is None else float(self.pp_h4_max),
            "pp_h4_median": None if self.pp_h4_median is None else float(self.pp_h4_median),
            "decision_stability": self.decision_stability,
            "n_unique_variant_universes": int(self.n_unique_variant_universes),
            "n_eligible_models": int(self.n_eligible_models),
            "n_failed_models": int(self.n_failed_models),
            "prior_tipping_points": [tp.to_dict() for tp in self.prior_tipping_points],
            "is_diagnostic_only": bool(self.is_diagnostic_only),
            "cells": list(self.cells),
        }


def _variant_universe_digest(variant_ids: Sequence[str] | None, length: int) -> str:
    if variant_ids is not None:
        payload = "|".join(sorted(str(v) for v in variant_ids))
    else:
        payload = f"len:{length}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_prior_robustness_surface(
    log_bf1: np.ndarray,
    log_bf2: np.ndarray,
    *,
    grid: PriorGridSpec | None = None,
    variant_ids: Sequence[str] | None = None,
    variant_universe_digests: Sequence[str] | None = None,
    nominal_p1: float = 1e-4,
    nominal_p2: float = 1e-4,
    nominal_p12: float = 1e-5,
) -> PriorRobustnessSurface:
    """Compute a COLOC-07 PriorRobustnessSurface over a prespecified prior grid."""
    spec = grid if grid is not None else PriorGridSpec()
    a = np.asarray(log_bf1, dtype=np.float64)
    b = np.asarray(log_bf2, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("log_bf1 and log_bf2 must be 1D arrays of equal length.")

    if variant_universe_digests is not None and len(variant_universe_digests) > 0:
        unique_universes = len(set(variant_universe_digests))
    else:
        unique_universes = 1 if a.size > 0 else 0

    pp_h4_vals: list[float] = []
    cells: list[dict[str, Any]] = []
    n_eligible = 0
    n_failed = 0

    for p1 in sorted(spec.p1_values):
        for p2 in sorted(spec.p2_values):
            for p12 in sorted(spec.p12_values):
                if p12 > min(p1, p2):
                    n_failed += 1
                    cells.append(
                        {
                            "p1": float(p1),
                            "p2": float(p2),
                            "p12": float(p12),
                            "eligible": False,
                            "reason": "INVALID_PRIOR_ORDERING(p12>min(p1,p2))",
                        }
                    )
                    continue
                res = compute_coloc_abf_from_log_bf(
                    a,
                    b,
                    priors=ColocPriors(p1=p1, p2=p2, p12=p12),
                )
                if res.pp_h4.is_missing or res.pp_h3.is_missing:
                    n_failed += 1
                    cells.append(
                        {
                            "p1": float(p1),
                            "p2": float(p2),
                            "p12": float(p12),
                            "eligible": False,
                            "reason": "INSUFFICIENT_SHARED_SNPS",
                        }
                    )
                    continue

                pp4 = res.pp_h4.unwrap()
                pp3 = res.pp_h3.unwrap()
                pp34 = pp3 + pp4
                passed = bool(pp4 >= spec.decision_threshold and pp34 >= spec.pp34_threshold)
                n_eligible += 1
                pp_h4_vals.append(pp4)
                cells.append(
                    {
                        "p1": float(p1),
                        "p2": float(p2),
                        "p12": float(p12),
                        "eligible": True,
                        "pp_h3": float(pp3),
                        "pp_h4": float(pp4),
                        "pp34": float(pp34),
                        "passes_threshold": passed,
                        "universe_digest": _variant_universe_digest(variant_ids, int(a.size)),
                    }
                )

    if n_eligible == 0:
        return PriorRobustnessSurface(
            pp_h4_min=None,
            pp_h4_max=None,
            pp_h4_median=None,
            decision_stability="NO_ELIGIBLE_MODELS",
            n_unique_variant_universes=unique_universes,
            n_eligible_models=0,
            n_failed_models=n_failed,
            prior_tipping_points=(),
            is_diagnostic_only=True,
            cells=tuple(cells),
        )

    arr = np.asarray(pp_h4_vals, dtype=np.float64)
    pp_min = float(np.min(arr))
    pp_max = float(np.max(arr))
    pp_med = float(np.median(arr))

    passes = [bool(c["passes_threshold"]) for c in cells if c["eligible"]]
    if all(passes):
        stability = "STABLE_PASS"
    elif not any(passes):
        stability = "STABLE_FAIL"
    else:
        stability = "PRIOR_SENSITIVE"

    tipping: list[PriorTippingPoint] = []
    # Sweep 1D slices along p12, p1, p2 holding the other two near nominal values
    closest_p1 = min(spec.p1_values, key=lambda x: abs(x - nominal_p1))
    closest_p2 = min(spec.p2_values, key=lambda x: abs(x - nominal_p2))
    closest_p12 = min(spec.p12_values, key=lambda x: abs(x - nominal_p12))

    def _scan_slice(param: str, slice_cells: list[dict[str, Any]]) -> None:
        ordered = sorted(slice_cells, key=lambda c: float(c[param]))
        for left, right in zip(ordered[:-1], ordered[1:]):
            p_left = bool(left["passes_threshold"])
            p_right = bool(right["passes_threshold"])
            if p_left != p_right:
                direction = "CROSSES_ABOVE" if p_right else "CROSSES_BELOW"
                tipping.append(
                    PriorTippingPoint(
                        parameter=param,
                        lower_value=float(left[param]),
                        upper_value=float(right[param]),
                        pp_h4_lower=float(left["pp_h4"]),
                        pp_h4_upper=float(right["pp_h4"]),
                        direction=direction,
                    )
                )

    eligible_cells = [c for c in cells if c["eligible"]]
    _scan_slice("p12", [c for c in eligible_cells if c["p1"] == closest_p1 and c["p2"] == closest_p2])
    _scan_slice("p1", [c for c in eligible_cells if c["p2"] == closest_p2 and c["p12"] == closest_p12])
    _scan_slice("p2", [c for c in eligible_cells if c["p1"] == closest_p1 and c["p12"] == closest_p12])

    return PriorRobustnessSurface(
        pp_h4_min=pp_min,
        pp_h4_max=pp_max,
        pp_h4_median=pp_med,
        decision_stability=stability,
        n_unique_variant_universes=unique_universes,
        n_eligible_models=n_eligible,
        n_failed_models=n_failed,
        prior_tipping_points=tuple(tipping),
        is_diagnostic_only=True,
        cells=tuple(cells),
    )


class MolecularPhenotypeLevel(str, Enum):
    """COLOC-08 hierarchical molecular phenotype levels: Gene -> Transcript -> Exon/Junction -> Protein."""

    GENE = "Gene"
    TRANSCRIPT = "Transcript"
    EXON = "Exon"
    JUNCTION = "Junction"
    PROTEIN = "Protein"


@dataclass(frozen=True)
class MolecularPhenotypeNode:
    """COLOC-08 molecular phenotype graph node preserving junction vs isoform/gene/protein identity."""

    node_id: str
    level: MolecularPhenotypeLevel
    gene_id: str
    gene_symbol: str
    transcript_id: str | None = None
    exon_or_junction_id: str | None = None
    protein_id: str | None = None
    parent_id: str | None = None
    quantification_method: str = "unknown"
    isoform_attribution_verified: bool = False
    children: tuple["MolecularPhenotypeNode", ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be non-empty.")
        if not self.gene_id:
            raise ValueError("gene_id must be non-empty.")
        if self.level in (MolecularPhenotypeLevel.EXON, MolecularPhenotypeLevel.JUNCTION) and not self.exon_or_junction_id:
            raise ValueError(f"{self.level.value} node must specify exon_or_junction_id.")
        if self.level == MolecularPhenotypeLevel.TRANSCRIPT and not self.transcript_id:
            raise ValueError("Transcript node must specify transcript_id.")
        if self.level == MolecularPhenotypeLevel.PROTEIN and not self.protein_id:
            raise ValueError("Protein node must specify protein_id.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level.value,
            "gene_id": self.gene_id,
            "gene_symbol": self.gene_symbol,
            "transcript_id": self.transcript_id,
            "exon_or_junction_id": self.exon_or_junction_id,
            "protein_id": self.protein_id,
            "parent_id": self.parent_id,
            "quantification_method": self.quantification_method,
            "isoform_attribution_verified": bool(self.isoform_attribution_verified),
            "children": [c.to_dict() for c in self.children],
        }


@dataclass(frozen=True)
class MolecularAttributionResult:
    """Result of resolving permissible attribution level for a molecular phenotype colocalization."""

    source_node: MolecularPhenotypeNode
    attributed_level: MolecularPhenotypeLevel
    attributed_id: str
    gene_level_promotion_allowed: bool
    protein_level_promotion_allowed: bool
    status: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_node": self.source_node.to_dict(),
            "attributed_level": self.attributed_level.value,
            "attributed_id": self.attributed_id,
            "gene_level_promotion_allowed": bool(self.gene_level_promotion_allowed),
            "protein_level_promotion_allowed": bool(self.protein_level_promotion_allowed),
            "status": self.status,
            "rationale": self.rationale,
        }


def resolve_molecular_phenotype_attribution(
    node: MolecularPhenotypeNode,
) -> MolecularAttributionResult:
    """Resolve the highest scientifically valid attribution level for a molecular phenotype (COLOC-08).

    Enforces that splice-junction or exon-level sQTL colocalization remains at junction/exon level
    unless isoform attribution to a specific transcript is independently verified (e.g. IL1RL1 sQTL).
    """
    if node.level in (MolecularPhenotypeLevel.JUNCTION, MolecularPhenotypeLevel.EXON):
        if node.isoform_attribution_verified and node.transcript_id is not None:
            return MolecularAttributionResult(
                source_node=node,
                attributed_level=MolecularPhenotypeLevel.TRANSCRIPT,
                attributed_id=node.transcript_id,
                gene_level_promotion_allowed=False,
                protein_level_promotion_allowed=False,
                status="ISOFORM_VERIFIED",
                rationale=(
                    f"{node.level.value} {node.exon_or_junction_id} has verified isoform attribution "
                    f"to transcript {node.transcript_id}; protein/intervention direction remains unverified."
                ),
            )
        return MolecularAttributionResult(
            source_node=node,
            attributed_level=node.level,
            attributed_id=str(node.exon_or_junction_id),
            gene_level_promotion_allowed=False,
            protein_level_promotion_allowed=False,
            status="JUNCTION_LEVEL_ONLY" if node.level == MolecularPhenotypeLevel.JUNCTION else "EXON_LEVEL_ONLY",
            rationale=(
                f"{node.level.value} {node.exon_or_junction_id} ({node.gene_symbol}) retained at "
                f"{node.level.value.lower()} level; isoform attribution is not verified (COLOC-08)."
            ),
        )

    if node.level == MolecularPhenotypeLevel.TRANSCRIPT:
        return MolecularAttributionResult(
            source_node=node,
            attributed_level=MolecularPhenotypeLevel.TRANSCRIPT,
            attributed_id=str(node.transcript_id),
            gene_level_promotion_allowed=bool(node.isoform_attribution_verified),
            protein_level_promotion_allowed=False,
            status="TRANSCRIPT_LEVEL",
            rationale=(
                f"Transcript-level phenotype {node.transcript_id} ({node.gene_symbol}); "
                "protein activity is not directly implied (ESI-008)."
            ),
        )

    if node.level == MolecularPhenotypeLevel.GENE:
        return MolecularAttributionResult(
            source_node=node,
            attributed_level=MolecularPhenotypeLevel.GENE,
            attributed_id=node.gene_id,
            gene_level_promotion_allowed=True,
            protein_level_promotion_allowed=False,
            status="GENE_LEVEL",
            rationale=(
                f"Gene-level expression phenotype {node.gene_id} ({node.gene_symbol}); "
                "transcript abundance does not establish protein activity (ESI-008)."
            ),
        )

    return MolecularAttributionResult(
        source_node=node,
        attributed_level=MolecularPhenotypeLevel.PROTEIN,
        attributed_id=str(node.protein_id),
        gene_level_promotion_allowed=True,
        protein_level_promotion_allowed=True,
        status="PROTEIN_LEVEL",
        rationale=f"Direct protein-level phenotype {node.protein_id} ({node.gene_symbol}).",
    )
