"""Mandatory LD matrix validation, provenance, and explicit repair history (Plan Sections 11 & 14)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class LDProvenance:
    """Explicit empirical LD reference provenance (never defaulted to 'empirical' silently)."""

    source_type: str  # "empirical_reference", "simulation_synthetic", "unknown"
    reference_panel: str
    reference_version: str
    genome_build: str
    ancestry_label: str
    variant_order_hash: str
    matrix_hash: str
    reference_sample_count: int
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "reference_panel": self.reference_panel,
            "reference_version": self.reference_version,
            "genome_build": self.genome_build,
            "ancestry_label": self.ancestry_label,
            "variant_order_hash": self.variant_order_hash,
            "matrix_hash": self.matrix_hash,
            "reference_sample_count": int(self.reference_sample_count),
            "verified": bool(self.verified),
        }


def compute_ld_hashes(ld_matrix: np.ndarray, variant_ids: Sequence[str]) -> tuple[str, str]:
    """Compute deterministic SHA-256 hashes of variant order and LD matrix bytes."""
    order_hash = hashlib.sha256("\n".join(str(v) for v in variant_ids).encode("utf-8")).hexdigest()
    mat = np.ascontiguousarray(np.asarray(ld_matrix, dtype=np.float64))
    mat_hash = hashlib.sha256(mat.tobytes()).hexdigest()
    return order_hash, mat_hash


@dataclass(frozen=True)
class LDRepairRecord:
    """Explicit audit record whenever LD matrix regularization is applied."""

    performed: bool
    method: str
    minimum_eigenvalue_before: float
    minimum_eigenvalue_after: float
    relative_matrix_change: float
    eligible_for_primary_analysis: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "performed": bool(self.performed),
            "method": self.method,
            "minimum_eigenvalue_before": float(self.minimum_eigenvalue_before),
            "minimum_eigenvalue_after": float(self.minimum_eigenvalue_after),
            "relative_matrix_change": float(self.relative_matrix_change),
            "eligible_for_primary_analysis": bool(self.eligible_for_primary_analysis),
        }


@dataclass(frozen=True)
class LDValidationReport:
    """Comprehensive mandatory LD matrix QC validation report."""

    n_variants: int
    shape_valid: bool
    symmetric: bool
    unit_diagonal: bool
    entries_bounded_finite: bool
    psd_before_repair: bool
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    effective_rank: float
    provenance_present: bool
    repair: LDRepairRecord
    eligible_for_primary_analysis: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_variants": int(self.n_variants),
            "shape_valid": bool(self.shape_valid),
            "symmetric": bool(self.symmetric),
            "unit_diagonal": bool(self.unit_diagonal),
            "entries_bounded_finite": bool(self.entries_bounded_finite),
            "psd_before_repair": bool(self.psd_before_repair),
            "min_eigenvalue": float(self.min_eigenvalue),
            "max_eigenvalue": float(self.max_eigenvalue),
            "condition_number": float(self.condition_number),
            "effective_rank": float(self.effective_rank),
            "provenance_present": bool(self.provenance_present),
            "ld_repair": self.repair.to_dict(),
            "eligible_for_primary_analysis": bool(self.eligible_for_primary_analysis),
            "issues": list(self.issues),
        }


def validate_ld_matrix(
    ld_matrix: np.ndarray,
    *,
    expected_n_variants: int | None = None,
    provenance: LDProvenance | None = None,
    sym_tol: float = 1e-6,
    diag_tol: float = 1e-3,
    psd_tol: float = -1e-4,
    max_relative_repair_change: float = 0.05,
) -> tuple[np.ndarray, LDValidationReport]:
    """Validate LD matrix properties and apply documented regularization only for minor numerical negativity."""
    R = np.asarray(ld_matrix, dtype=np.float64)
    issues: list[str] = []

    shape_valid = bool(R.ndim == 2 and R.shape[0] == R.shape[1] and R.shape[0] >= 1)
    if expected_n_variants is not None and (not shape_valid or R.shape[0] != expected_n_variants):
        shape_valid = False
        issues.append(f"LD matrix shape {R.shape} does not match expected ({expected_n_variants}, {expected_n_variants}).")

    if not shape_valid:
        rep = LDValidationReport(
            n_variants=int(R.shape[0]) if R.ndim >= 1 else 0,
            shape_valid=False,
            symmetric=False,
            unit_diagonal=False,
            entries_bounded_finite=False,
            psd_before_repair=False,
            min_eigenvalue=float("nan"),
            max_eigenvalue=float("nan"),
            condition_number=float("inf"),
            effective_rank=0.0,
            provenance_present=provenance is not None,
            repair=LDRepairRecord(False, "none", float("nan"), float("nan"), float("inf"), False),
            eligible_for_primary_analysis=False,
            issues=tuple(issues),
        )
        return R, rep

    n = int(R.shape[0])
    finite_ok = bool(np.all(np.isfinite(R)) and np.max(np.abs(R)) <= 1.0 + 1e-5)
    if not finite_ok:
        issues.append("LD matrix contains non-finite values or correlations outside [-1, 1].")

    sym_ok = bool(np.max(np.abs(R - R.T)) <= sym_tol) if finite_ok else False
    if not sym_ok:
        issues.append(f"LD matrix asymmetry exceeds tolerance {sym_tol}.")

    diag_ok = bool(np.max(np.abs(np.diag(R) - 1.0)) <= diag_tol) if finite_ok else False
    if not diag_ok:
        issues.append(f"LD matrix diagonal deviates from 1.0 by more than {diag_tol}.")

    if not finite_ok:
        rep = LDValidationReport(
            n_variants=n,
            shape_valid=True,
            symmetric=sym_ok,
            unit_diagonal=diag_ok,
            entries_bounded_finite=False,
            psd_before_repair=False,
            min_eigenvalue=float("nan"),
            max_eigenvalue=float("nan"),
            condition_number=float("inf"),
            effective_rank=0.0,
            provenance_present=provenance is not None,
            repair=LDRepairRecord(False, "none", float("nan"), float("nan"), float("inf"), False),
            eligible_for_primary_analysis=False,
            issues=tuple(issues),
        )
        return R, rep

    R_sym = 0.5 * (R + R.T)
    eigs, vecs = np.linalg.eigh(R_sym)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    pos_eigs = np.maximum(eigs, 0.0)
    eff_rank = float((np.sum(pos_eigs) ** 2) / max(np.sum(pos_eigs ** 2), 1e-15))
    psd_before = bool(min_eig >= psd_tol)

    if not psd_before:
        target_floor = 1e-5
        eigs_clipped = np.maximum(eigs, target_floor)
        R_rep = (vecs * eigs_clipped) @ vecs.T
        R_rep = 0.5 * (R_rep + R_rep.T)
        rel_change = float(np.linalg.norm(R_rep - R_sym, ord="fro") / max(np.linalg.norm(R_sym, ord="fro"), 1e-15))
        repair_ok = bool(rel_change <= max_relative_repair_change)
        if not repair_ok:
            issues.append(
                f"Materially non-PSD LD matrix (min_eig={min_eig:.4g}, rel_change={rel_change:.4f} > {max_relative_repair_change})."
            )
        repair_rec = LDRepairRecord(
            performed=True,
            method="eigenvalue_clip_regularization",
            minimum_eigenvalue_before=min_eig,
            minimum_eigenvalue_after=float(np.min(eigs_clipped)),
            relative_matrix_change=rel_change,
            eligible_for_primary_analysis=repair_ok,
        )
        R_out = R_rep
        cond = float(np.max(eigs_clipped) / max(np.min(eigs_clipped), 1e-15))
    else:
        repair_rec = LDRepairRecord(
            performed=False,
            method="none",
            minimum_eigenvalue_before=min_eig,
            minimum_eigenvalue_after=min_eig,
            relative_matrix_change=0.0,
            eligible_for_primary_analysis=True,
        )
        R_out = R_sym
        cond = float(max_eig / max(min_eig, 1e-12))

    eligible = bool(shape_valid and finite_ok and diag_ok and repair_rec.eligible_for_primary_analysis)
    rep = LDValidationReport(
        n_variants=n,
        shape_valid=shape_valid,
        symmetric=sym_ok,
        unit_diagonal=diag_ok,
        entries_bounded_finite=finite_ok,
        psd_before_repair=psd_before,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        condition_number=cond,
        effective_rank=eff_rank,
        provenance_present=provenance is not None,
        repair=repair_rec,
        eligible_for_primary_analysis=eligible,
        issues=tuple(issues),
    )
    return R_out, rep
