"""Stage 4A: Oai300-Paving-Audit-A condition monitor & X-Kernel-IMS-A block tiling.

Implements:
- Oai300-Paving-Audit-A: Operator-norm vs. Hilbert-Schmidt paving condition
  monitor certifying whether a GPU tile is safe for FP32 execution.
- X-Kernel-IMS-A: Quadratic partition-of-unity weighting (sum_m chi_m^2 = 1)
  across adjacent LD blocks with explicit boundary-commutator error budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PavingAuditCertificate:
    """Oai300-Paving-Audit-A operator-norm vs Hilbert-Schmidt paving certificate."""

    block_index: int
    op_norm_offdiag: float
    hs_norm_offdiag: float
    op_to_hs_ratio: float
    condition_number: float
    max_condition_budget: float
    fp32_certified: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "Oai300-Paving-Audit-A",
            "block_index": self.block_index,
            "op_norm_offdiag": float(self.op_norm_offdiag),
            "hs_norm_offdiag": float(self.hs_norm_offdiag),
            "op_to_hs_ratio": float(self.op_to_hs_ratio),
            "condition_number": float(self.condition_number),
            "max_condition_budget": float(self.max_condition_budget),
            "fp32_certified": bool(self.fp32_certified),
            "passed": bool(self.passed),
        }


@dataclass(frozen=True)
class IMSPartitionCertificate:
    """X-Kernel-IMS-A quadratic partition-of-unity & commutator error certificate."""

    n_blocks: int
    n_snps: int
    overlap_width: int
    max_unity_error: float
    commutator_error_norm: float
    commutator_budget: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": "X-Kernel-IMS-A",
            "n_blocks": self.n_blocks,
            "n_snps": self.n_snps,
            "overlap_width": self.overlap_width,
            "max_unity_error": float(self.max_unity_error),
            "commutator_error_norm": float(self.commutator_error_norm),
            "commutator_budget": float(self.commutator_budget),
            "passed": bool(self.passed),
        }


def oai300_paving_audit(
    ld_block: np.ndarray,
    block_index: int = 0,
    ridge_lambda: float = 0.05,
    max_condition_fp32: float = 1e4,
    max_condition_hard: float = 1e6,
) -> PavingAuditCertificate:
    """Audit an LD block via Oai300-Paving-Audit-A operator-norm vs HS bounds."""
    R = np.asarray(ld_block, dtype=np.float64)
    R_sym = 0.5 * (R + R.T)
    p = R_sym.shape[0]
    offdiag = R_sym - np.diag(np.diag(R_sym))

    # Operator norm (spectral norm) vs Hilbert-Schmidt (Frobenius) norm
    svals = np.linalg.svd(offdiag, compute_uv=False) if p > 0 else np.array([0.0])
    op_norm = float(svals[0]) if svals.size > 0 else 0.0
    hs_norm = float(np.linalg.norm(offdiag, ord="fro"))
    ratio = op_norm / max(hs_norm, 1e-12)

    # Condition number of ridge-regularized Gram matrix
    eigvals = np.linalg.eigvalsh(R_sym + ridge_lambda * np.eye(p, dtype=np.float64))
    lam_min = float(eigvals[0])
    lam_max = float(eigvals[-1])
    if lam_min <= 1e-12:
        cond = float("inf")
    else:
        cond = float(lam_max / lam_min)

    fp32_ok = bool(np.isfinite(cond) and cond <= max_condition_fp32)
    passed = bool(np.isfinite(cond) and cond <= max_condition_hard)

    return PavingAuditCertificate(
        block_index=block_index,
        op_norm_offdiag=op_norm,
        hs_norm_offdiag=hs_norm,
        op_to_hs_ratio=ratio,
        condition_number=cond if np.isfinite(cond) else max_condition_hard * 10.0,
        max_condition_budget=float(max_condition_fp32),
        fp32_certified=fp32_ok,
        passed=passed,
    )


def build_ims_partition_of_unity(
    n_snps: int,
    block_boundaries: Sequence[tuple[int, int]],
    overlap_width: int = 4,
    ld_matrix: np.ndarray | None = None,
    commutator_budget: float = 2.0,
) -> tuple[np.ndarray, IMSPartitionCertificate]:
    """Build X-Kernel-IMS-A quadratic partition of unity: sum_m chi_m(j)^2 == 1.

    Returns:
        weights: shape (M, n_snps) matrix of chi_m(j) satisfying sum_m chi_m(j)^2 == 1.
        cert: IMSPartitionCertificate including boundary commutator bound ||[R, chi_m]||.
    """
    M = len(block_boundaries)
    if M == 0:
        raise ValueError("block_boundaries must be non-empty.")

    raw_w = np.zeros((M, n_snps), dtype=np.float64)
    hw = max(1, int(overlap_width))
    for m, (start, end) in enumerate(block_boundaries):
        s = max(0, int(start))
        e = min(n_snps, int(end))
        raw_w[m, s:e] = 1.0
        # Smooth cosine-bell ramp in overlap fringes
        left_start = max(0, s - hw)
        if left_start < s:
            t = np.linspace(0.0, 0.5 * np.pi, s - left_start, endpoint=False)
            raw_w[m, left_start:s] = np.sin(t)
        right_end = min(n_snps, e + hw)
        if e < right_end:
            t = np.linspace(0.0, 0.5 * np.pi, right_end - e, endpoint=False)
            raw_w[m, e:right_end] = np.cos(t)

    # Normalize quadratically: chi_m = raw_w_m / sqrt(sum_m raw_w_m^2)
    sq_sum = np.sum(raw_w ** 2, axis=0)
    # Guard any uncovered index by assigning it to nearest block
    uncovered = sq_sum <= 1e-12
    if np.any(uncovered):
        raw_w[0, uncovered] = 1.0
        sq_sum = np.sum(raw_w ** 2, axis=0)

    chi = raw_w / np.sqrt(sq_sum)[None, :]
    unity_err = float(np.max(np.abs(np.sum(chi ** 2, axis=0) - 1.0)))

    # Commutator budget: sum_m ||[R, diag(chi_m)]||_2 / sqrt(n_snps)
    comm_norm = 0.0
    if ld_matrix is not None:
        R = np.asarray(ld_matrix, dtype=np.float64)
        for m in range(M):
            c = chi[m]
            # [R, diag(c)]_{ij} = R_{ij} (c_j - c_i)
            comm = R * (c[None, :] - c[:, None])
            comm_norm += float(np.linalg.norm(comm, ord=2))
        comm_norm = comm_norm / max(np.sqrt(n_snps), 1.0)

    cert = IMSPartitionCertificate(
        n_blocks=M,
        n_snps=n_snps,
        overlap_width=hw,
        max_unity_error=unity_err,
        commutator_error_norm=comm_norm,
        commutator_budget=float(commutator_budget),
        passed=bool(unity_err < 1e-12 and comm_norm <= commutator_budget),
    )
    return chi, cert
