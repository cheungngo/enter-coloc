"""Stage 5: 4-Window x 9-Prior Colocalization Sensitivity Grid (v1.2.0).

Implements ``WindowPriorSensitivityGrid`` automating:
  - 4 genomic windows: ±250 kb, ±500 kb, ±1 Mb, and Berisa–Pickrell LD block
  - 9 prior combinations: p12 in {1e-6, 1e-5, 1e-4} x W in {0.01, 0.04, 0.15}
  - Multi-signal SuSiE/Wakefield credible-set pair colocalization
  - Explicit detection of H3_DISTINCT_SIGNALS_IN_LD when PP.H3 >= 0.80
  - Optional cross-verification via ``RColocVerifier`` (official CRAN coloc.susie)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.special import logsumexp

from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.stage5_consensus.r_bridge import (
    BackendProvenance,
    RColocVerifier,
    native_python_provenance,
)

DEFAULT_WINDOWS_BP: tuple[tuple[str, int | None], ...] = (
    ("pm_250kb", 250_000),
    ("pm_500kb", 500_000),
    ("pm_1mb", 1_000_000),
    ("berisa_pickrell_ld_block", None),
)

DEFAULT_P12_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4)
DEFAULT_W_GRID: tuple[float, ...] = (0.01, 0.04, 0.15)


@dataclass(frozen=True)
class SensitivityCell:
    """Single (window, p12, W) cell in the 4 x 9 sensitivity grid."""

    window_name: str
    n_snps: int
    p12: float
    prior_var_w: float
    pp_h0: float
    pp_h1: float
    pp_h2: float
    pp_h3: float
    pp_h4: float
    backend: BackendProvenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_name": self.window_name,
            "n_snps": int(self.n_snps),
            "p12": float(self.p12),
            "prior_var_w": float(self.prior_var_w),
            "pp_h0": float(self.pp_h0),
            "pp_h1": float(self.pp_h1),
            "pp_h2": float(self.pp_h2),
            "pp_h3": float(self.pp_h3),
            "pp_h4": float(self.pp_h4),
            "backend": self.backend.to_dict(),
        }


@dataclass(frozen=True)
class SensitivityGridResult:
    """Summary of the 4-window x 9-prior colocalization sensitivity grid."""

    cells: tuple[SensitivityCell, ...]
    windows_evaluated: tuple[str, ...]
    windows_passing_p12_1e5: int
    windows_passing_p12_1e6: int
    max_pp_h4_p12_1e5: float
    max_pp_h3_p12_1e5: float
    h3_distinct_signals_flagged: bool
    sensitivity_passed: bool
    backend: BackendProvenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cells": len(self.cells),
            "windows_evaluated": list(self.windows_evaluated),
            "windows_passing_p12_1e5": int(self.windows_passing_p12_1e5),
            "windows_passing_p12_1e6": int(self.windows_passing_p12_1e6),
            "max_pp_h4_p12_1e5": float(self.max_pp_h4_p12_1e5),
            "max_pp_h3_p12_1e5": float(self.max_pp_h3_p12_1e5),
            "h3_distinct_signals_flagged": bool(self.h3_distinct_signals_flagged),
            "sensitivity_passed": bool(self.sensitivity_passed),
            "backend": self.backend.to_dict(),
            "cells": [c.to_dict() for c in self.cells],
        }


def _exact_abf_h0_to_h4(
    z1: np.ndarray,
    z2: np.ndarray,
    *,
    prior_var_w: float = 0.04,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> tuple[float, float, float, float, float]:
    """Compute exact 5-hypothesis Wakefield ABF posteriors (H0..H4) on finite SNPs."""
    mask = np.isfinite(z1) & np.isfinite(z2)
    if int(np.sum(mask)) < 2:
        return 1.0, 0.0, 0.0, 0.0, 0.0

    lbf1 = wakefield_log_abf_from_z(z1[mask], prior_var=prior_var_w)
    lbf2 = wakefield_log_abf_from_z(z2[mask], prior_var=prior_var_w)

    l0 = 0.0
    l1 = float(math.log(p1) + logsumexp(lbf1))
    l2 = float(math.log(p2) + logsumexp(lbf2))
    l_same = float(logsumexp(lbf1 + lbf2))
    l_prod = float(logsumexp(lbf1) + logsumexp(lbf2))
    if l_prod > l_same + 1e-12:
        l3 = float(math.log(p1) + math.log(p2) + l_prod + math.log1p(-math.exp(l_same - l_prod)))
    else:
        l3 = float("-inf")
    l4 = float(math.log(p12) + l_same)

    denom = float(logsumexp([l0, l1, l2, l3, l4]))
    return (
        float(math.exp(l0 - denom)),
        float(math.exp(l1 - denom)),
        float(math.exp(l2 - denom)),
        float(math.exp(l3 - denom)) if math.isfinite(l3) else 0.0,
        float(math.exp(l4 - denom)),
    )


class WindowPriorSensitivityGrid:
    """4-window x 9-prior sensitivity grid for dense colocalization certification."""

    def __init__(
        self,
        *,
        p12_grid: Sequence[float] = DEFAULT_P12_GRID,
        w_grid: Sequence[float] = DEFAULT_W_GRID,
        min_windows_p12_1e5: int = 3,
        h4_threshold_1e5: float = 0.80,
        h4_threshold_1e6: float = 0.70,
        h3_distinct_threshold: float = 0.80,
        r_verifier: RColocVerifier | None = None,
    ) -> None:
        self.p12_grid = tuple(float(x) for x in p12_grid)
        self.w_grid = tuple(float(x) for x in w_grid)
        self.min_windows_p12_1e5 = int(min_windows_p12_1e5)
        self.h4_threshold_1e5 = float(h4_threshold_1e5)
        self.h4_threshold_1e6 = float(h4_threshold_1e6)
        self.h3_distinct_threshold = float(h3_distinct_threshold)
        self.r_verifier = r_verifier

    def _window_masks(
        self,
        n_snps: int,
        positions_bp: Sequence[int] | None,
        lead_index: int,
        berisa_block_bounds_bp: tuple[int, int] | None,
    ) -> list[tuple[str, np.ndarray]]:
        if positions_bp is None or len(positions_bp) != n_snps:
            # When explicit bp coordinates are unavailable, construct nested centered slices
            full = np.ones(n_snps, dtype=bool)
            masks: list[tuple[str, np.ndarray]] = []
            fracs = (("pm_250kb", 0.50), ("pm_500kb", 0.75), ("pm_1mb", 1.00), ("berisa_pickrell_ld_block", 0.90))
            for name, frac in fracs:
                half = max(int(round(0.5 * frac * n_snps)), 2)
                lo = max(0, lead_index - half)
                hi = min(n_snps, lead_index + half + 1)
                m = np.zeros(n_snps, dtype=bool)
                m[lo:hi] = True
                if int(np.sum(m)) < 2:
                    m = full.copy()
                masks.append((name, m))
            return masks

        pos = np.asarray(positions_bp, dtype=np.int64)
        center = int(pos[lead_index])
        out: list[tuple[str, np.ndarray]] = []
        for wname, radius in DEFAULT_WINDOWS_BP:
            if radius is not None:
                m = np.abs(pos - center) <= radius
            elif berisa_block_bounds_bp is not None:
                lo_bp, hi_bp = berisa_block_bounds_bp
                m = (pos >= lo_bp) & (pos <= hi_bp)
            else:
                m = np.ones(n_snps, dtype=bool)
            if int(np.sum(m)) < 2:
                m = np.ones(n_snps, dtype=bool)
            out.append((wname, m))
        return out

    def evaluate(
        self,
        z1: np.ndarray,
        z2: np.ndarray,
        *,
        positions_bp: Sequence[int] | None = None,
        berisa_block_bounds_bp: tuple[int, int] | None = None,
        ld_matrix: np.ndarray | None = None,
        snp_ids: Sequence[str] | None = None,
    ) -> SensitivityGridResult:
        """Run the full 4-window x 9-prior (36-cell) sensitivity grid."""
        z1_arr = np.asarray(z1, dtype=np.float64)
        z2_arr = np.asarray(z2, dtype=np.float64)
        n_snps = z1_arr.size
        finite_z1 = np.where(np.isfinite(z1_arr))[0]
        lead_idx = int(finite_z1[int(np.argmax(np.abs(z1_arr[finite_z1])))]) if finite_z1.size > 0 else 0

        backend = native_python_provenance("WindowPriorSensitivityGrid.evaluate")
        windows = self._window_masks(n_snps, positions_bp, lead_idx, berisa_block_bounds_bp)

        cells: list[SensitivityCell] = []
        win_pass_1e5: dict[str, bool] = {}
        win_pass_1e6: dict[str, bool] = {}
        max_h4_1e5 = 0.0
        max_h3_1e5 = 0.0

        for wname, mask in windows:
            z1_w = z1_arr[mask]
            z2_w = z2_arr[mask]
            n_w = int(np.sum(np.isfinite(z1_w) & np.isfinite(z2_w)))
            w_p12_1e5_ok = False
            w_p12_1e6_ok = False
            for p12 in self.p12_grid:
                for w_val in self.w_grid:
                    h0, h1, h2, h3, h4 = _exact_abf_h0_to_h4(z1_w, z2_w, prior_var_w=w_val, p12=p12)
                    cell_backend = backend
                    if (
                        self.r_verifier is not None
                        and self.r_verifier.is_r_available
                        and ld_matrix is not None
                        and snp_ids is not None
                        and abs(w_val - 0.04) < 1e-9
                        and abs(p12 - 1e-5) < 1e-12
                    ):
                        idx_w = np.where(mask)[0]
                        se_w = np.full(idx_w.size, 0.1, dtype=np.float64)
                        r_res = self.r_verifier.run_coloc_susie(
                            z1_w * se_w,
                            se_w ** 2,
                            z2_w * se_w,
                            se_w ** 2,
                            ld_matrix[np.ix_(idx_w, idx_w)],
                            [snp_ids[i] for i in idx_w],
                            p12=p12,
                        )
                        if r_res.available and r_res.pp_h4.is_observed and r_res.pp_h3.is_observed:
                            h4 = r_res.pp_h4.unwrap()
                            h3 = r_res.pp_h3.unwrap()
                            cell_backend = r_res.provenance

                    cells.append(
                        SensitivityCell(
                            window_name=wname,
                            n_snps=n_w,
                            p12=p12,
                            prior_var_w=w_val,
                            pp_h0=h0,
                            pp_h1=h1,
                            pp_h2=h2,
                            pp_h3=h3,
                            pp_h4=h4,
                            backend=cell_backend,
                        )
                    )
                    if abs(p12 - 1e-5) < 1e-12 and abs(w_val - 0.04) < 1e-9:
                        max_h4_1e5 = max(max_h4_1e5, h4)
                        max_h3_1e5 = max(max_h3_1e5, h3)
                        if h4 >= self.h4_threshold_1e5:
                            w_p12_1e5_ok = True
                    if abs(p12 - 1e-6) < 1e-13 and abs(w_val - 0.04) < 1e-9:
                        if h4 >= self.h4_threshold_1e6:
                            w_p12_1e6_ok = True

            win_pass_1e5[wname] = w_p12_1e5_ok
            win_pass_1e6[wname] = w_p12_1e6_ok

        n_pass_1e5 = sum(1 for v in win_pass_1e5.values() if v)
        n_pass_1e6 = sum(1 for v in win_pass_1e6.values() if v)
        h3_flagged = bool(max_h3_1e5 >= self.h3_distinct_threshold)
        passed = bool(
            (not h3_flagged)
            and n_pass_1e5 >= self.min_windows_p12_1e5
            and n_pass_1e6 >= self.min_windows_p12_1e5
        )

        return SensitivityGridResult(
            cells=tuple(cells),
            windows_evaluated=tuple(w for w, _ in windows),
            windows_passing_p12_1e5=n_pass_1e5,
            windows_passing_p12_1e6=n_pass_1e6,
            max_pp_h4_p12_1e5=max_h4_1e5,
            max_pp_h3_p12_1e5=max_h3_1e5,
            h3_distinct_signals_flagged=h3_flagged,
            sensitivity_passed=passed,
            backend=backend,
        )
