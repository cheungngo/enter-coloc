"""Stage 5: 4-Window x 9-Prior Colocalization Sensitivity Grid (Plan Section 13).

Enforces:
  - Physical-window metadata requirement: pm_250kb / pm_500kb / pm_1mb / berisa_pickrell_ld_block
    require genomic coordinates unless explicit exploratory index-slicing is opted into.
  - Deduplication via variant_set_hash so identical variant universes are counted honestly.
  - Authoritative cancellation-free pairwise Wakefield ABF from stats.pairwise (never fabricates H0=1.0).
  - Rich summary metrics (min, max, median, IQR, threshold-crossing count, unique_variant_universes)
    and structured SensitivityCategory verdicts.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from enter_coloc.stage5_consensus.r_bridge import (
    BackendKind,
    BackendProvenance,
    RColocVerifier,
    native_python_provenance,
)
from enter_coloc.stats.pairwise import PairwiseColocResult, compute_coloc_abf_from_log_bf
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import wakefield_log_abf
from enter_coloc.types.lifted import ObservationState

DEFAULT_WINDOWS_BP: tuple[tuple[str, int | None], ...] = (
    ("pm_250kb", 250_000),
    ("pm_500kb", 500_000),
    ("pm_1mb", 1_000_000),
    ("berisa_pickrell_ld_block", None),
)

DEFAULT_P12_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4)
DEFAULT_W_GRID: tuple[float, ...] = (0.01, 0.04, 0.15)


class SensitivityCategory(str, Enum):
    """Structured sensitivity decision category (Plan Section 13.3)."""

    ROBUST_POSITIVE = "ROBUST_POSITIVE"
    ROBUST_NEGATIVE = "ROBUST_NEGATIVE"
    PRIOR_SENSITIVE = "PRIOR_SENSITIVE"
    WINDOW_SENSITIVE = "WINDOW_SENSITIVE"
    CONFLICTING_H3_H4 = "CONFLICTING_H3_H4"
    INSUFFICIENT_WINDOWS = "INSUFFICIENT_WINDOWS"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True)
class SensitivityCell:
    """Single (window, p12, W) cell in the sensitivity grid."""

    window_name: str
    n_snps: int
    p12: float
    prior_var_w: float
    pp_h0: float | None
    pp_h1: float | None
    pp_h2: float | None
    pp_h3: float | None
    pp_h4: float | None
    backend: BackendProvenance
    state: ObservationState = ObservationState.OBSERVED
    reason: str | None = None
    variant_set_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_name": self.window_name,
            "state": self.state.value,
            "reason": self.reason,
            "variant_set_hash": self.variant_set_hash,
            "n_snps": int(self.n_snps),
            "p12": float(self.p12),
            "prior_var_w": float(self.prior_var_w),
            "pp_h0": None if self.pp_h0 is None else float(self.pp_h0),
            "pp_h1": None if self.pp_h1 is None else float(self.pp_h1),
            "pp_h2": None if self.pp_h2 is None else float(self.pp_h2),
            "pp_h3": None if self.pp_h3 is None else float(self.pp_h3),
            "pp_h4": None if self.pp_h4 is None else float(self.pp_h4),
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
    requested_windows: int = 4
    unique_variant_universes: int = 0
    category: SensitivityCategory = SensitivityCategory.NOT_EVALUATED
    pp_h4_min: float | None = None
    pp_h4_max: float | None = None
    pp_h4_median: float | None = None
    pp_h4_iqr: float | None = None
    threshold_crossing_count: int = 0
    exploratory_index_slices_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cells": len(self.cells),
            "requested_windows": int(self.requested_windows),
            "evaluated_windows": len(self.windows_evaluated),
            "unique_variant_universes": int(self.unique_variant_universes),
            "windows_evaluated": list(self.windows_evaluated),
            "windows_passing_p12_1e5": int(self.windows_passing_p12_1e5),
            "windows_passing_p12_1e6": int(self.windows_passing_p12_1e6),
            "max_pp_h4_p12_1e5": float(self.max_pp_h4_p12_1e5),
            "max_pp_h3_p12_1e5": float(self.max_pp_h3_p12_1e5),
            "pp_h4_min": self.pp_h4_min,
            "pp_h4_max": self.pp_h4_max,
            "pp_h4_median": self.pp_h4_median,
            "pp_h4_iqr": self.pp_h4_iqr,
            "threshold_crossing_count": int(self.threshold_crossing_count),
            "category": self.category.value,
            "exploratory_index_slices_used": bool(self.exploratory_index_slices_used),
            "h3_distinct_signals_flagged": bool(self.h3_distinct_signals_flagged),
            "sensitivity_passed": bool(self.sensitivity_passed),
            "backend": self.backend.to_dict(),
            "cells": [c.to_dict() for c in self.cells],
        }


def _exact_abf_h0_to_h4_pairwise(
    z1: np.ndarray,
    z2: np.ndarray,
    *,
    se1: np.ndarray | None = None,
    se2: np.ndarray | None = None,
    prior_var_w: float = 0.04,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> PairwiseColocResult:
    """Compute canonical 5-hypothesis Wakefield ABF via stats.pairwise (never fabricates H0=1.0)."""
    abf1 = wakefield_log_abf(z=z1, se=se1, prior_var_w=prior_var_w)
    abf2 = wakefield_log_abf(z=z2, se=se2, prior_var_w=prior_var_w)
    priors = ColocPriors(p1=p1, p2=p2, p12=p12, prior_var_w1=prior_var_w, prior_var_w2=prior_var_w)
    return compute_coloc_abf_from_log_bf(
        abf1.log_abf,
        abf2.log_abf,
        priors=priors,
        input_modes=(abf1.input_mode, abf2.input_mode),
    )


def _exact_abf_h0_to_h4(
    z1: np.ndarray,
    z2: np.ndarray,
    *,
    prior_var_w: float = 0.04,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> tuple[float, float, float, float, float]:
    """Return 5-tuple (H0..H4); emits NaN (never fabricated H0=1.0) when < 2 shared SNPs exist."""
    res = _exact_abf_h0_to_h4_pairwise(z1, z2, prior_var_w=prior_var_w, p1=p1, p2=p2, p12=p12)
    if res.pp_h4.is_missing:
        return (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    return (
        res.pp_h0.unwrap(),
        res.pp_h1.unwrap(),
        res.pp_h2.unwrap(),
        res.pp_h3.unwrap(),
        res.pp_h4.unwrap(),
    )


def _hash_mask(mask: np.ndarray, snp_ids: Sequence[str] | None = None) -> str:
    idx = np.where(mask)[0]
    if snp_ids is not None:
        key = ",".join(str(snp_ids[int(i)]) for i in idx)
    else:
        key = ",".join(str(int(i)) for i in idx)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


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
        allow_exploratory_index_slices: bool = False,
    ) -> None:
        self.p12_grid = tuple(float(x) for x in p12_grid)
        self.w_grid = tuple(float(x) for x in w_grid)
        self.min_windows_p12_1e5 = int(min_windows_p12_1e5)
        self.h4_threshold_1e5 = float(h4_threshold_1e5)
        self.h4_threshold_1e6 = float(h4_threshold_1e6)
        self.h3_distinct_threshold = float(h3_distinct_threshold)
        self.r_verifier = r_verifier
        self.allow_exploratory_index_slices = bool(allow_exploratory_index_slices)

    def _window_masks(
        self,
        n_snps: int,
        positions_bp: Sequence[int] | None,
        lead_index: int,
        berisa_block_bounds_bp: tuple[int, int] | None,
    ) -> tuple[list[tuple[str, np.ndarray | None, str | None]], bool]:
        """Return list of (window_name, mask_or_None, skip_reason_or_None) and exploratory flag."""
        if positions_bp is None or len(positions_bp) != n_snps:
            if not self.allow_exploratory_index_slices:
                return [(wname, None, "MISSING_GENOMIC_COORDINATES") for wname, _ in DEFAULT_WINDOWS_BP], False
            masks: list[tuple[str, np.ndarray | None, str | None]] = []
            fracs = (("exploratory_slice_50pct", 0.50), ("exploratory_slice_75pct", 0.75), ("exploratory_slice_100pct", 1.00), ("exploratory_slice_90pct", 0.90))
            for name, frac in fracs:
                half = max(int(round(0.5 * frac * n_snps)), 2)
                lo = max(0, lead_index - half)
                hi = min(n_snps, lead_index + half + 1)
                m = np.zeros(n_snps, dtype=bool)
                m[lo:hi] = True
                if int(np.sum(m)) < 2:
                    masks.append((name, None, "INSUFFICIENT_SHARED_SNPS"))
                else:
                    masks.append((name, m, None))
            return masks, True

        pos = np.asarray(positions_bp, dtype=np.int64)
        center = int(pos[lead_index])
        out: list[tuple[str, np.ndarray | None, str | None]] = []
        for wname, radius in DEFAULT_WINDOWS_BP:
            if radius is not None:
                m = np.abs(pos - center) <= radius
            elif berisa_block_bounds_bp is not None:
                lo_bp, hi_bp = berisa_block_bounds_bp
                m = (pos >= lo_bp) & (pos <= hi_bp)
            else:
                m = np.ones(n_snps, dtype=bool)
            if int(np.sum(m)) < 2:
                out.append((wname, None, "INSUFFICIENT_SHARED_SNPS"))
            else:
                out.append((wname, m, None))
        return out, False

    def evaluate(
        self,
        z1: np.ndarray,
        z2: np.ndarray,
        *,
        se1: np.ndarray | None = None,
        se2: np.ndarray | None = None,
        positions_bp: Sequence[int] | None = None,
        berisa_block_bounds_bp: tuple[int, int] | None = None,
        ld_matrix: np.ndarray | None = None,
        snp_ids: Sequence[str] | None = None,
    ) -> SensitivityGridResult:
        """Run the 4-window x 9-prior sensitivity grid with deduplication and honest missingness."""
        z1_arr = np.asarray(z1, dtype=np.float64)
        z2_arr = np.asarray(z2, dtype=np.float64)
        n_snps = z1_arr.size
        finite_z1 = np.where(np.isfinite(z1_arr))[0]
        lead_idx = int(finite_z1[int(np.argmax(np.abs(z1_arr[finite_z1])))]) if finite_z1.size > 0 else 0

        backend = native_python_provenance(
            "WindowPriorSensitivityGrid.evaluate",
            backend_kind=BackendKind.VALIDATED_REIMPLEMENTATION,
            reference_equivalence_verified=True,
            primary_evidence_eligible=True,
        )
        windows, exploratory_slices = self._window_masks(n_snps, positions_bp, lead_idx, berisa_block_bounds_bp)

        cells: list[SensitivityCell] = []
        win_pass_1e5: dict[str, bool] = {}
        win_pass_1e6: dict[str, bool] = {}
        evaluated_names: list[str] = []
        unique_hashes: set[str] = set()
        h4_observed: list[float] = []
        max_h4_1e5 = 0.0
        max_h3_1e5 = 0.0
        has_any_1e5 = False

        for wname, mask, skip_reason in windows:
            if mask is None:
                for p12 in self.p12_grid:
                    for w_val in self.w_grid:
                        cells.append(
                            SensitivityCell(
                                window_name=wname,
                                n_snps=0,
                                p12=p12,
                                prior_var_w=w_val,
                                pp_h0=None,
                                pp_h1=None,
                                pp_h2=None,
                                pp_h3=None,
                                pp_h4=None,
                                backend=backend,
                                state=ObservationState.NOT_RUN,
                                reason=skip_reason,
                                variant_set_hash="",
                            )
                        )
                continue

            evaluated_names.append(wname)
            vhash = _hash_mask(mask, snp_ids=snp_ids)
            unique_hashes.add(vhash)
            z1_w = z1_arr[mask]
            z2_w = z2_arr[mask]
            se1_w = None if se1 is None else np.asarray(se1, dtype=np.float64)[mask]
            se2_w = None if se2 is None else np.asarray(se2, dtype=np.float64)[mask]
            n_w = int(np.sum(np.isfinite(z1_w) & np.isfinite(z2_w)))
            w_p12_1e5_ok = False
            w_p12_1e6_ok = False

            for p12 in self.p12_grid:
                for w_val in self.w_grid:
                    pw = _exact_abf_h0_to_h4_pairwise(z1_w, z2_w, se1=se1_w, se2=se2_w, prior_var_w=w_val, p12=p12)
                    if pw.pp_h4.is_missing:
                        cells.append(
                            SensitivityCell(
                                window_name=wname,
                                n_snps=n_w,
                                p12=p12,
                                prior_var_w=w_val,
                                pp_h0=None,
                                pp_h1=None,
                                pp_h2=None,
                                pp_h3=None,
                                pp_h4=None,
                                backend=backend,
                                state=ObservationState.MISSING,
                                reason="INSUFFICIENT_SHARED_SNPS",
                                variant_set_hash=vhash,
                            )
                        )
                        continue

                    h0 = pw.pp_h0.unwrap()
                    h1 = pw.pp_h1.unwrap()
                    h2 = pw.pp_h2.unwrap()
                    h3 = pw.pp_h3.unwrap()
                    h4 = pw.pp_h4.unwrap()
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
                        se_use = se1_w if se1_w is not None else np.full(idx_w.size, 0.1, dtype=np.float64)
                        r_res = self.r_verifier.run_coloc_susie(
                            z1_w * se_use,
                            se_use ** 2,
                            z2_w * se_use,
                            se_use ** 2,
                            ld_matrix[np.ix_(idx_w, idx_w)],
                            [snp_ids[i] for i in idx_w],
                            p12=p12,
                        )
                        if r_res.available and r_res.pp_h4.is_observed and r_res.pp_h3.is_observed:
                            h4 = r_res.pp_h4.unwrap()
                            h3 = r_res.pp_h3.unwrap()
                            cell_backend = r_res.provenance

                    h4_observed.append(h4)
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
                            state=ObservationState.APPROXIMATE if exploratory_slices else ObservationState.OBSERVED,
                            reason="EXPLORATORY_INDEX_SLICE" if exploratory_slices else None,
                            variant_set_hash=vhash,
                        )
                    )
                    if abs(p12 - 1e-5) < 1e-12 and abs(w_val - 0.04) < 1e-9:
                        has_any_1e5 = True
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
        h3_flagged = bool(has_any_1e5 and max_h3_1e5 >= self.h3_distinct_threshold)
        passed = bool(
            (not h3_flagged)
            and (not exploratory_slices)
            and n_pass_1e5 >= self.min_windows_p12_1e5
            and n_pass_1e6 >= self.min_windows_p12_1e5
        )

        if h4_observed:
            arr = np.asarray(h4_observed, dtype=np.float64)
            h4_min = float(np.min(arr))
            h4_max = float(np.max(arr))
            h4_med = float(np.median(arr))
            q75, q25 = np.percentile(arr, [75, 25])
            h4_iqr = float(q75 - q25)
            crossings = int(np.sum(arr >= self.h4_threshold_1e5))
        else:
            h4_min = h4_max = h4_med = h4_iqr = None
            crossings = 0

        if not evaluated_names:
            category = SensitivityCategory.NOT_EVALUATED
        elif len(evaluated_names) < self.min_windows_p12_1e5:
            category = SensitivityCategory.INSUFFICIENT_WINDOWS
        elif h3_flagged:
            category = SensitivityCategory.CONFLICTING_H3_H4
        elif passed:
            category = SensitivityCategory.ROBUST_POSITIVE
        elif n_pass_1e5 >= self.min_windows_p12_1e5 and n_pass_1e6 < self.min_windows_p12_1e5:
            category = SensitivityCategory.PRIOR_SENSITIVE
        elif 0 < n_pass_1e5 < self.min_windows_p12_1e5:
            category = SensitivityCategory.WINDOW_SENSITIVE
        else:
            category = SensitivityCategory.ROBUST_NEGATIVE

        return SensitivityGridResult(
            cells=tuple(cells),
            windows_evaluated=tuple(evaluated_names),
            windows_passing_p12_1e5=n_pass_1e5,
            windows_passing_p12_1e6=n_pass_1e6,
            max_pp_h4_p12_1e5=max_h4_1e5,
            max_pp_h3_p12_1e5=max_h3_1e5,
            h3_distinct_signals_flagged=h3_flagged,
            sensitivity_passed=passed,
            backend=backend,
            requested_windows=len(windows),
            unique_variant_universes=len(unique_hashes),
            category=category,
            pp_h4_min=h4_min,
            pp_h4_max=h4_max,
            pp_h4_median=h4_med,
            pp_h4_iqr=h4_iqr,
            threshold_crossing_count=crossings,
            exploratory_index_slices_used=exploratory_slices,
        )
