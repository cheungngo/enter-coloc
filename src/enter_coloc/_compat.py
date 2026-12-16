"""Optional wiring layer connecting enter-coloc to enter-core>=2.1.0.

When ``enter-core`` is installed, ``enter-coloc`` delegates shared lifted-value parsing,
stratified HyPrColoc, matched-SNP-pair LD decoupling, and AST linting to ``enter-core``
while preserving zero-dependency standalone execution when ``enter-core`` is absent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

MIN_ENTER_CORE_VERSION: str = "2.1.0"

from enter_coloc.types.lifted import Lifted as ColocLifted
from enter_coloc.types.lifted import MissingReason as ColocMissingReason

try:
    import enter_core as _enter_core
    from enter_core.coloc.hyprcoloc import (
        StratifiedHyPrColocOut as _CoreStratifiedHyPrColocOut,
        compute_pairwise_coloc_pph4 as _core_pairwise_pph4,
        stratify_hyprcoloc_tier as _core_stratify_hyprcoloc,
    )
    from enter_core.cross_ancestry.ld_decoupling import (
        MatchedPairLDOut as _CoreMatchedPairLDOut,
        classify_cross_ancestry_ld_decoupling as _core_classify_ld_decoupling,
        compute_matched_pair_r2 as _core_compute_matched_pair_r2,
    )
    from enter_core.types.lifted import (
        Lifted as _CoreLifted,
        MissingReason as _CoreMissingReason,
        is_missing_token as _core_is_missing_token,
        parse_lifted_scalar as _core_parse_lifted_scalar,
    )

    HAS_ENTER_CORE = True
    ENTER_CORE_VERSION = str(_enter_core.__version__)
except ModuleNotFoundError:  # noqa: BLE001
    _enter_core = None
    _CoreLifted = None
    _CoreMissingReason = None
    _core_is_missing_token = None
    _core_parse_lifted_scalar = None
    _core_pairwise_pph4 = None
    _core_stratify_hyprcoloc = None
    _core_compute_matched_pair_r2 = None
    _core_classify_ld_decoupling = None
    HAS_ENTER_CORE = False
    ENTER_CORE_VERSION = "standalone"


def to_core_lifted(val: ColocLifted[Any]) -> Any:
    """Convert an ``enter_coloc.types.lifted.Lifted`` to ``enter_core.types.lifted.Lifted`` if wired."""
    if not HAS_ENTER_CORE or _CoreLifted is None or _CoreMissingReason is None:
        return val
    if val.is_observed:
        return _CoreLifted.of(val.unwrap())
    reason_name = val.reason.name if val.reason is not None else "NOT_EVALUATED"
    core_reason = (
        _CoreMissingReason[reason_name]
        if reason_name in _CoreMissingReason.__members__
        else _CoreMissingReason.NOT_EVALUATED
    )
    return _CoreLifted.missing(core_reason)


def from_core_lifted(val: Any) -> ColocLifted[Any]:
    """Convert an ``enter_core.types.lifted.Lifted`` (or scalar) into ``enter_coloc`` ``Lifted``."""
    if isinstance(val, ColocLifted):
        return val
    if HAS_ENTER_CORE and _CoreLifted is not None and isinstance(val, _CoreLifted):
        if not val.is_missing:
            return ColocLifted.observed(val.unwrap())
        return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    return ColocLifted.observed(val)


def parse_lifted_float(value: Any) -> ColocLifted[float]:
    """Parse a scalar or serialized MissingSentinel string into ``enter_coloc`` ``Lifted[float]``."""
    if HAS_ENTER_CORE and _core_parse_lifted_scalar is not None:
        return from_core_lifted(_core_parse_lifted_scalar(value))
    if value is None:
        return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in {"na", "nan", "none", "null"} or s.startswith("MissingSentinel("):
            return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    if not math.isfinite(fv):
        return ColocLifted.missing(ColocMissingReason.MISSING_SNP)
    return ColocLifted.observed(fv)


def compute_matched_pair_r2(
    ld_matrix: np.ndarray,
    snp_ids: Sequence[str],
    snp_a: str,
    snp_b: str,
) -> float:
    """Delegate matched-SNP-pair r^2 to enter-core when installed, with standalone fallback."""
    if HAS_ENTER_CORE and _core_compute_matched_pair_r2 is not None:
        return float(_core_compute_matched_pair_r2(ld_matrix, snp_ids, snp_a, snp_b))
    idx_map = {s: i for i, s in enumerate(snp_ids)}
    if snp_a not in idx_map or snp_b not in idx_map:
        return float("nan")
    val = float(np.asarray(ld_matrix, dtype=np.float64)[idx_map[snp_a], idx_map[snp_b]])
    return float(min(1.0, max(0.0, val * val))) if math.isfinite(val) else float("nan")


def classify_ld_decoupling(
    *,
    snp_pair: tuple[str, str],
    r2_eur: float,
    r2_afr: float,
    r2_eas: float = float("nan"),
    eps_op: float = 0.0,
    is_mhc: bool = False,
) -> dict[str, Any]:
    """Delegate cross-ancestry LD decoupling classification to enter-core when installed."""
    if HAS_ENTER_CORE and _core_classify_ld_decoupling is not None:
        out = _core_classify_ld_decoupling(
            snp_pair=snp_pair,
            r2_eur=r2_eur,
            r2_afr=r2_afr,
            r2_eas=r2_eas,
            eps_op=eps_op,
            is_mhc=is_mhc,
        )
        return {
            "snp_pair": out.snp_pair,
            "r2_eur": out.r2_eur,
            "r2_afr": out.r2_afr,
            "r2_eas": out.r2_eas,
            "decoupling_index": out.decoupling_index,
            "eps_op": out.eps_op,
            "inverted_ld_flag": out.inverted_ld_flag,
            "quarantined": out.quarantined,
            "classification": out.classification,
        }
    if not (math.isfinite(r2_eur) and math.isfinite(r2_afr)) or r2_eur < 0.05:
        return {
            "snp_pair": snp_pair,
            "r2_eur": float(r2_eur),
            "r2_afr": float(r2_afr),
            "r2_eas": float(r2_eas),
            "decoupling_index": float("nan"),
            "eps_op": float(eps_op),
            "inverted_ld_flag": False,
            "quarantined": True,
            "classification": "UNIDENTIFIED_LOW_EUR_LD",
        }
    decoup = round(float(1.0 - r2_afr / r2_eur), 4)
    inv = bool(r2_afr > r2_eur)
    if is_mhc and eps_op > 0.50:
        cls, quar = "MHC_EPS_OP_QUARANTINED", True
    elif inv:
        cls, quar = "COMPLEX_HAPLOTYPE_QUARANTINED", True
    elif decoup >= 0.40:
        cls, quar = "HIGH_AFR_DECOUPLING", False
    else:
        cls, quar = "MODERATE_OR_CONCORDANT_LD", False
    return {
        "snp_pair": snp_pair,
        "r2_eur": float(r2_eur),
        "r2_afr": float(r2_afr),
        "r2_eas": float(r2_eas),
        "decoupling_index": decoup,
        "eps_op": float(eps_op),
        "inverted_ld_flag": inv,
        "quarantined": quar,
        "classification": cls,
    }


def stratify_anchor_multitrait_coloc(
    betas_by_trait: Mapping[str, np.ndarray],
    ses_by_trait: Mapping[str, np.ndarray],
    *,
    anchor_trait: str,
    min_coloc_pph4: float = 0.80,
) -> dict[str, Any]:
    """Stratify joint multi-trait colocalization against anchor-disease pairwise PP.H4."""
    if HAS_ENTER_CORE and _core_stratify_hyprcoloc is not None:
        out = _core_stratify_hyprcoloc(
            betas_by_trait,
            ses_by_trait,
            anchor_trait=anchor_trait,
            min_coloc_pph4=min_coloc_pph4,
        )
        return {
            "anchor_trait": out.anchor_trait,
            "joint_pp": out.joint_pp,
            "pairwise_pph4": dict(out.pairwise_pph4),
            "max_anchor_pairwise_pph4": out.max_anchor_pairwise_pph4,
            "best_secondary_trait": out.best_secondary_trait,
            "joint_pass": out.joint_pass,
            "pairwise_anchor_pass": out.pairwise_anchor_pass,
            "tier": out.tier,
        }
    # Standalone Wakefield pairwise fallback
    def _lse(a: np.ndarray) -> float:
        m = float(np.max(a))
        return m + math.log(float(np.sum(np.exp(a - m))))

    def _labf(b: np.ndarray, s: np.ndarray, w: float = 0.04) -> np.ndarray:
        v = s * s
        r = w / (v + w)
        z2 = (b * b) / v
        return 0.5 * (np.log1p(-r) + r * z2)

    b_a = np.asarray(betas_by_trait[anchor_trait], dtype=np.float64)
    s_a = np.asarray(ses_by_trait[anchor_trait], dtype=np.float64)
    la = _labf(b_a, s_a)
    pw: dict[str, float] = {}
    best_t: str | None = None
    best_v = float("-inf")
    for t, b_t in betas_by_trait.items():
        if t == anchor_trait:
            continue
        lb = _labf(np.asarray(b_t, dtype=np.float64), np.asarray(ses_by_trait[t], dtype=np.float64))
        l0 = 0.0
        l1 = math.log(1e-4) + _lse(la)
        l2 = math.log(1e-4) + _lse(lb)
        l_same = _lse(la + lb)
        l12 = _lse(la) + _lse(lb)
        l3 = math.log(1e-4) + math.log(1e-4) + l12 + math.log1p(-math.exp(l_same - l12)) if l12 > l_same + 1e-12 else -math.inf
        l4 = math.log(1e-5) + l_same
        pph4 = math.exp(l4 - _lse(np.array([l0, l1, l2, l3, l4])))
        pw[t] = float(pph4)
        if pph4 > best_v:
            best_v = pph4
            best_t = t
    pw_pass = math.isfinite(best_v) and best_v >= min_coloc_pph4
    tier = "H2_CERTIFIED_ANCHOR_TRAIT" if pw_pass else "H1_SUGGESTIVE"
    return {
        "anchor_trait": anchor_trait,
        "joint_pp": best_v,
        "pairwise_pph4": pw,
        "max_anchor_pairwise_pph4": best_v,
        "best_secondary_trait": best_t,
        "joint_pass": pw_pass,
        "pairwise_anchor_pass": pw_pass,
        "tier": tier,
    }
