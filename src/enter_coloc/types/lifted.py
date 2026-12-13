"""Witness-carrying Lifted[T] (Oai290-A) and Scale Separation (Oai282-A).

Guarantees the Enter invariant: ⊥_MISS != 0.0. Missing, quarantined,
under-powered, or rank-deficient values carry explicit provenance witnesses
and never silently coerce to numeric zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, Mapping, TypeVar

import numpy as np

T = TypeVar("T")
U = TypeVar("U")


class MissingValueError(ValueError):
    """Raised when attempting to unwrap a missing Lifted[T] value."""


class ScaleMismatchError(TypeError):
    """Raised when mixing incompatible statistical scales (Oai282-A)."""


class MissingReason(str, Enum):
    """Typed provenance reasons for missingness (⊥_MISS)."""

    ALLELE_SWAP_QUARANTINED = "allele_swap_quarantined"
    KRIGING_RESIDUAL_EXCEEDED = "kriging_residual_exceeded"
    KRIGING_LOGR_MISMATCH = "kriging_logr_mismatch"
    THINNED_DENSITY_WARNING = "thinned_density_warning"
    AWAITING_EMPIRICAL_1000G_PLINK = "awaiting_empirical_1000g_plink"
    XQTL_ENDPOINT_UNAVAILABLE = "xqtl_endpoint_unavailable"
    RANK_DEFICIENT_LD = "rank_deficient_ld"
    NON_PSD_GRAM_SCHUR = "non_psd_gram_schur"
    UNDERPOWERED_OVERLAP = "underpowered_overlap"
    MISSING_SNP = "missing_snp"
    PAVING_CONDITION_FAILED = "paving_condition_failed"
    WEYL_SPECTRAL_FLOOR_BREACH = "weyl_spectral_floor_breach"
    EUR_LD_FLATNESS_REJECTED = "eur_ld_flatness_rejected"
    SUBSPACE_DECOUPLED = "subspace_decoupled"
    NEGATIVE_CONTROL_FAILED = "negative_control_failed"
    NO_CONVERGENCE = "no_convergence"


class ScaleTag(str, Enum):
    """Strict scale separation tags per Oai282-A."""

    Z_SCALE = "z_scale"
    BETA_SCALE = "beta_scale"
    LOG_BF_SCALE = "log_bf_scale"
    PROBABILITY_SCALE = "probability_scale"


@dataclass(frozen=True)
class Witness:
    """Auditable provenance witness attached to a missing or quarantined value."""

    sheet_ref: str
    detail: str
    metrics: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def create(
        cls,
        sheet_ref: str,
        detail: str,
        metrics: Mapping[str, Any] | None = None,
    ) -> "Witness":
        items = tuple(sorted((str(k), v) for k, v in (metrics or {}).items()))
        return cls(sheet_ref=sheet_ref, detail=detail, metrics=items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_ref": self.sheet_ref,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class Lifted(Generic[T]):
    """Witness-carrying lifted value (Oai290-A) enforcing ⊥_MISS != 0.0.

    An instance is either:
    - observed: is_missing=False, value=T, reasons=(), witnesses=()
    - missing:  is_missing=True,  value=None, reasons=(>=1), witnesses=(>=0)
    """

    _value: T | None
    is_missing: bool
    reasons: tuple[MissingReason, ...] = field(default_factory=tuple)
    witnesses: tuple[Witness, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.is_missing:
            if not self.reasons:
                raise ValueError("Missing Lifted value must carry at least one MissingReason.")
            for r in self.reasons:
                if not isinstance(r, MissingReason):
                    raise TypeError(f"Expected MissingReason, got {type(r).__name__}")
            if self._value is not None:
                raise ValueError("Missing Lifted value cannot carry a non-None payload.")
        else:
            if self.reasons:
                raise ValueError("Observed Lifted value cannot carry missing reasons.")
            if isinstance(self._value, (float, np.floating)) and not np.isfinite(float(self._value)):
                raise ValueError("Observed float Lifted value must be finite; use Lifted.missing.")

    @classmethod
    def observed(cls, value: T) -> "Lifted[T]":
        if isinstance(value, np.generic):
            value = value.item()  # type: ignore[assignment]
        return cls(_value=value, is_missing=False, reasons=(), witnesses=())

    @classmethod
    def missing(
        cls,
        reason: MissingReason | tuple[MissingReason, ...],
        witness: Witness | None = None,
        *,
        sheet_ref: str = "Oai290-A",
        detail: str = "",
        metrics: Mapping[str, Any] | None = None,
    ) -> "Lifted[Any]":
        reasons = (reason,) if isinstance(reason, MissingReason) else tuple(reason)
        if not reasons:
            raise ValueError("At least one MissingReason is required.")
        w_tuple: tuple[Witness, ...]
        if witness is not None:
            w_tuple = (witness,)
        elif detail or metrics:
            w_tuple = (Witness.create(sheet_ref=sheet_ref, detail=detail, metrics=metrics),)
        else:
            w_tuple = (Witness.create(sheet_ref=sheet_ref, detail=reasons[0].value),)
        return cls(_value=None, is_missing=True, reasons=reasons, witnesses=w_tuple)

    @property
    def is_observed(self) -> bool:
        return not self.is_missing

    @property
    def reason(self) -> MissingReason | None:
        return self.reasons[0] if self.reasons else None

    def unwrap(self) -> T:
        if self.is_missing or self._value is None:
            reason_str = ", ".join(r.value for r in self.reasons)
            raise MissingValueError(f"Cannot unwrap ⊥_MISS ({reason_str}); silent 0.0 is forbidden.")
        return self._value

    def map(self, fn: Callable[[T], U]) -> "Lifted[U]":
        if self.is_missing:
            return Lifted(
                _value=None,
                is_missing=True,
                reasons=self.reasons,
                witnesses=self.witnesses,
            )
        return Lifted.observed(fn(self.unwrap()))

    def __bool__(self) -> bool:
        raise TypeError("Lifted[T] has no implicit truth value; check .is_observed or .is_missing.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Lifted):
            return False
        if self.is_missing or other.is_missing:
            # ⊥_MISS never equals numeric 0.0 or another missing value without explicit witness check
            return False
        return bool(self._value == other._value)

    def __hash__(self) -> int:
        if self.is_missing:
            return hash(("LIFTED_MISS", self.reasons, self.witnesses))
        return hash(("LIFTED_OBS", self._value))

    def to_dict(self) -> dict[str, Any]:
        if self.is_missing:
            return {
                "status": "MISSING",
                "value": None,
                "reasons": [r.value for r in self.reasons],
                "witnesses": [w.to_dict() for w in self.witnesses],
            }
        return {
            "status": "OBSERVED",
            "value": self._value,
            "reasons": [],
            "witnesses": [],
        }


@dataclass(frozen=True)
class ScaledQuantity:
    """Enforces Oai282-A strict separation between Z-scale and beta-scale claims."""

    value: float
    scale: ScaleTag
    se: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.value):
            raise ValueError("ScaledQuantity value must be finite.")
        if self.scale == ScaleTag.BETA_SCALE and (self.se is None or self.se <= 0.0 or not np.isfinite(self.se)):
            raise ValueError("BETA_SCALE quantities must carry a strictly positive finite standard error.")

    def require_scale(self, expected: ScaleTag) -> float:
        if self.scale != expected:
            raise ScaleMismatchError(
                f"Oai282-A scale violation: expected {expected.value}, got {self.scale.value}."
            )
        return float(self.value)

    def to_z(self) -> "ScaledQuantity":
        if self.scale == ScaleTag.Z_SCALE:
            return self
        if self.scale == ScaleTag.BETA_SCALE and self.se is not None:
            return ScaledQuantity(value=float(self.value / self.se), scale=ScaleTag.Z_SCALE)
        raise ScaleMismatchError(f"Cannot convert {self.scale.value} to Z_SCALE.")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"value": float(self.value), "scale": self.scale.value}
        if self.se is not None:
            out["se"] = float(self.se)
        return out
