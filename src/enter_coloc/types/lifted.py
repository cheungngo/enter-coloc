"""Witness-carrying Lifted[T] (Oai290-A), ObservationState, and Scale Separation (Oai282-A).

Guarantees the Enter invariant: ⊥_MISS != 0.0. Missing, not-run, quarantined,
under-powered, or rank-deficient values carry explicit observation states and
provenance witnesses and never silently coerce to numeric zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, Mapping, TypeVar

import numpy as np

T = TypeVar("T")
U = TypeVar("U")


class MissingValueError(ValueError):
    """Raised when attempting to unwrap a non-observed Lifted[T] value."""


class ScaleMismatchError(TypeError):
    """Raised when mixing incompatible statistical scales (Oai282-A)."""


class ObservationState(str, Enum):
    """Complete observation-state model separating observed zeros from missing/not-run states."""

    OBSERVED = "observed"
    MISSING = "missing"
    NOT_RUN = "not_run"
    NOT_APPLICABLE = "not_applicable"
    INVALID = "invalid"
    UNDERPOWERED = "underpowered"
    QUARANTINED = "quarantined"
    APPROXIMATE = "approximate"


class MissingReason(str, Enum):
    NOT_EVALUATED = "NOT_EVALUATED"
    PALINDROMIC_DROPPED = "PALINDROMIC_DROPPED"
    ALLELE_UNRESOLVED = "ALLELE_UNRESOLVED"
    NONCONVERGED = "NONCONVERGED"
    NO_CREDIBLE_SET = "NO_CREDIBLE_SET"
    """Typed provenance reasons for non-observed states (⊥_MISS)."""

    ALLELE_SWAP_QUARANTINED = "allele_swap_quarantined"
    KRIGING_RESIDUAL_EXCEEDED = "kriging_residual_exceeded"
    KRIGING_LOGR_MISMATCH = "kriging_logr_mismatch"
    THINNED_DENSITY_WARNING = "thinned_density_warning"
    AWAITING_EMPIRICAL_1000G_PLINK = "awaiting_empirical_1000g_plink"
    XQTL_ENDPOINT_UNAVAILABLE = "xqtl_endpoint_unavailable"
    RANK_DEFICIENT_LD = "rank_deficient_ld"
    NON_PSD_GRAM_SCHUR = "non_psd_gram_schur"
    UNDERPOWERED_OVERLAP = "underpowered_overlap"
    INSUFFICIENT_SHARED_SNPS = "insufficient_shared_snps"
    MISSING_SNP = "missing_snp"
    MISSING_GENOMIC_COORDINATES = "missing_genomic_coordinates"
    SENSITIVITY_GRID_DISABLED = "sensitivity_grid_disabled"
    PAVING_CONDITION_FAILED = "paving_condition_failed"
    WEYL_SPECTRAL_FLOOR_BREACH = "weyl_spectral_floor_breach"
    EUR_LD_FLATNESS_REJECTED = "eur_ld_flatness_rejected"
    SUBSPACE_DECOUPLED = "subspace_decoupled"
    NEGATIVE_CONTROL_FAILED = "negative_control_failed"
    NO_CONVERGENCE = "no_convergence"
    OMITTED_POSTERIOR_MASS_UNBOUNDED = "omitted_posterior_mass_unbounded"
    INVALID_COVARIANCE = "invalid_covariance"
    INSUFFICIENT_INSTRUMENTS = "insufficient_instruments"
    SYNTHETIC_LD_REJECTED = "synthetic_ld_rejected"
    ABSENT_LD_MATRIX = "absent_ld_matrix"


class ScaleTag(str, Enum):
    """Strict scale separation tags per Oai282-A."""

    Z_SCALE = "z_scale"
    BETA_SCALE = "beta_scale"
    LOG_BF_SCALE = "log_bf_scale"
    PROBABILITY_SCALE = "probability_scale"


@dataclass(frozen=True)
class Witness:
    """Auditable provenance witness attached to a non-observed or quarantined value."""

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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Witness":
        return cls.create(
            sheet_ref=str(data.get("sheet_ref", "Oai290-A")),
            detail=str(data.get("detail", "")),
            metrics=data.get("metrics") or {},
        )


@dataclass(frozen=True)
class Lifted(Generic[T]):
    """Witness-carrying lifted value (Oai290-A) enforcing ⊥_MISS != 0.0.

    An instance is either:
    - observed / approximate: is_missing=False, value=T, state in {OBSERVED, APPROXIMATE}
    - non-observed: is_missing=True, value=None, reasons=(>=1), witnesses=(>=0)
    """

    _value: T | None
    is_missing: bool
    reasons: tuple[MissingReason, ...] = field(default_factory=tuple)
    witnesses: tuple[Witness, ...] = field(default_factory=tuple)
    state: ObservationState = ObservationState.OBSERVED

    def __post_init__(self) -> None:
        if self.is_missing:
            if self.state == ObservationState.OBSERVED:
                object.__setattr__(self, "state", ObservationState.MISSING)
            if not self.reasons:
                raise ValueError("Missing Lifted value must carry at least one MissingReason.")
            for r in self.reasons:
                if not isinstance(r, MissingReason):
                    raise TypeError(f"Expected MissingReason, got {type(r).__name__}")
            if self._value is not None:
                raise ValueError("Missing Lifted value cannot carry a non-None payload.")
        else:
            if self.state not in (ObservationState.OBSERVED, ObservationState.APPROXIMATE):
                raise ValueError(f"Observed Lifted cannot have state {self.state.value}.")
            if self.reasons:
                raise ValueError("Observed Lifted value cannot carry missing reasons.")
            if isinstance(self._value, (float, np.floating)) and not np.isfinite(float(self._value)):
                raise ValueError("Observed float Lifted value must be finite; use Lifted.missing.")

    @classmethod
    def observed(cls, value: T, *, approximate: bool = False) -> "Lifted[T]":
        if isinstance(value, np.generic):
            value = value.item()  # type: ignore[assignment]
        st = ObservationState.APPROXIMATE if approximate else ObservationState.OBSERVED
        return cls(_value=value, is_missing=False, reasons=(), witnesses=(), state=st)

    @classmethod
    def missing(
        cls,
        reason: MissingReason | tuple[MissingReason, ...],
        witness: Witness | None = None,
        *,
        sheet_ref: str = "Oai290-A",
        detail: str = "",
        metrics: Mapping[str, Any] | None = None,
        state: ObservationState = ObservationState.MISSING,
    ) -> "Lifted[Any]":
        reasons = (reason,) if isinstance(reason, MissingReason) else tuple(reason)
        if not reasons:
            raise ValueError("At least one MissingReason is required.")
        if state in (ObservationState.OBSERVED, ObservationState.APPROXIMATE):
            state = ObservationState.MISSING
        w_tuple: tuple[Witness, ...]
        if witness is not None:
            w_tuple = (witness,)
        elif detail or metrics:
            w_tuple = (Witness.create(sheet_ref=sheet_ref, detail=detail, metrics=metrics),)
        else:
            w_tuple = (Witness.create(sheet_ref=sheet_ref, detail=reasons[0].value),)
        return cls(_value=None, is_missing=True, reasons=reasons, witnesses=w_tuple, state=state)

    @classmethod
    def not_run(
        cls,
        reason: MissingReason,
        *,
        sheet_ref: str = "Oai290-A",
        detail: str = "",
        metrics: Mapping[str, Any] | None = None,
    ) -> "Lifted[Any]":
        return cls.missing(
            reason,
            sheet_ref=sheet_ref,
            detail=detail,
            metrics=metrics,
            state=ObservationState.NOT_RUN,
        )

    @property
    def is_observed(self) -> bool:
        return not self.is_missing

    @property
    def reason(self) -> MissingReason | None:
        return self.reasons[0] if self.reasons else None

    def unwrap(self) -> T:
        if self.is_missing or self._value is None:
            reason_str = ", ".join(r.value for r in self.reasons)
            raise MissingValueError(f"Cannot unwrap ⊥_MISS ({self.state.value}: {reason_str}); silent 0.0 is forbidden.")
        return self._value

    def map(self, fn: Callable[[T], U]) -> "Lifted[U]":
        if self.is_missing:
            return Lifted(
                _value=None,
                is_missing=True,
                reasons=self.reasons,
                witnesses=self.witnesses,
                state=self.state,
            )
        return Lifted.observed(fn(self.unwrap()), approximate=(self.state == ObservationState.APPROXIMATE))

    def __bool__(self) -> bool:
        raise TypeError("Lifted[T] has no implicit truth value; check .is_observed or .is_missing.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Lifted):
            return False
        if self.is_missing or other.is_missing:
            return False
        return bool(self._value == other._value)

    def __hash__(self) -> int:
        if self.is_missing:
            return hash(("LIFTED_MISS", self.state, self.reasons, self.witnesses))
        return hash(("LIFTED_OBS", self.state, self._value))

    def to_dict(self) -> dict[str, Any]:
        if self.is_missing:
            return {
                "status": "MISSING",
                "state": self.state.value,
                "value": None,
                "reasons": [r.value for r in self.reasons],
                "witnesses": [w.to_dict() for w in self.witnesses],
            }
        return {
            "status": "OBSERVED",
            "state": self.state.value,
            "value": self._value,
            "reasons": [],
            "witnesses": [],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Lifted[Any]":
        """Reconstruct a Lifted value losslessly from JSON/dict serialization."""
        status = str(data.get("status", "")).upper()
        raw_state = data.get("state")
        if status == "MISSING" or (raw_state is not None and raw_state not in ("observed", "approximate")):
            reasons = tuple(MissingReason(r) for r in data.get("reasons", []))
            if not reasons:
                reasons = (MissingReason.MISSING_SNP,)
            witnesses = tuple(Witness.from_dict(w) for w in data.get("witnesses", []))
            st = ObservationState(raw_state) if raw_state else ObservationState.MISSING
            return cls(_value=None, is_missing=True, reasons=reasons, witnesses=witnesses, state=st)
        st = ObservationState(raw_state) if raw_state else ObservationState.OBSERVED
        return cls(_value=data.get("value"), is_missing=False, reasons=(), witnesses=(), state=st)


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
