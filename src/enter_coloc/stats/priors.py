"""Validated prior configuration objects for pairwise and multi-trait colocalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ColocPriors:
    """Canonical prior probabilities for pairwise and multi-trait Bayesian colocalization."""

    p1: float = 1e-4
    p2: float = 1e-4
    p12: float = 1e-5
    prior_var_w1: float = 0.04
    prior_var_w2: float = 0.04

    def __post_init__(self) -> None:
        for name in ("p1", "p2", "p12"):
            val = float(getattr(self, name))
            if not (0.0 < val < 1.0):
                raise ValueError(f"Prior {name} must lie strictly in (0, 1); got {val}.")
        for name in ("prior_var_w1", "prior_var_w2"):
            val = float(getattr(self, name))
            if not (val > 0.0):
                raise ValueError(f"Prior variance {name} must be strictly positive; got {val}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "p1": float(self.p1),
            "p2": float(self.p2),
            "p12": float(self.p12),
            "prior_var_w1": float(self.prior_var_w1),
            "prior_var_w2": float(self.prior_var_w2),
        }
