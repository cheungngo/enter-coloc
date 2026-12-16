"""ENTER-SIS 2.0 Plan I (CO-1..CO-4) & Plan II (CO-6..CO-12) adapters for enter-coloc v3.1.0."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# CO-4: Missing-reason round-trip mapping to enter-core canonical vocabulary
# ---------------------------------------------------------------------------
COLOC_TO_CORE_REASON: dict[str, str] = {
    "missing_snp": "OVERLAP.NONE",
    "insufficient_shared_snps": "OVERLAP.NONE",
    "non_finite": "INVALID_INPUT",
    "non_positive_se": "INVALID_INPUT",
    "palindromic_ambiguous": "ALLELE.PALINDROMIC_AMBIGUOUS",
    "palindromic_dropped": "ALLELE.PALINDROMIC_DROPPED",
    "source_unavailable": "SOURCE.UNAVAILABLE",
}
CORE_TO_COLOC_REASON: dict[str, str] = {
    "OVERLAP.NONE": "insufficient_shared_snps",
    "INVALID_INPUT": "non_finite",
    "ALLELE.PALINDROMIC_AMBIGUOUS": "palindromic_ambiguous",
    "ALLELE.PALINDROMIC_DROPPED": "palindromic_dropped",
    "SOURCE.UNAVAILABLE": "source_unavailable",
}


def map_coloc_reason_to_core(reason: str) -> str:
    return COLOC_TO_CORE_REASON.get(reason, f"EXT.{reason}")


def map_core_reason_to_coloc(core_reason: str) -> str:
    return CORE_TO_COLOC_REASON.get(core_reason, core_reason.lower())


# ---------------------------------------------------------------------------
# CO-1 & CO-6: Strict array-level coloc adapter + CO-7 posterior decomposition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColocArrayResult:
    pp_h0: float | None
    pp_h1: float | None
    pp_h2: float | None
    pp_h3: float | None
    pp_h4: float | None
    pp_34: float | None
    rho_4_given_34: float | None
    n_shared: int
    missing_reason: str | None
    core_missing_reason: str | None
    mode: str
    backend: str
    implementation: str


def _logsumexp(vals: np.ndarray) -> float:
    m = float(np.max(vals))
    return m + math.log(float(np.sum(np.exp(vals - m))))


def coloc_abf_arrays(
    beta1: Sequence[float],
    se1: Sequence[float],
    beta2: Sequence[float],
    se2: Sequence[float],
    *,
    snp_ids: Sequence[str] | None = None,
    a1: Sequence[str] | None = None,
    a2: Sequence[str] | None = None,
    mode: str = "VALIDATED",
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
    prior_var: float = 0.04,
) -> ColocArrayResult:
    """Stable array-level Wakefield ABF colocalization adapter (CO-1, CO-6, CO-7).

    In production `mode="VALIDATED"`, requires explicit `snp_ids`, `a1`, and `a2`
    to prove variant alignment. For simple unit fixtures, pass
    `mode="PREALIGNED_SYNTHETIC_FIXTURE"`.
    """
    if mode not in ("VALIDATED", "PREALIGNED_SYNTHETIC_FIXTURE"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    b1 = np.asarray(beta1, dtype=np.float64)
    s1 = np.asarray(se1, dtype=np.float64)
    b2 = np.asarray(beta2, dtype=np.float64)
    s2 = np.asarray(se2, dtype=np.float64)
    if not (b1.shape == s1.shape == b2.shape == s2.shape):
        raise ValueError("beta1, se1, beta2, se2 must share identical shape")

    if mode == "VALIDATED":
        if snp_ids is None or a1 is None or a2 is None:
            raise ValueError(
                "CO-6 violation: VALIDATED mode requires snp_ids, a1, and a2; "
                "use mode='PREALIGNED_SYNTHETIC_FIXTURE' only for synthetic fixtures."
            )
        if len(snp_ids) != b1.size or len(a1) != b1.size or len(a2) != b1.size:
            raise ValueError("snp_ids, a1, a2 must match array length")
        if len(set(snp_ids)) != len(snp_ids):
            raise ValueError("Duplicate variant IDs detected in snp_ids")

    mask = np.isfinite(b1) & np.isfinite(s1) & np.isfinite(b2) & np.isfinite(s2) & (s1 > 0) & (s2 > 0)
    b1, s1, b2, s2 = b1[mask], s1[mask], b2[mask], s2[mask]
    n_shared = int(b1.size)

    if n_shared < 2:
        reason = "insufficient_shared_snps"
        return ColocArrayResult(
            pp_h0=None,
            pp_h1=None,
            pp_h2=None,
            pp_h3=None,
            pp_h4=None,
            pp_34=None,
            rho_4_given_34=None,
            n_shared=n_shared,
            missing_reason=reason,
            core_missing_reason=map_coloc_reason_to_core(reason),
            mode=mode,
            backend="enter-coloc",
            implementation="enter_coloc.adapters_v31.coloc_abf_arrays",
        )

    v1 = s1 ** 2
    v2 = s2 ** 2
    r1 = prior_var / (prior_var + v1)
    r2 = prior_var / (prior_var + v2)
    l1 = 0.5 * (np.log(1.0 - r1) + r1 * ((b1 / s1) ** 2))
    l2 = 0.5 * (np.log(1.0 - r2) + r2 * ((b2 / s2) ** 2))

    lsum1 = _logsumexp(l1)
    lsum2 = _logsumexp(l2)
    lsum12 = _logsumexp(l1 + l2)

    # Exact H3 = sum_{i != j} exp(l1_i + l2_j) in log-space
    l3_terms = [float(l1[i] + l2[j]) for i in range(n_shared) for j in range(n_shared) if i != j]
    lsum_diff = _logsumexp(np.asarray(l3_terms, dtype=np.float64))

    lh0 = 0.0
    lh1 = math.log(p1) + lsum1
    lh2 = math.log(p2) + lsum2
    lh3 = math.log(p1) + math.log(p2) + lsum_diff
    lh4 = math.log(p12) + lsum12
    denom = _logsumexp(np.asarray([lh0, lh1, lh2, lh3, lh4], dtype=np.float64))

    pp0 = math.exp(lh0 - denom)
    pp1 = math.exp(lh1 - denom)
    pp2 = math.exp(lh2 - denom)
    pp3 = math.exp(lh3 - denom)
    pp4 = math.exp(lh4 - denom)
    pp34 = pp3 + pp4
    rho4 = (pp4 / pp34) if pp34 > 0.0 else None

    return ColocArrayResult(
        pp_h0=pp0,
        pp_h1=pp1,
        pp_h2=pp2,
        pp_h3=pp3,
        pp_h4=pp4,
        pp_34=pp34,
        rho_4_given_34=rho4,
        n_shared=n_shared,
        missing_reason=None,
        core_missing_reason=None,
        mode=mode,
        backend="enter-coloc",
        implementation="enter_coloc.adapters_v31.coloc_abf_arrays",
    )


# ---------------------------------------------------------------------------
# CO-2: Coloc support vs Replication separation gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColocReplicationGateOut:
    pp_h4: float | None
    coloc_supported: bool
    n_replicated_cohorts: int
    pph4_contributed_to_replication: bool


def coloc_replication_gate(
    pp_h4: float | None,
    n_replicated_cohorts: int,
    *,
    pph4_threshold: float = 0.75,
) -> ColocReplicationGateOut:
    """Enforces CO-2: a coloc PP.H4 value can NEVER increment a replication count."""
    supported = pp_h4 is not None and math.isfinite(pp_h4) and pp_h4 >= pph4_threshold
    return ColocReplicationGateOut(
        pp_h4=pp_h4,
        coloc_supported=supported,
        n_replicated_cohorts=int(n_replicated_cohorts),
        pph4_contributed_to_replication=False,
    )


# ---------------------------------------------------------------------------
# CO-10: Versioned Multi-Locus Signal Identity
# ---------------------------------------------------------------------------
class SignalTrackStatus(str, Enum):
    MATCHED = "MATCHED"
    SPLIT = "SPLIT"
    MERGED = "MERGED"
    LOST = "LOST"
    NEW = "NEW"
    AMBIGUOUS = "AMBIGUOUS"
    UNMATCHABLE = "UNMATCHABLE"


@dataclass(frozen=True)
class SignalIdentity:
    locus_id: str
    credible_set_variants: frozenset[str]
    source_phenotype: str
    reference_ld_id: str
    model_id: str

    @property
    def digest(self) -> str:
        payload = f"{self.locus_id}|{self.source_phenotype}|{self.reference_ld_id}|{','.join(sorted(self.credible_set_variants))}"
        return "sig:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def track_signal_identity(prev: SignalIdentity, candidates: Sequence[SignalIdentity]) -> SignalTrackStatus:
    """Order- and label-independent signal matching across runs (CO-10)."""
    if not prev.credible_set_variants:
        return SignalTrackStatus.UNMATCHABLE
    overlaps = [c for c in candidates if len(prev.credible_set_variants & c.credible_set_variants) > 0]
    if len(overlaps) == 0:
        return SignalTrackStatus.LOST
    if len(overlaps) == 1:
        c = overlaps[0]
        if c.credible_set_variants == prev.credible_set_variants:
            return SignalTrackStatus.MATCHED
        if prev.credible_set_variants < c.credible_set_variants:
            return SignalTrackStatus.MERGED
        return SignalTrackStatus.AMBIGUOUS
    return SignalTrackStatus.SPLIT


# ---------------------------------------------------------------------------
# CO-12: Consensus Method Dependence Graph
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MethodExecutionRecord:
    method_name: str
    model_family: str
    implementation_id: str
    input_domain_digest: str
    executed: bool
    fallback_used: bool = False


@dataclass(frozen=True)
class ConsensusIndependenceAudit:
    n_requested_methods: int
    n_executed_methods: int
    n_distinct_implementations: int
    n_distinct_model_families: int
    n_fallback_methods: int
    n_shared_input_domains: int
    equals_independent_replications: bool


def audit_consensus_independence(records: Sequence[MethodExecutionRecord]) -> ConsensusIndependenceAudit:
    """Audit whether agreeing coloc methods share inputs, models, or fallbacks (CO-12)."""
    executed = [r for r in records if r.executed]
    return ConsensusIndependenceAudit(
        n_requested_methods=len(records),
        n_executed_methods=len(executed),
        n_distinct_implementations=len({r.implementation_id for r in executed}),
        n_distinct_model_families=len({r.model_family for r in executed}),
        n_fallback_methods=sum(1 for r in executed if r.fallback_used),
        n_shared_input_domains=len({r.input_domain_digest for r in executed}),
        equals_independent_replications=False,
    )
