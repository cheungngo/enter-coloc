"""Stage 5A: Evidence-aware multi-method concordance audit with honest BackendKind provenance (Plan Section 15).

Separates reference-validated implementations from native approximations and
exploratory diagnostics, explicitly setting concordance_is_posterior=False and
independent_replication_established=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import chi2, norm

from enter_coloc.stage2_multiomics.boosting import run_proximity_adaptive_boosting
from enter_coloc.stage2_multiomics.lattice import exact_2k_subset_lattice
from enter_coloc.stage2_multiomics.sharepro import run_sharepro_variational
from enter_coloc.stage5_consensus.r_bridge import (
    BackendKind,
    BackendProvenance,
    native_python_provenance,
)
from enter_coloc.stats.pairwise import compute_coloc_abf_from_log_bf
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import wakefield_log_abf
from enter_coloc.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class MethodAuditVote:
    """Single method's audited score, pass/fail vote, honest label, and exact backend provenance."""

    method: str
    score: Lifted[float]
    passed: bool
    threshold: float
    aux_metrics: dict[str, Any]
    backend_provenance: BackendProvenance = field(
        default_factory=lambda: native_python_provenance("run_six_method_concordance")
    )
    honest_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "honest_label": self.honest_label or self.method,
            "score": self.score.to_dict(),
            "passed": bool(self.passed),
            "threshold": float(self.threshold),
            "aux_metrics": self.aux_metrics,
            "backend_provenance": self.backend_provenance.to_dict(),
        }


@dataclass(frozen=True)
class SixMethodConcordanceResult:
    """Evidence-aware six-method concordance audit summary (not a posterior probability)."""

    votes: tuple[MethodAuditVote, ...]
    n_passed: int
    n_total: int
    concordance_fraction: float
    heidi_passed: bool
    heidi_n_snps: int
    smr_p: Lifted[float]
    heidi_p: Lifted[float]
    twas_z: Lifted[float]
    concordance_is_posterior: bool = False
    independent_replication_established: bool = False

    def method_summary(self) -> dict[str, Any]:
        n_exec = sum(1 for v in self.votes if v.score.is_observed)
        n_ref = sum(1 for v in self.votes if v.backend_provenance.reference_equivalence_verified)
        n_exp = sum(
            1
            for v in self.votes
            if v.backend_provenance.backend_kind
            in (BackendKind.NATIVE_APPROXIMATION, BackendKind.INSPIRED_DIAGNOSTIC, BackendKind.EXPERIMENTAL)
        )
        return {
            "n_requested": self.n_total,
            "n_executed": n_exec,
            "n_reference_validated": n_ref,
            "n_exploratory": n_exp,
            "n_unavailable": self.n_total - n_exec,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_passed": self.n_passed,
            "n_total": self.n_total,
            "concordance_fraction": float(self.concordance_fraction),
            "method_summary": self.method_summary(),
            "concordance_is_posterior": False,
            "independent_replication_established": False,
            "heidi_passed": bool(self.heidi_passed),
            "heidi_n_snps": int(self.heidi_n_snps),
            "smr_p": self.smr_p.to_dict(),
            "heidi_p": self.heidi_p.to_dict(),
            "twas_z": self.twas_z.to_dict(),
            "votes": [v.to_dict() for v in self.votes],
        }


def _run_smr_heidi(
    z_gwas: np.ndarray,
    z_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    min_heidi_snps: int = 3,
    heidi_p_threshold: float = 0.05,
    smr_p_threshold: float = 1e-3,
) -> tuple[Lifted[float], Lifted[float], int, bool]:
    """Z-score SMR + Z-ratio HEIDI diagnostic (exploratory; see stats.heterogeneity for effect-scale HEIDI)."""
    mask = np.isfinite(z_gwas) & np.isfinite(z_eqtl)
    idx = np.where(mask)[0]
    if idx.size == 0:
        miss = Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP, sheet_ref="LocusCompare2")
        return miss, miss, 0, False

    top_pos = int(np.argmax(np.abs(z_eqtl[idx])))
    top_snp = int(idx[top_pos])
    zg = float(z_gwas[top_snp])
    ze = float(z_eqtl[top_snp])

    denom = (zg ** 2) + (ze ** 2)
    t_smr = 0.0 if denom <= 1e-12 else float((zg ** 2) * (ze ** 2) / denom)
    p_smr = float(chi2.sf(t_smr, df=1))

    r_top = ld_matrix[top_snp, idx]
    r2_top = r_top ** 2
    heidi_sel = idx[(r2_top >= 0.05) & (r2_top <= 0.90) & (np.abs(z_eqtl[idx]) >= 2.0)]
    n_heidi = int(heidi_sel.size)

    if n_heidi < min_heidi_snps:
        heidi_p_lifted: Lifted[float] = Lifted.missing(
            MissingReason.INSUFFICIENT_INSTRUMENTS,
            sheet_ref="LocusCompare2",
            detail=f"Only {n_heidi} HEIDI instruments (< {min_heidi_snps}).",
            metrics={"heidi_n_snps": n_heidi},
        )
        return Lifted.observed(p_smr, approximate=True), heidi_p_lifted, n_heidi, False

    b_top = zg / ze if abs(ze) > 1e-8 else 0.0
    b_j = z_gwas[heidi_sel] / z_eqtl[heidi_sel]
    d = b_j - b_top
    var_d = np.maximum((1.0 / (z_eqtl[heidi_sel] ** 2)) + (1.0 / max(ze ** 2, 1e-8)), 1e-4)
    q_heidi = float(np.sum((d ** 2) / var_d))
    p_heidi = float(chi2.sf(q_heidi, df=max(n_heidi - 1, 1)))
    passed = bool(p_smr <= smr_p_threshold and p_heidi >= heidi_p_threshold)
    return Lifted.observed(p_smr, approximate=True), Lifted.observed(p_heidi, approximate=True), n_heidi, passed


def _run_twas_predixcan(
    z_gwas: np.ndarray,
    z_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    ridge: float = 0.05,
) -> Lifted[float]:
    """Compute LD-weighted xQTL association diagnostic Z-score."""
    mask = np.isfinite(z_gwas) & np.isfinite(z_eqtl)
    idx = np.where(mask)[0]
    if idx.size < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP, sheet_ref="LocusCompare2")

    w = z_eqtl[idx]
    zg = z_gwas[idx]
    R_sub = ld_matrix[np.ix_(idx, idx)]
    R_reg = 0.5 * (R_sub + R_sub.T)
    R_reg = (1.0 - ridge) * R_reg + ridge * np.eye(idx.size, dtype=np.float64)

    var_term = float(w @ R_reg @ w)
    if var_term <= 1e-12:
        return Lifted.missing(MissingReason.UNDERPOWERED_OVERLAP, sheet_ref="LocusCompare2")
    z_twas = float(np.dot(w, zg) / np.sqrt(var_term))
    return Lifted.observed(z_twas, approximate=True)


def run_six_method_concordance(
    z_gwas: np.ndarray,
    z_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    coloc_threshold: float = 0.80,
    twas_p_threshold: float = 1e-3,
) -> SixMethodConcordanceResult:
    """Run evidence-aware 6-method concordance audit with explicit BackendKind provenance."""
    zg = np.asarray(z_gwas, dtype=np.float64)
    ze = np.asarray(z_eqtl, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)
    Z2 = np.vstack([zg, ze])

    # 1. Enter-Coloc (exact active-subset ABF model)
    lat = exact_2k_subset_lattice(Z2)
    ec_passed = bool(lat.pp_shared.is_observed and lat.pp_shared.unwrap() >= coloc_threshold)
    v_enter = MethodAuditVote(
        method="Enter-Coloc",
        honest_label="Exact active-subset ABF model",
        score=lat.pp_shared,
        passed=ec_passed,
        threshold=coloc_threshold,
        aux_metrics={"polarity_cone": lat.polarity_cone.value, "lattice_mode": lat.lattice_mode.value},
        backend_provenance=native_python_provenance(
            "exact_2k_subset_lattice",
            backend_kind=BackendKind.VALIDATED_REIMPLEMENTATION,
            reference_equivalence_verified=True,
            primary_evidence_eligible=True,
        ),
    )

    # 2. ColocBoost (native proximity-adaptive boosting diagnostic)
    boost = run_proximity_adaptive_boosting(Z2, R, trait_names=("GWAS", "xQTL"))
    if boost.cos_sets:
        best_cos_score = max(c.coupled_score for c in boost.cos_sets)
        cb_score: Lifted[float] = Lifted.observed(best_cos_score, approximate=True)
        cb_passed = bool(best_cos_score >= 6.0)
    else:
        cb_score = Lifted.missing(MissingReason.NO_CONVERGENCE, sheet_ref="LocusCompare2", detail="No CoS sets detected.")
        cb_passed = False
    v_cb = MethodAuditVote(
        method="ColocBoost",
        honest_label="Native proximity-adaptive boosting diagnostic",
        score=cb_score,
        passed=cb_passed,
        threshold=6.0,
        aux_metrics={"n_cos": len(boost.cos_sets), "n_ucos": len(boost.ucos_sets)},
        backend_provenance=native_python_provenance(
            "run_proximity_adaptive_boosting",
            backend_kind=BackendKind.INSPIRED_DIAGNOSTIC,
            reference_equivalence_verified=False,
            primary_evidence_eligible=False,
        ),
    )

    # 3. SharePro (native effect-group variational model)
    sp = run_sharepro_variational(Z2, R)
    if sp.groups:
        sp_max = max(g.group_coloc_prob for g in sp.groups)
        sp_score: Lifted[float] = Lifted.observed(sp_max, approximate=True)
        sp_passed = bool(sp_max >= 0.50)
    else:
        sp_score = Lifted.missing(MissingReason.NO_CONVERGENCE, sheet_ref="LocusCompare2", detail="No SharePro groups.")
        sp_passed = False
    v_sp = MethodAuditVote(
        method="SharePro",
        honest_label="Native effect-group variational model",
        score=sp_score,
        passed=sp_passed,
        threshold=0.50,
        aux_metrics={"n_groups": len(sp.groups), "converged": sp.converged},
        backend_provenance=native_python_provenance(
            "run_sharepro_variational",
            backend_kind=BackendKind.NATIVE_APPROXIMATION,
            reference_equivalence_verified=False,
            primary_evidence_eligible=False,
        ),
    )

    # 4. SuSiE-coloc (single-effect ABF approximation via authoritative stats.pairwise)
    abf1 = wakefield_log_abf(z=zg)
    abf2 = wakefield_log_abf(z=ze)
    pw = compute_coloc_abf_from_log_bf(abf1.log_abf, abf2.log_abf, priors=ColocPriors())
    susie_score = pw.pp_h4
    susie_pass = bool(susie_score.is_observed and susie_score.unwrap() >= coloc_threshold)
    v_susie = MethodAuditVote(
        method="SuSiE-coloc",
        honest_label="Single-effect ABF approximation",
        score=susie_score,
        passed=susie_pass,
        threshold=coloc_threshold,
        aux_metrics={"abf_input_mode": abf1.input_mode.value},
        backend_provenance=native_python_provenance(
            "compute_coloc_abf_from_log_bf",
            backend_kind=BackendKind.NATIVE_APPROXIMATION,
            reference_equivalence_verified=True,
            primary_evidence_eligible=False,
        ),
    )

    # 5. SMR+HEIDI (Z-score heterogeneity approximation)
    smr_p, heidi_p, heidi_n, smr_heidi_pass = _run_smr_heidi(zg, ze, R)
    v_smr = MethodAuditVote(
        method="SMR+HEIDI",
        honest_label="Z-score heterogeneity approximation",
        score=smr_p,
        passed=smr_heidi_pass,
        threshold=1e-3,
        aux_metrics={"heidi_n_snps": heidi_n, "heidi_p": heidi_p.to_dict()},
        backend_provenance=native_python_provenance(
            "_run_smr_heidi",
            backend_kind=BackendKind.NATIVE_APPROXIMATION,
            reference_equivalence_verified=False,
            primary_evidence_eligible=False,
        ),
    )

    # 6. TWAS/PrediXcan (LD-weighted xQTL association diagnostic)
    twas_z = _run_twas_predixcan(zg, ze, R)
    if twas_z.is_observed:
        twas_p = float(2.0 * norm.sf(abs(twas_z.unwrap())))
        twas_pass = bool(twas_p <= twas_p_threshold)
    else:
        twas_p = float("nan")
        twas_pass = False
    v_twas = MethodAuditVote(
        method="TWAS/PrediXcan",
        honest_label="LD-weighted xQTL association diagnostic",
        score=twas_z,
        passed=twas_pass,
        threshold=twas_p_threshold,
        aux_metrics={"twas_p": None if not np.isfinite(twas_p) else twas_p},
        backend_provenance=native_python_provenance(
            "_run_twas_predixcan",
            backend_kind=BackendKind.INSPIRED_DIAGNOSTIC,
            reference_equivalence_verified=False,
            primary_evidence_eligible=False,
        ),
    )

    votes = (v_enter, v_cb, v_sp, v_susie, v_smr, v_twas)
    n_passed = sum(1 for v in votes if v.passed)
    return SixMethodConcordanceResult(
        votes=votes,
        n_passed=n_passed,
        n_total=len(votes),
        concordance_fraction=float(n_passed / len(votes)),
        heidi_passed=smr_heidi_pass,
        heidi_n_snps=heidi_n,
        smr_p=smr_p,
        heidi_p=heidi_p,
        twas_z=twas_z,
    )
