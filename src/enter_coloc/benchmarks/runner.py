"""Six-phase Go/No-Go benchmark suite runner for Enter-Coloc (v2.0.0).

Includes:
  - Named BenchmarkProfile configurations (`smoke`, `pr`, `nightly`, `release`, `publication`)
  - Clopper-Pearson exact binomial upper bounds for uncertainty-aware FPR gating
  - Proper scoring rules (Brier score, log-score) and Expected Calibration Error (ECE)
  - Coverage / abstention reporting
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Sequence

import numpy as np

from enter_coloc.benchmarks.simulators import (
    make_ar1_ld,
    simulate_allele_swap_locus,
    simulate_eur_flatness_trap,
    simulate_multi_ancestry_shared,
    simulate_multiomics_partial_overlap,
)
from enter_coloc.governance.claims import validate_claims, validate_mathematical_claims
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.stage1_audit.kriging import schur_kriging_audit
from enter_coloc.stage2_multiomics.engine import run_stage2_multiomics
from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.stage3_ancestry.engine import run_stage3_multi_ancestry
from enter_coloc.stage4_kernel.paving import build_ims_partition_of_unity
from enter_coloc.stage4_kernel.tensor_kernel import run_batched_tensor_kernel
from enter_coloc.stage5_consensus.gates import (
    run_vpvnp_bridge0_gate,
    verify_all_gate_policies,
    verify_oai280c_truth_table,
    vpvnp_tower_cut_fdr,
)
from enter_coloc.types.rng import make_rng


class BenchmarkProfile(str, Enum):
    """Named benchmark execution profiles with calibrated replicate counts."""

    SMOKE = "smoke"
    PR = "pr"
    NIGHTLY = "nightly"
    RELEASE = "release"
    PUBLICATION = "publication"


_PROFILE_REPLICATES: dict[BenchmarkProfile, tuple[int, int, int]] = {
    # (bridge0_reps, anc_reps, batch_size)
    BenchmarkProfile.SMOKE: (15, 10, 8),
    BenchmarkProfile.PR: (40, 25, 16),
    BenchmarkProfile.NIGHTLY: (80, 40, 32),
    BenchmarkProfile.RELEASE: (120, 60, 32),
    BenchmarkProfile.PUBLICATION: (200, 100, 64),
}


def compute_calibration_metrics(
    predicted_probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute proper scoring rules (Brier score, log-score) and ECE."""
    p = np.clip(np.asarray(predicted_probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(outcomes, dtype=np.float64)
    if p.size == 0 or p.size != y.size:
        return {"brier_score": float("nan"), "log_score": float("nan"), "ece": float("nan")}
    brier = float(np.mean((p - y) ** 2))
    log_score = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(p.size)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return {
        "brier_score": round(brier, 6),
        "log_score": round(log_score, 6),
        "ece": round(float(ece), 6),
    }


def run_six_phase_benchmarks(
    smoke: bool = True,
    *,
    profile: BenchmarkProfile | None = None,
) -> dict[str, Any]:
    """Execute all six phase validation gates (Phases 0–5) and return structured results."""
    t0 = time.perf_counter()
    active_profile = profile if profile is not None else (BenchmarkProfile.SMOKE if smoke else BenchmarkProfile.PR)
    n_reps, n_anc_reps, B = _PROFILE_REPLICATES[active_profile]

    # Phase 0: Foundation lock (allele-swap detection, rank-deficient LD, pure-null < 0.05)
    z_swap, R_swap, true_swaps = simulate_allele_swap_locus(seed=101)
    aud_swap = schur_kriging_audit(z_swap, R_swap)
    swap_recall = len(set(true_swaps) & set(aud_swap.allele_swapped_indices)) / max(len(true_swaps), 1)
    bridge0 = run_vpvnp_bridge0_gate(n_replicates=n_reps, seed=20261213)
    phase0_ok = bool(swap_recall == 1.0 and bridge0.passed)

    # Phase 1: Stage 2 Multi-Omics Variational Boosting + Exact 2^K under 30% missingness
    Z_mo, R_mo, _ = simulate_multiomics_partial_overlap(n_traits=8, n_snps=50, missing_rate=0.30, seed=202)
    st2 = run_stage2_multiomics(Z_mo, R_mo)
    phase1_ok = bool(len(st2.calibrated_cos) >= 1 and st2.sharepro.groups)

    # Phase 2: Stage 3 Multi-Ancestry CAT(0) contraction & EUR-flatness rejection
    reductions: list[float] = []
    traps_rejected = 0
    cal_probs: list[float] = []
    cal_outcomes: list[int] = []
    for i in range(n_anc_reps):
        res_shared = run_stage3_multi_ancestry(simulate_multi_ancestry_shared(seed=300 + i))
        reductions.append(res_shared.cs95_reduction_fraction)
        cal_probs.append(0.95 if res_shared.certified_cv_clpp_sum.is_observed else 0.05)
        cal_outcomes.append(1)

        res_trap = run_stage3_multi_ancestry(simulate_eur_flatness_trap(seed=500 + i))
        if res_trap.certified_cv_clpp_sum.is_missing:
            traps_rejected += 1
            cal_probs.append(0.05)
        else:
            cal_probs.append(0.95)
        cal_outcomes.append(0)
    median_cs_red = float(np.median(reductions))
    trap_rej_rate = traps_rejected / max(n_anc_reps, 1)
    phase2_ok = bool(median_cs_red >= 0.30 and trap_rej_rate >= 0.95)
    cal_metrics = compute_calibration_metrics(cal_probs, cal_outcomes)

    # Phase 3: Stage 4 Paving-certified batched 3D tensor kernel + IMS partition
    rng = make_rng(707)
    K, G, P = 4, 2, 40
    R_blocks = [make_ar1_ld(P, rho=0.75) for _ in range(B)]
    Z_batch = rng.standard_normal((B, K, G, P))
    Z_batch[:, :2, 0, 20] = 7.5
    lbf_batch = wakefield_log_abf_from_z(Z_batch)
    st4 = run_batched_tensor_kernel(lbf_batch, ld_blocks=R_blocks)
    _, ims_cert = build_ims_partition_of_unity(P, [(0, 20), (20, P)], overlap_width=4, ld_matrix=R_blocks[0])
    phase3_ok = bool(st4.parity_passed and ims_cert.passed and all(c.passed for c in st4.paving_certs))

    # Phase 4: Stage 5 Consensus, Oai280-C truth table + all 8 policies, VPVNP-Tower-Cut-A, byte-identical Merkle ledger
    tt = verify_oai280c_truth_table()
    policies = verify_all_gate_policies()
    fdr_res = vpvnp_tower_cut_fdr(
        locus_screen_pvalues=[1e-6, 2e-5, 0.4, 0.8],
        within_locus_signal_pvalues=[[1e-5, 0.3], [2e-4, 0.5], [0.6], [0.9]],
    )
    pipe_a = EnterColocPipeline()
    pipe_b = EnterColocPipeline()
    R_e2e = make_ar1_ld(40, rho=0.80)
    z_shared = np.vstack([8.0 * R_e2e[:, 20], 7.5 * R_e2e[:, 20]])
    pipe_a.run_locus("LOCUS_AD_01", z_shared, R_e2e)
    pipe_b.run_locus("LOCUS_AD_01", z_shared, R_e2e)
    byte_identical = pipe_a.ledger.to_canonical_json() == pipe_b.ledger.to_canonical_json()
    phase4_ok = bool(
        tt["passed"]
        and policies["all_passed"]
        and byte_identical
        and pipe_a.ledger.verify_integrity()
        and len(fdr_res.level2_selected_signals) >= 1
    )

    # Phase 5: Claims register (corpus + mathematical claims) & end-to-end release readiness
    claims = validate_claims()
    math_claims = validate_mathematical_claims()
    phase5_ok = bool(claims["passed"] and math_claims["passed"])

    elapsed = time.perf_counter() - t0
    all_ok = bool(phase0_ok and phase1_ok and phase2_ok and phase3_ok and phase4_ok and phase5_ok)

    return {
        "mode": active_profile.value,
        "profile": active_profile.value,
        "elapsed_seconds": round(elapsed, 4),
        "all_phases_passed": all_ok,
        "calibration_metrics": cal_metrics,
        "phases": {
            "phase0_foundation": {
                "passed": phase0_ok,
                "allele_swap_recall": swap_recall,
                "vpvnp_bridge0": bridge0.to_dict(),
            },
            "phase1_multiomics": {
                "passed": phase1_ok,
                "n_calibrated_cos": len(st2.calibrated_cos),
                "n_sharepro_groups": len(st2.sharepro.groups),
            },
            "phase2_ancestry": {
                "passed": phase2_ok,
                "median_cs95_reduction": median_cs_red,
                "eur_flatness_rejection_rate": trap_rej_rate,
            },
            "phase3_kernel": {
                "passed": phase3_ok,
                "backend": st4.backend,
                "fp32_max_abs_diff": st4.fp32_max_abs_diff,
                "ims_unity_error": ims_cert.max_unity_error,
            },
            "phase4_consensus_ledger": {
                "passed": phase4_ok,
                "truth_table_states": tt["states_checked"],
                "formal_policies_passed": policies["all_passed"],
                "byte_identical_merkle": byte_identical,
                "merkle_root": pipe_a.ledger.merkle_root,
            },
            "phase5_release_claims": {
                "passed": phase5_ok,
                "resolved_claims": claims["resolved_claims"],
                "resolved_mathematical_claims": math_claims["resolved_mathematical_claims"],
                "total_surveyed_files": claims["total_surveyed_files"],
            },
        },
    }
