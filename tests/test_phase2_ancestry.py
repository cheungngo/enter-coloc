"""Phase 2 Multi-Ancestry Tests: SuSiEx cvCLPP, VPVNP-CAT0-Price-A κ_anc & P1-Subspace-A."""

from __future__ import annotations

import unittest
import numpy as np

from enter_coloc.benchmarks.simulators import (
    simulate_eur_flatness_trap,
    simulate_multi_ancestry_shared,
)
from enter_coloc.stage3_ancestry import run_stage3_multi_ancestry
from enter_coloc.types import MissingReason


class TestPhase2MultiAncestry(unittest.TestCase):
    def test_multi_ancestry_cs95_narrowing_over_30_percent(self) -> None:
        reductions = []
        for seed in range(300, 315):
            strata = simulate_multi_ancestry_shared(n_snps=50, causal_snp=25, seed=seed)
            res = run_stage3_multi_ancestry(strata)
            self.assertTrue(res.cat0_cert.passed)
            self.assertTrue(res.certified_cv_clpp_sum.is_observed)
            self.assertIn(25, res.pooling.credible_set_95)
            self.assertGreater(res.cat0_cert.kappa_anc, 0.0)
            reductions.append(res.cs95_reduction_fraction)
        self.assertGreaterEqual(float(np.median(reductions)), 0.30)

    def test_eur_flatness_trap_rejected_at_least_95_percent(self) -> None:
        n_trials = 20
        rejected = 0
        for seed in range(500, 500 + n_trials):
            strata = simulate_eur_flatness_trap(n_snps=50, causal_snp=25, seed=seed)
            res = run_stage3_multi_ancestry(strata)
            if res.certified_cv_clpp_sum.is_missing:
                self.assertIn(MissingReason.EUR_LD_FLATNESS_REJECTED, res.certified_cv_clpp_sum.reasons)
                self.assertTrue(res.cat0_cert.eur_flatness_trap_flagged)
                rejected += 1
        self.assertGreaterEqual(rejected / n_trials, 0.95)

    def test_subspace_decoupling_diagnostic(self) -> None:
        strata = simulate_multi_ancestry_shared(seed=303)
        res = run_stage3_multi_ancestry(strata)
        self.assertIn("EUR_vs_AFR", res.subspace_cert.pairwise_decoupling)
        self.assertGreaterEqual(res.subspace_cert.max_decoupling, 0.0)
        self.assertLessEqual(res.subspace_cert.max_decoupling, 1.0)


if __name__ == "__main__":
    unittest.main()
