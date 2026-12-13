"""Phase 1 Multi-Omics Tests: ColocBoost CoS/uCoS, SharePro ELBO, Exact 2^K & Pos-Split-A."""

from __future__ import annotations

import unittest
import numpy as np

from enter_coloc.benchmarks.simulators import make_ar1_ld, simulate_multiomics_partial_overlap
from enter_coloc.stage2_multiomics import (
    exact_2k_subset_lattice,
    run_stage2_multiomics,
)
from enter_coloc.types import PolarityCone


class TestPhase1MultiOmics(unittest.TestCase):
    def test_stage2_partial_overlap_30_percent_missing(self) -> None:
        Z, R, causal_snps = simulate_multiomics_partial_overlap(
            n_traits=8, n_snps=60, causal_snps=(15, 42), missing_rate=0.30, seed=202
        )
        res = run_stage2_multiomics(Z, R)
        self.assertGreaterEqual(len(res.boosting.cos_sets), 1)
        self.assertGreaterEqual(len(res.calibrated_cos), 1)
        # At least one calibrated CoS should identify a causal locus neighborhood with high PP_shared
        top_pp = max(
            c.lattice.pp_shared.unwrap()
            for c in res.calibrated_cos
            if c.lattice.pp_shared.is_observed
        )
        self.assertGreater(top_pp, 0.80)
        # SharePro ELBO should be finite
        self.assertTrue(all(np.isfinite(x) for x in res.sharepro.elbo_trace))

    def test_pos_split_a_concordant_and_discordant_cones(self) -> None:
        R = make_ar1_ld(40, rho=0.80)
        z_pos = np.vstack([8.0 * R[:, 20], 7.5 * R[:, 20]])
        z_neg = np.vstack([-8.0 * R[:, 20], -7.5 * R[:, 20]])
        z_disc = np.vstack([8.0 * R[:, 20], -7.5 * R[:, 20]])

        lat_pos = exact_2k_subset_lattice(z_pos)
        lat_neg = exact_2k_subset_lattice(z_neg)
        lat_disc = exact_2k_subset_lattice(z_disc)

        self.assertEqual(lat_pos.polarity_cone, PolarityCone.CONCORDANT_POSITIVE)
        self.assertEqual(lat_neg.polarity_cone, PolarityCone.CONCORDANT_NEGATIVE)
        self.assertEqual(lat_disc.polarity_cone, PolarityCone.DISCORDANT)
        self.assertGreater(lat_pos.pp_shared.unwrap(), 0.90)
        self.assertGreater(lat_disc.pp_shared.unwrap(), 0.90)

    def test_truncated_binomial_pruning_for_k_gt_12(self) -> None:
        R = make_ar1_ld(30, rho=0.80)
        # 14 traits all sharing causal SNP 15
        Z_14 = np.vstack([7.0 * R[:, 15] for _ in range(14)])
        res = exact_2k_subset_lattice(Z_14)
        self.assertFalse(res.exact_enumeration)
        self.assertTrue(res.pp_shared.is_observed)
        self.assertGreater(res.pp_shared.unwrap(), 0.90)

        # Make 14th trait pure zero/null -> leave-one-out subset must prevent false shared call
        Z_14_null = Z_14.copy()
        Z_14_null[-1, :] = 0.0
        res_null = exact_2k_subset_lattice(Z_14_null)
        self.assertLess(res_null.pp_shared.unwrap(), 0.05)


if __name__ == "__main__":
    unittest.main()
