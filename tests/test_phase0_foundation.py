"""Phase 0 Foundation Tests: Oai290-A, Oai282-A, P2-GramRate-ST, Enter-Coupled-Block-Split-A."""

from __future__ import annotations

import unittest
import numpy as np

from enter_coloc.benchmarks.simulators import make_ar1_ld, simulate_allele_swap_locus
from enter_coloc.stage1_audit import (
    compute_beta_to_z,
    masullo_cis_bleed_check,
    moment_quotient_shrinkage,
    schur_kriging_audit,
    weyl_spectral_floor,
)
from enter_coloc.stage2_multiomics.lattice import exact_2k_subset_lattice
from enter_coloc.types import (
    BAR_INCREMENT,
    Lifted,
    MissingReason,
    MissingValueError,
    ScaledQuantity,
    ScaleMismatchError,
    ScaleTag,
)
from enter_coloc.types.rng import make_rng


class TestPhase0Foundation(unittest.TestCase):
    def test_oai290a_lifted_missing_never_equals_zero(self) -> None:
        m = Lifted.missing(MissingReason.MISSING_SNP, detail="absent from panel")
        self.assertTrue(m.is_missing)
        self.assertFalse(m.is_observed)
        self.assertNotEqual(m, 0.0)
        self.assertNotEqual(m, Lifted.observed(0.0))
        with self.assertRaises(MissingValueError):
            m.unwrap()
        with self.assertRaises(TypeError):
            bool(m)

    def test_oai282a_scale_separation(self) -> None:
        q_beta = ScaledQuantity(value=0.15, scale=ScaleTag.BETA_SCALE, se=0.03)
        self.assertAlmostEqual(q_beta.to_z().value, 5.0, places=8)
        with self.assertRaises(ScaleMismatchError):
            q_beta.require_scale(ScaleTag.Z_SCALE)

        lifted_q, z_arr = compute_beta_to_z(np.array([0.1, np.nan, 0.2]), np.array([0.02, 0.02, 0.0]))
        self.assertTrue(lifted_q[0].is_observed)
        self.assertTrue(lifted_q[1].is_missing)
        self.assertTrue(lifted_q[2].is_missing)
        self.assertTrue(np.isnan(z_arr[1]))
        self.assertTrue(np.isnan(z_arr[2]))

    def test_allele_swap_100_percent_detection_and_quarantine(self) -> None:
        z_corrupt, R, true_swaps = simulate_allele_swap_locus(seed=101)
        res = schur_kriging_audit(z_corrupt, R)
        self.assertTrue(res.gram_schur_passed)
        self.assertTrue(set(true_swaps).issubset(set(res.allele_swapped_indices)))
        for idx in true_swaps:
            self.assertTrue(res.lifted_z[idx].is_missing)
            self.assertIn(MissingReason.ALLELE_SWAP_QUARANTINED, res.lifted_z[idx].reasons)

    def test_rank_deficient_and_non_psd_ld_fail_closed(self) -> None:
        p = 20
        R_bad = np.ones((p, p), dtype=np.float64)
        R_bad[0, 1] = -2.0
        R_bad[1, 0] = -2.0
        z = np.ones(p, dtype=np.float64) * 3.0
        res = schur_kriging_audit(z, R_bad)
        self.assertFalse(res.gram_schur_passed)
        self.assertTrue(res.eps_ld.is_missing)
        self.assertEqual(res.n_quarantined, p)

    def test_pure_null_trait2_sweep_below_005(self) -> None:
        rng = make_rng(999)
        R = make_ar1_ld(40, rho=0.8)
        L = np.linalg.cholesky(R + 1e-6 * np.eye(40))
        for z1_peak in [3.0, 5.0, 7.0, 9.0]:
            z1 = z1_peak * R[:, 20] + 0.3 * (L @ rng.standard_normal(40))
            z2_null = 0.5 * (L @ rng.standard_normal(40))
            lat = exact_2k_subset_lattice(np.vstack([z1, z2_null]))
            self.assertTrue(lat.pp_shared.is_observed)
            self.assertLess(lat.pp_shared.unwrap(), 0.05)

    def test_stage1_spectral_weyl_masullo_moment_quotient(self) -> None:
        R = make_ar1_ld(30, rho=0.7)
        weyl = weyl_spectral_floor(R)
        self.assertTrue(weyl.passed)
        bleed = masullo_cis_bleed_check(R, core_slice=slice(5, 25), bleed_budget=0.5)
        self.assertTrue(bleed.passed)
        z = np.zeros(30, dtype=np.float64)
        z[15] = 8.0
        z[0] = np.nan
        shrunk, factor = moment_quotient_shrinkage(z)
        self.assertTrue(np.isnan(shrunk[0]))
        self.assertGreater(factor, 0.5)
        self.assertEqual(BAR_INCREMENT, 0)


if __name__ == "__main__":
    unittest.main()
