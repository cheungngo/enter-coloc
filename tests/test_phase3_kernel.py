"""Phase 3 Tensor Kernel Tests: 3D Batched Kernel, Oai300 Paving, X-Kernel-IMS-A, Parquet IO."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.stage2_multiomics.sharepro import wakefield_log_abf_from_z
from enter_coloc.stage4_kernel import (
    build_ims_partition_of_unity,
    oai300_paving_audit,
    read_summary_shard,
    run_batched_tensor_kernel,
    write_summary_shard,
)
from enter_coloc.types.rng import make_rng


class TestPhase3Kernel(unittest.TestCase):
    def test_batched_3d_kernel_paving_and_fp32_parity(self) -> None:
        rng = make_rng(707)
        B, K, G, P = 6, 3, 2, 40
        R_blocks = [make_ar1_ld(P, rho=0.75) for _ in range(B)]
        Z = rng.standard_normal((B, K, G, P))
        Z[:, 0, 0, 18] = 8.0
        Z[:, 1, 0, 18] = 7.5
        # Inject missing SNPs (⊥_MISS)
        Z[0, 0, 0, 3] = np.nan
        lbf = wakefield_log_abf_from_z(Z)

        res = run_batched_tensor_kernel(lbf, ld_blocks=R_blocks)
        self.assertEqual(res.pp_h4.shape, (B, K, K, G))
        self.assertEqual(res.elbo_3d.shape, (B, K, G))
        self.assertTrue(res.parity_passed)
        self.assertLessEqual(res.fp32_max_abs_diff, 1e-5)
        self.assertGreater(float(np.mean(res.pp_h4[:, 0, 1, 0])), 0.90)
        self.assertTrue(all(c.passed for c in res.paving_certs))

    def test_ims_partition_of_unity_exact_quadratic_sum(self) -> None:
        P = 60
        R = make_ar1_ld(P, rho=0.8)
        chi, cert = build_ims_partition_of_unity(
            P, [(0, 20), (20, 40), (40, 60)], overlap_width=5, ld_matrix=R
        )
        self.assertEqual(chi.shape, (3, P))
        self.assertTrue(cert.passed)
        self.assertLess(cert.max_unity_error, 1e-12)
        np.testing.assert_allclose(np.sum(chi ** 2, axis=0), np.ones(P), atol=1e-12)

    def test_oai300_paving_detects_ill_conditioned_block(self) -> None:
        R_good = make_ar1_ld(25, rho=0.7)
        cert_good = oai300_paving_audit(R_good)
        self.assertTrue(cert_good.fp32_certified)

        R_bad = np.ones((25, 25), dtype=np.float64)
        R_bad[0, 1] = -5.0
        R_bad[1, 0] = -5.0
        cert_bad = oai300_paving_audit(R_bad, ridge_lambda=1e-4)
        self.assertFalse(cert_bad.fp32_certified)

    def test_shard_io_preserves_missing_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            Z = np.array([[1.5, np.nan, -3.2], [2.1, 4.4, np.nan]], dtype=np.float64)
            out = write_summary_shard(Path(td) / "shard.parquet", ["rs1", "rs2", "rs3"], ["GWAS", "eQTL"], Z)
            ids, traits, Z_back = read_summary_shard(out)
            self.assertEqual(ids, ["rs1", "rs2", "rs3"])
            self.assertEqual(traits, ["GWAS", "eQTL"])
            self.assertTrue(np.isnan(Z_back[0, 1]))
            self.assertTrue(np.isnan(Z_back[1, 2]))
            self.assertAlmostEqual(Z_back[0, 0], 1.5)


if __name__ == "__main__":
    unittest.main()
