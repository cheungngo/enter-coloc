"""Phase 4 Consensus & Ledger Tests: 6-Method Concordance, VPVNP-Bridge-0, Oai280-B/C, Merkle."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.stage5_consensus import (
    MerkleColocLedger,
    assign_evidence_tier,
    compute_oai280b_boundary_margin,
    run_six_method_concordance,
    run_vpvnp_bridge0_gate,
    verify_oai280c_truth_table,
    vpvnp_tower_cut_fdr,
)
from enter_coloc.types import BAR_INCREMENT, EvidenceTier


class TestPhase4ConsensusAndLedger(unittest.TestCase):
    def test_six_method_concordance_shared_signal(self) -> None:
        R = make_ar1_ld(40, rho=0.80)
        zg = 8.5 * R[:, 20]
        ze = 8.0 * R[:, 20]
        res = run_six_method_concordance(zg, ze, R)
        self.assertEqual(res.n_total, 6)
        self.assertGreaterEqual(res.n_passed, 5)
        self.assertGreaterEqual(res.heidi_n_snps, 3)

    def test_oai280c_truth_table_and_fail_closed(self) -> None:
        tt = verify_oai280c_truth_table()
        self.assertTrue(tt["passed"])
        self.assertEqual(tt["states_checked"], 32)
        self.assertEqual(tt["bar_increment"], 0)

        self.assertEqual(
            assign_evidence_tier(
                association_passed=True,
                coloc_passed=True,
                finemap_passed=True,
                negative_control_passed=False,
                ld_audit_passed=True,
            ),
            EvidenceTier.H0,
        )
        self.assertEqual(
            assign_evidence_tier(
                association_passed=True,
                coloc_passed=True,
                finemap_passed=True,
                negative_control_passed=True,
                ld_audit_passed=True,
            ),
            EvidenceTier.H2_FINEMAP_COLOC,
        )

    def test_vpvnp_bridge0_negative_control_gate(self) -> None:
        gate = run_vpvnp_bridge0_gate(n_replicates=25, seed=20261213)
        self.assertTrue(gate.passed)
        self.assertLess(gate.pure_null_fp_rate, 0.05)
        self.assertLess(gate.permuted_ld_fp_rate, 0.05)
        self.assertLess(gate.shifted_window_fp_rate, 0.05)

    def test_oai280b_margin_and_tower_cut_fdr(self) -> None:
        margin = compute_oai280b_boundary_margin(0.96, 0.80, n_effective_snps=100)
        self.assertGreater(margin.margin, 0.15)
        fdr = vpvnp_tower_cut_fdr(
            locus_screen_pvalues=[1e-6, 1e-5, 0.7, 0.9],
            within_locus_signal_pvalues=[[1e-5, 0.5], [1e-4, 0.8], [0.5], [0.9]],
        )
        self.assertEqual(fdr.level1_selected_loci, (0, 1))
        self.assertIn((0, 0), fdr.level2_selected_signals)
        self.assertIn((1, 0), fdr.level2_selected_signals)

    def test_byte_identical_merkle_ledger_and_bar_increment_lock(self) -> None:
        l1 = MerkleColocLedger()
        l2 = MerkleColocLedger()
        for lg in (l1, l2):
            lg.append("LOCUS_01", {"pp_shared": 0.95123456789, "tier": "H2_FINEMAP_COLOC"})
            lg.append("LOCUS_02", {"pp_shared": 0.01234567891, "tier": "H0"})

        self.assertEqual(l1.merkle_root, l2.merkle_root)
        self.assertEqual(l1.to_canonical_json(), l2.to_canonical_json())
        self.assertTrue(l1.verify_integrity())
        self.assertEqual(BAR_INCREMENT, 0)

        with tempfile.TemporaryDirectory() as td:
            p = l1.write_atomic(Path(td) / "ledger.json")
            self.assertEqual(p.read_text(encoding="utf-8"), l2.to_canonical_json())


if __name__ == "__main__":
    unittest.main()
