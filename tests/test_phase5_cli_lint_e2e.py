"""Phase 5 End-to-End Pipeline, AST Linter, Claims Register, CLI & Viz Tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from enter_coloc.benchmarks import run_six_phase_benchmarks
from enter_coloc.benchmarks.simulators import make_ar1_ld, simulate_multi_ancestry_shared
from enter_coloc.cli.main import main as cli_main
from enter_coloc.governance import lint_paths, lint_source_text, validate_claims
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.types import EvidenceTier
from enter_coloc.viz import render_locuscompare_html


class TestPhase5EndToEndAndGovernance(unittest.TestCase):
    def test_end_to_end_pipeline_five_stages(self) -> None:
        strata = simulate_multi_ancestry_shared(n_snps=50, causal_snp=25, seed=303)
        eur = strata["EUR"]
        Z = np.vstack([eur.z_trait1, eur.z_trait2])
        pipe = EnterColocPipeline()
        rep = pipe.run_locus("LOCUS_MULTIANCS_01", Z, eur.ld_matrix, ancestry_strata=strata)
        self.assertEqual(rep.evidence_tier, EvidenceTier.H2_FINEMAP_COLOC)
        self.assertEqual(rep.bar_increment, 0)
        self.assertTrue(pipe.ledger.verify_integrity())

        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "audit.html"
            html_str = render_locuscompare_html(rep, eur.z_trait1, eur.z_trait2, eur.ld_matrix, output_path=html_path)
            self.assertIn("Enter-Coloc Locus Audit", html_str)
            self.assertTrue(html_path.exists())

    def test_ast_guard_zero_violations_on_src_and_catches_bad_code(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "enter_coloc"
        violations = lint_paths([src_dir])
        self.assertEqual(violations, [], msg="\n".join(v.format() for v in violations))

        bad_src = (
            "import numpy as np\n"
            "x = np.nan_to_num(y)\n"
            "df = s.fillna(0)\n"
            "BAR_INCREMENT = 1\n"
            "d = defaultdict(int)\n"
        )
        caught = lint_source_text(bad_src, "bad.py")
        self.assertGreaterEqual(len(caught), 4)

    def test_claims_register_validates_1518_corpus(self) -> None:
        res = validate_claims()
        self.assertTrue(res["passed"])
        self.assertEqual(res["total_surveyed_files"], 1518)
        self.assertEqual(res["partition_sum"], 1518)
        self.assertEqual(res["bar_increment"], 0)

    def test_six_phase_benchmark_smoke(self) -> None:
        res = run_six_phase_benchmarks(smoke=True)
        self.assertTrue(res["all_phases_passed"], msg=str(res))

    def test_cli_subcommands(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src" / "enter_coloc")
        self.assertEqual(cli_main(["lint", src_dir]), 0)
        self.assertEqual(cli_main(["claims", "validate"]), 0)
        self.assertEqual(cli_main(["gate", "--replicates", "10"]), 0)
        with tempfile.TemporaryDirectory() as td:
            plot_out = str(Path(td) / "demo.html")
            ledger_out = str(Path(td) / "ledger.json")
            self.assertEqual(cli_main(["run", "--ledger-out", ledger_out]), 0)
            self.assertEqual(cli_main(["plot", "--output", plot_out]), 0)
            self.assertTrue(Path(plot_out).exists())
            self.assertTrue(Path(ledger_out).exists())


if __name__ == "__main__":
    unittest.main()
