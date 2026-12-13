"""Command-line interface for enter-coloc.

Subcommands:
  enter-coloc run       Run end-to-end 5-stage demo or shard audit
  enter-coloc benchmark Run the 6-phase Go/No-Go benchmark suite
  enter-coloc lint      Run the Enter-Coloc AST invariant linter
  enter-coloc claims    Validate the Enter-sheet & OpenAI claims register
  enter-coloc gate      Run VPVNP-Bridge-0 negative controls & Oai280-C truth table
  enter-coloc plot      Generate a LocusCompare2-style standalone HTML/SVG audit report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.benchmarks.runner import run_six_phase_benchmarks
from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.governance.ast_guard import lint_paths
from enter_coloc.governance.claims import validate_claims
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.stage4_kernel.parquet_io import read_summary_shard
from enter_coloc.stage5_consensus.gates import run_vpvnp_bridge0_gate, verify_oai280c_truth_table
from enter_coloc.viz import render_locuscompare_html


def _cmd_lint(args: argparse.Namespace) -> int:
    violations = lint_paths(args.paths)
    if violations:
        for v in violations:
            print(v.format(), file=sys.stderr)
        print(f"FAIL: {len(violations)} AST invariant violation(s) found.", file=sys.stderr)
        return 1
    print(f"OK: 0 AST invariant violations across {len(args.paths)} path(s).")
    return 0


def _cmd_claims(args: argparse.Namespace) -> int:
    res = validate_claims()
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def _cmd_gate(args: argparse.Namespace) -> int:
    bridge = run_vpvnp_bridge0_gate(n_replicates=args.replicates)
    tt = verify_oai280c_truth_table()
    out = {
        "vpvnp_bridge0": bridge.to_dict(),
        "oai280c_truth_table": tt,
        "all_passed": bool(bridge.passed and tt["passed"]),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["all_passed"] else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    res = run_six_phase_benchmarks(smoke=args.smoke)
    text = json.dumps(res, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0 if res["all_phases_passed"] else 1


def _cmd_run(args: argparse.Namespace) -> int:
    if args.shard:
        snp_ids, trait_names, Z = read_summary_shard(args.shard)
        R = make_ar1_ld(Z.shape[1], rho=0.80)
        locus_id = args.locus_id or Path(args.shard).stem
    else:
        P = 40
        R = make_ar1_ld(P, rho=0.82)
        snp_ids = [f"rs{1000 + i}" for i in range(P)]
        trait_names = ["GWAS", "eQTL_brain"]
        Z = np.vstack([8.0 * R[:, 20], 7.5 * R[:, 20]])
        locus_id = args.locus_id or "DEMO_LOCUS_01"

    pipe = EnterColocPipeline()
    rep = pipe.run_locus(locus_id, Z, R, trait_names=trait_names, snp_ids=snp_ids)
    if args.ledger_out:
        pipe.ledger.write_atomic(args.ledger_out)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    P = 40
    R = make_ar1_ld(P, rho=0.82)
    snp_ids = [f"rs{1000 + i}" for i in range(P)]
    Z = np.vstack([8.0 * R[:, 20], 7.5 * R[:, 20]])
    pipe = EnterColocPipeline()
    rep = pipe.run_locus(args.locus_id, Z, R, trait_names=["GWAS", "xQTL"], snp_ids=snp_ids)
    render_locuscompare_html(rep, Z[0], Z[1], R, snp_ids=snp_ids, output_path=args.output)
    print(f"Wrote LocusCompare2 audit HTML to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-coloc",
        description="Enter-Coloc: Five-stage formally audited genomic colocalization engine.",
    )
    parser.add_argument("--version", action="version", version=f"enter-coloc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lint = sub.add_parser("lint", help="Run AST invariant linter.")
    p_lint.add_argument("paths", nargs="+", help="Files or directories to lint.")
    p_lint.set_defaults(func=_cmd_lint)

    p_claims = sub.add_parser("claims", help="Claims register commands.")
    p_claims.add_argument("action", choices=["validate"], help="Action to execute.")
    p_claims.set_defaults(func=_cmd_claims)

    p_gate = sub.add_parser("gate", help="Run VPVNP-Bridge-0 & Oai280-C verification gates.")
    p_gate.add_argument("--replicates", type=int, default=30, help="Negative-control replicates.")
    p_gate.set_defaults(func=_cmd_gate)

    p_bench = sub.add_parser("benchmark", help="Run 6-phase Go/No-Go benchmark suite.")
    p_bench.add_argument("--smoke", action="store_true", help="Run fast CI smoke configuration.")
    p_bench.add_argument("--output", type=str, default="", help="Optional JSON output path.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_run = sub.add_parser("run", help="Run 5-stage Enter-Coloc on a shard or synthetic demo locus.")
    p_run.add_argument("--shard", type=str, default="", help="Optional Parquet/JSON shard path.")
    p_run.add_argument("--locus-id", type=str, default="", help="Locus identifier.")
    p_run.add_argument("--ledger-out", type=str, default="", help="Optional Merkle ledger output path.")
    p_run.set_defaults(func=_cmd_run)

    p_plot = sub.add_parser("plot", help="Render standalone LocusCompare2-style HTML/SVG audit report.")
    p_plot.add_argument("--locus-id", type=str, default="DEMO_LOCUS_01", help="Locus identifier.")
    p_plot.add_argument("--output", type=str, required=True, help="Output HTML file path.")
    p_plot.set_defaults(func=_cmd_plot)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
