"""Command-line interface for enter-coloc (v1.2.0).

Subcommands:
  enter-coloc run         Run end-to-end 5-stage demo or shard audit
  enter-coloc audit-locus Dense harmonization + 4x9 sensitivity grid + pair LD + Tier-1/Tier-2 adjudication
  enter-coloc benchmark   Run the 6-phase Go/No-Go benchmark suite
  enter-coloc lint        Run the Enter-Coloc AST invariant linter
  enter-coloc claims      Validate the Enter-sheet & OpenAI claims register
  enter-coloc gate        Run VPVNP-Bridge-0 negative controls & Oai280-C truth table
  enter-coloc plot        Generate a LocusCompare2-style standalone HTML/SVG audit report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.benchmarks.runner import run_six_phase_benchmarks
from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.governance.ast_guard import lint_paths
from enter_coloc.governance.claims import validate_claims
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.stage1_audit.harmonize import DenseLocusHarmonizer, read_plink1_bim
from enter_coloc.stage1_audit.kriging import validate_matched_pair_ld_across_ancestries
from enter_coloc.stage4_kernel.parquet_io import read_summary_shard
from enter_coloc.stage5_consensus.gates import run_vpvnp_bridge0_gate, verify_oai280c_truth_table
from enter_coloc.viz import render_locuscompare_html


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _cmd_audit_locus(args: argparse.Namespace) -> int:
    """Run dense harmonization + 4x9 sensitivity grid + explicit pair LD + Tier-1/Tier-2 adjudication."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    harmonization_summary: dict[str, Any] | None = None
    snp_positions_bp: list[int] | None = None

    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        locus_id = args.locus_id or str(payload.get("locus_id", Path(args.input_json).stem))
        snp_ids = list(payload["snp_ids"])
        trait_names = list(payload.get("trait_names", ["GWAS_1", "GWAS_2"]))
        Z = np.asarray(payload["z_matrix"], dtype=np.float64)
        R = np.asarray(payload["ld_matrix"], dtype=np.float64)
        snp_positions_bp = payload.get("snp_positions_bp")
        gene_xqtl = {k: np.asarray(v, dtype=np.float64) for k, v in payload.get("gene_xqtl_z_by_gene", {}).items()}
        ld_by_anc = {k: np.asarray(v, dtype=np.float64) for k, v in payload.get("ld_by_ancestry", {}).items()}
        lead_pair = tuple(payload["lead_pair"]) if payload.get("lead_pair") else None
        window_mb = float(payload.get("window_mb", args.window_mb))
        ref_n_snps = payload.get("ref_1000g_eur_n_snps", args.ref_1000g_eur_n_snps)
    else:
        raise ValueError("--input-json is required for enter-coloc audit-locus.")

    if args.gwas_file and args.bim_file:
        ref_vars = read_plink1_bim(args.bim_file)
        harm = DenseLocusHarmonizer().harmonize_streaming_file(
            args.gwas_file,
            ref_vars,
            audit_json_path=out_dir / "harmonization_audit.json",
        )
        harmonization_summary = harm.to_audit_dict()
        artifacts["harmonization_audit.json"] = out_dir / "harmonization_audit.json"

    pipe = EnterColocPipeline(
        production_mode=not args.allow_synthetic,
        use_r_bridge=args.use_r_bridge,
    )
    rep = pipe.run_locus(
        locus_id=locus_id,
        z_matrix=Z,
        ld_matrix=R,
        trait_names=trait_names,
        snp_ids=snp_ids,
        window_mb=window_mb,
        ref_1000g_eur_n_snps=ref_n_snps,
        snp_positions_bp=snp_positions_bp,
        gene_xqtl_z_by_gene=gene_xqtl or None,
        run_sensitivity_grid=True,
    )

    pair_ld_report: dict[str, Any] | None = None
    if ld_by_anc and lead_pair and len(lead_pair) == 2:
        pair_ld_report = validate_matched_pair_ld_across_ancestries(
            ld_by_ancestry=ld_by_anc,
            snp_ids=snp_ids,
            snp_a=str(lead_pair[0]),
            snp_b=str(lead_pair[1]),
            ld_source=args.ld_source,
        )

    result_path = out_dir / "coloc_result_v2.json"
    result_doc = rep.to_dict()
    if pair_ld_report is not None:
        result_doc["matched_pair_ld"] = pair_ld_report
    if harmonization_summary is not None:
        result_doc["harmonization_audit"] = harmonization_summary
    result_path.write_text(json.dumps(result_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    artifacts["coloc_result_v2.json"] = result_path

    summary_lines = [
        f"ENTER-COLOC v{__version__} MASTER LOCUS AUDIT SUMMARY",
        f"Locus ID: {rep.locus_id}",
        f"Backend: {rep.backend_name} {rep.backend_version}",
        f"Harmonized SNPs: {rep.n_snps_harmonized}",
        f"Thinning Flag: {rep.thinning_flag}",
        f"Window Sensitivity Pass: {rep.window_sensitivity_pass}",
        f"Tier-1 Regional Verdict: {rep.tier1_regional_verdict.value}",
        f"Tier-2 Effector Verdict: {rep.tier2_effector_verdict.label}",
        f"Evidence Tier: {rep.evidence_tier.value}",
        f"BAR_INCREMENT: {rep.bar_increment} (clinical_efficacy_implied=False)",
        f"Merkle Entry Hash: {rep.merkle_entry_hash}",
    ]
    if pair_ld_report is not None:
        summary_lines.append(
            f"Pair LD ({pair_ld_report['snp1']} vs {pair_ld_report['snp2']}, {pair_ld_report['ld_source']}): "
            f"r2_EUR={pair_ld_report['r2_eur']:.4f}, r2_AFR={pair_ld_report['r2_afr']:.4f}, "
            f"attenuation={pair_ld_report['relative_attenuation_afr_vs_eur']}"
        )
    master_path = out_dir / "MASTER_summary.txt"
    master_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    artifacts["MASTER_summary.txt"] = master_path

    manifest = {
        "schema_version": "2.0",
        "locus_id": rep.locus_id,
        "enter_coloc_version": __version__,
        "files": {name: {"sha256": _sha256_file(p), "bytes": p.stat().st_size} for name, p in sorted(artifacts.items())},
    }
    manifest_path = out_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({"master_summary": str(master_path), "cache_manifest": str(manifest_path), "coloc_result_v2": str(result_path)}, indent=2))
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

    p_audit = sub.add_parser(
        "audit-locus",
        help="Run dense harmonization, 4x9 sensitivity grid, explicit pair LD, and Tier-1/Tier-2 adjudication.",
    )
    p_audit.add_argument("--input-json", type=str, required=True, help="Input locus JSON bundle.")
    p_audit.add_argument("--output-dir", type=str, required=True, help="Output directory for MASTER_summary.txt & cache_manifest.json.")
    p_audit.add_argument("--locus-id", type=str, default="", help="Optional override locus identifier.")
    p_audit.add_argument("--gwas-file", type=str, default="", help="Optional streaming GWAS file for dense harmonization.")
    p_audit.add_argument("--bim-file", type=str, default="", help="Optional PLINK1 .bim reference file.")
    p_audit.add_argument("--window-mb", type=float, default=1.0, help="Locus window size in Mb for anti-thinning gate.")
    p_audit.add_argument("--ref-1000g-eur-n-snps", type=int, default=None, help="Optional 1000G EUR biallelic SNP count in-window.")
    p_audit.add_argument("--ld-source", type=str, default="PLINK_1000G", choices=["PLINK_1000G", "ENSEMBL_REST"], help="Empirical LD source tag.")
    p_audit.add_argument("--use-r-bridge", action="store_true", help="Enable official R coloc::coloc.susie cross-verification when installed.")
    p_audit.add_argument("--allow-synthetic", action="store_true", help="Disable ZeroSimulationGuard (for synthetic benchmarks only).")
    p_audit.set_defaults(func=_cmd_audit_locus)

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
