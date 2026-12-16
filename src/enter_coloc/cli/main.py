"""Command-line interface for enter-coloc (v3.0.0 — ENTER-SIS 2.0).

Subcommands:
  enter-coloc demo        Run a clearly labeled synthetic demonstration locus
  enter-coloc run         Run 5-stage Enter-Coloc on an empirical shard + LD matrix
  enter-coloc audit-locus Dense harmonization + 4x9 sensitivity grid + pair LD + Tier-1/Tier-2 adjudication
  enter-coloc validate    Validate a saved coloc_result_v2.json report and Merkle ledger
  enter-coloc benchmark   Run the 6-phase Go/No-Go benchmark suite (with profile support)
  enter-coloc lint        Run the Enter-Coloc AST invariant linter (EC001-EC012)
  enter-coloc claims      Validate the Enter-sheet, OpenAI & Mathematical claims registers
  enter-coloc gate        Run VPVNP-Bridge-0 negative controls & all formal gate verifiers
  enter-coloc plot        Generate a LocusCompare2-style standalone HTML/SVG audit report
  enter-coloc audit-coverage       Audit dense locus completeness certificate (COLOC-05)
  enter-coloc audit-shared-signals Run authoritative ENTER-SIS 2.0 colocalization analysis (COLOC-01..08)
  enter-coloc compare-priors       Compute prior robustness sensitivity surface (COLOC-07)
  enter-coloc audit-disagreement   Classify MR-colocalization disagreements (COLOC-03)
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
from enter_coloc.benchmarks.runner import BenchmarkProfile, run_six_phase_benchmarks
from enter_coloc.benchmarks.simulators import make_ar1_ld
from enter_coloc.governance.ast_guard import lint_paths
from enter_coloc.governance.claims import validate_claims, validate_mathematical_claims
from enter_coloc.pipeline import EnterColocPipeline
from enter_coloc.stage1_audit.harmonize import DenseLocusHarmonizer, read_plink1_bim
from enter_coloc.stage1_audit.kriging import validate_matched_pair_ld_across_ancestries
from enter_coloc.stage4_kernel.parquet_io import read_summary_shard
from enter_coloc.stage5_consensus.gates import (
    run_vpvnp_bridge0_gate,
    verify_all_gate_policies,
    verify_oai280c_truth_table,
)
from enter_coloc.api_v3 import ColocPolicy, analyze_colocalization
from enter_coloc.certificates import evaluate_locus_completeness
from enter_coloc.disagreement import DisagreementPolicy, classify_mr_coloc_disagreement
from enter_coloc.sensitivity_and_phenotype import PriorGridSpec, compute_prior_robustness_surface
from enter_coloc.viz import render_locuscompare_html


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_ld_matrix(ld_path: str) -> np.ndarray:
    p = Path(ld_path)
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "ld_matrix" in data:
            return np.asarray(data["ld_matrix"], dtype=np.float64)
        return np.asarray(data, dtype=np.float64)
    return np.asarray(np.loadtxt(p), dtype=np.float64)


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
    math_res = validate_mathematical_claims()
    out = {
        **res,
        "mathematical_claims": math_res,
        "passed": bool(res["passed"] and math_res["passed"]),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


def _cmd_gate(args: argparse.Namespace) -> int:
    bridge = run_vpvnp_bridge0_gate(n_replicates=args.replicates)
    tt = verify_oai280c_truth_table()
    policies = verify_all_gate_policies()
    out = {
        "vpvnp_bridge0": bridge.to_dict(),
        "oai280c_truth_table": tt,
        "formal_gate_policies": policies,
        "all_passed": bool(bridge.passed and tt["passed"] and policies["all_passed"]),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["all_passed"] else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    profile = BenchmarkProfile(args.profile) if args.profile else (
        BenchmarkProfile.SMOKE if args.smoke else BenchmarkProfile.PR
    )
    res = run_six_phase_benchmarks(smoke=(profile == BenchmarkProfile.SMOKE), profile=profile)
    text = json.dumps(res, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0 if res["all_phases_passed"] else 1


def _run_synthetic_demo(locus_id: str, ledger_out: str = "") -> int:
    P = 40
    R = make_ar1_ld(P, rho=0.82)
    snp_ids = [f"rs{1000 + i}" for i in range(P)]
    trait_names = ["GWAS", "eQTL_brain"]
    Z = np.vstack([8.0 * R[:, 20], 7.5 * R[:, 20]])
    pipe = EnterColocPipeline(production_mode=False)
    rep = pipe.run_locus(
        locus_id,
        Z,
        R,
        trait_names=trait_names,
        snp_ids=snp_ids,
        ld_provenance="synthetic_demo",
        analysis_mode="demo",
    )
    if ledger_out:
        pipe.ledger.write_atomic(ledger_out)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Explicitly run a synthetic demonstration locus."""
    return _run_synthetic_demo(args.locus_id or "DEMO_LOCUS_01", ledger_out=args.ledger_out)


def _cmd_run(args: argparse.Namespace) -> int:
    if args.shard:
        snp_ids, trait_names, Z = read_summary_shard(args.shard)
        locus_id = args.locus_id or Path(args.shard).stem
        if args.ld:
            R = _load_ld_matrix(args.ld)
            ld_prov = "empirical"
            mode = "production"
            prod_mode = not args.allow_synthetic
        elif args.allow_synthetic:
            print(
                "WARNING: --allow-synthetic specified with --shard; using synthetic AR(1) LD (analysis_mode='simulation').",
                file=sys.stderr,
            )
            R = make_ar1_ld(Z.shape[1], rho=0.80)
            ld_prov = "synthetic_ar1"
            mode = "simulation"
            prod_mode = False
        else:
            print(
                "ERROR: --shard requires an empirical LD matrix via --ld <path> "
                "(synthetic AR(1) LD is forbidden for real data; pass --allow-synthetic only for simulations).",
                file=sys.stderr,
            )
            return 2

        pipe = EnterColocPipeline(production_mode=prod_mode)
        rep = pipe.run_locus(
            locus_id,
            Z,
            R,
            trait_names=trait_names,
            snp_ids=snp_ids,
            ld_provenance=ld_prov,
            analysis_mode=mode,
        )
        if args.ledger_out:
            pipe.ledger.write_atomic(args.ledger_out)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    # No --shard provided: run explicitly tagged synthetic demo for backward compatibility
    print(
        "NOTE: Running synthetic demo locus (analysis_mode='demo'); use 'enter-coloc demo' or supply --shard and --ld for real data.",
        file=sys.stderr,
    )
    return _run_synthetic_demo(args.locus_id or "DEMO_LOCUS_01", ledger_out=args.ledger_out)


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
        primary_ancestry = payload.get("primary_ancestry")
        all_genes_tested = payload.get("all_regional_genes_tested", None)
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
        primary_ancestry=primary_ancestry,
        window_mb=window_mb,
        ref_1000g_eur_n_snps=ref_n_snps,
        snp_positions_bp=snp_positions_bp,
        gene_xqtl_z_by_gene=gene_xqtl or None,
        all_regional_genes_tested=all_genes_tested,
        run_sensitivity_grid=True,
        analysis_mode="simulation" if args.allow_synthetic else "production",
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
        f"Analysis Mode: {rep.analysis_mode}",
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


def _cmd_validate(args: argparse.Namespace) -> int:
    """Validate a saved coloc_result_v2.json report against schema invariants."""
    report_path = Path(args.report)
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    required_keys = (
        "schema_version",
        "locus_id",
        "backend_name",
        "backend_version",
        "n_snps_harmonized",
        "thinning_flag",
        "tier1_regional_verdict",
        "tier2_effector_verdict",
        "evidence_tier",
        "bar_increment",
        "clinical_efficacy_implied",
        "merkle_entry_hash",
    )
    for k in required_keys:
        if k not in doc:
            errors.append(f"Missing required key: {k}")
    if doc.get("bar_increment") != 0:
        errors.append(f"BAR_INCREMENT violation: {doc.get('bar_increment')} != 0")
    if doc.get("clinical_efficacy_implied") is not False:
        errors.append("clinical_efficacy_implied must be False.")
    out = {
        "report": str(report_path),
        "schema_version": doc.get("schema_version"),
        "locus_id": doc.get("locus_id"),
        "errors": errors,
        "passed": len(errors) == 0,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


def _cmd_plot(args: argparse.Namespace) -> int:
    if args.report:
        payload = json.loads(Path(args.report).read_text(encoding="utf-8"))
        # If payload is a locus input bundle with z_matrix + ld_matrix, run and plot
        if "z_matrix" in payload and "ld_matrix" in payload:
            Z = np.asarray(payload["z_matrix"], dtype=np.float64)
            R = np.asarray(payload["ld_matrix"], dtype=np.float64)
            snp_ids = list(payload.get("snp_ids", [f"rs{i}" for i in range(Z.shape[1])]))
            trait_names = list(payload.get("trait_names", ["GWAS", "xQTL"]))
            locus_id = str(payload.get("locus_id", args.locus_id))
            pipe = EnterColocPipeline()
            rep = pipe.run_locus(locus_id, Z, R, trait_names=trait_names, snp_ids=snp_ids)
            render_locuscompare_html(rep, Z[0], Z[1], R, snp_ids=snp_ids, output_path=args.output)
            print(f"Wrote LocusCompare2 audit HTML from {args.report} to {args.output}")
            return 0
        # Otherwise render summary HTML directly from saved report JSON
        html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>Enter-Coloc Locus Audit — {payload.get('locus_id', 'unknown')}</title></head>"
            f"<body><h1>Enter-Coloc Locus Audit: {payload.get('locus_id', 'unknown')}</h1>"
            f"<pre>{json.dumps(payload, indent=2)}</pre></body></html>"
        )
        Path(args.output).write_text(html, encoding="utf-8")
        print(f"Wrote saved report audit HTML from {args.report} to {args.output}")
        return 0

    # Synthetic demo fallback (with explicit notice)
    if not args.demo:
        print(
            "NOTE: No --report provided; rendering synthetic demo plot (pass --report <json> for real data or --demo explicitly).",
            file=sys.stderr,
        )
    P = 40
    R = make_ar1_ld(P, rho=0.82)
    snp_ids = [f"rs{1000 + i}" for i in range(P)]
    Z = np.vstack([8.0 * R[:, 20], 7.5 * R[:, 20]])
    pipe = EnterColocPipeline()
    rep = pipe.run_locus(
        args.locus_id,
        Z,
        R,
        trait_names=["GWAS", "xQTL"],
        snp_ids=snp_ids,
        ld_provenance="synthetic_demo",
        analysis_mode="demo",
    )
    render_locuscompare_html(rep, Z[0], Z[1], R, snp_ids=snp_ids, output_path=args.output)
    print(f"Wrote LocusCompare2 audit HTML to {args.output}")
    return 0




def _load_json_records(path_str: str) -> list[dict[str, Any]]:
    p = Path(path_str)
    if p.is_dir():
        records: list[dict[str, Any]] = []
        for jf in sorted(p.glob("*.json")):
            obj = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                records.extend(obj)
            elif isinstance(obj, dict):
                records.append(obj)
        return records
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return [obj]
    raise ValueError(f"Expected JSON object or list in {path_str}.")


def _cmd_audit_coverage(args: argparse.Namespace) -> int:
    """COLOC-05: Audit dense locus completeness certificate from a locus JSON."""
    payload = json.loads(Path(args.locus_json).read_text(encoding="utf-8"))
    n_aligned = int(payload["n_aligned_variants"]) if "n_aligned_variants" in payload else len(payload["log_bf_trait1"])
    n_ref = int(payload["n_reference_variants"]) if "n_reference_variants" in payload and payload["n_reference_variants"] is not None else n_aligned
    n_gwas = int(payload["n_gwas_variants"]) if "n_gwas_variants" in payload and payload["n_gwas_variants"] is not None else n_aligned
    n_qtl = int(payload["n_qtl_variants"]) if "n_qtl_variants" in payload and payload["n_qtl_variants"] is not None else n_aligned
    n_shared = int(payload["n_shared_variants"]) if "n_shared_variants" in payload and payload["n_shared_variants"] is not None else n_aligned
    n_ambig = int(payload["n_ambiguous_variants"]) if "n_ambiguous_variants" in payload and payload["n_ambiguous_variants"] is not None else 0
    lead_cov = float(payload["lead_signal_coverage"]) if "lead_signal_coverage" in payload and payload["lead_signal_coverage"] is not None else 1.0
    sel_status = str(payload["selection_filter_status"]) if "selection_filter_status" in payload and payload["selection_filter_status"] is not None else "FULL_SUMMARY"
    pag_complete = bool(payload["pagination_complete"]) if "pagination_complete" in payload and payload["pagination_complete"] is not None else True

    cert = evaluate_locus_completeness(
        n_reference_variants=n_ref,
        n_gwas_variants=n_gwas,
        n_qtl_variants=n_qtl,
        n_shared_variants=n_shared,
        n_aligned_variants=n_aligned,
        n_ambiguous_variants=n_ambig,
        lead_signal_coverage=lead_cov,
        selection_filter_status=sel_status,
        pagination_complete=pag_complete,
        min_aligned_variants=int(args.min_aligned),
        min_reference_coverage=float(args.min_ref_coverage),
        min_lead_signal_coverage=float(args.min_lead_coverage),
    )
    out = {
        "schema_version": "ENTER-SIS-2.0",
        "command": "audit-coverage",
        "locus_id": str(payload["locus_id"]) if "locus_id" in payload else Path(args.locus_json).stem,
        "certificate": cert.to_dict(),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if cert.is_identifiable else 1


def _cmd_audit_shared_signals(args: argparse.Namespace) -> int:
    """COLOC-01..08: Run authoritative ENTER-SIS 2.0 colocalization analysis."""
    payload = json.loads(Path(args.locus_json).read_text(encoding="utf-8"))
    pol = ColocPolicy(
        min_aligned_variants=int(args.min_aligned),
        run_prior_sensitivity=not bool(args.no_sensitivity),
    )
    res = analyze_colocalization(
        locus=payload,
        model=str(args.model),
        policy=pol,
    )
    print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    return 0 if res.completeness_certificate.is_identifiable else 1


def _cmd_compare_priors(args: argparse.Namespace) -> int:
    """COLOC-07: Compute prior robustness surface across a locus JSON or directory of results."""
    records = _load_json_records(args.results_path)
    spec = PriorGridSpec(decision_threshold=float(args.threshold))
    surfaces: list[dict[str, Any]] = []
    any_failed = False
    for idx, rec in enumerate(records):
        locus_id = str(rec["locus_id"]) if "locus_id" in rec else f"record_{idx}"
        lbf1 = np.asarray(rec["log_bf_trait1"], dtype=np.float64)
        lbf2 = np.asarray(rec["log_bf_trait2"], dtype=np.float64)
        vids = rec["variant_ids"] if "variant_ids" in rec else None
        surf = compute_prior_robustness_surface(lbf1, lbf2, grid=spec, variant_ids=vids)
        if surf.n_eligible_models == 0:
            any_failed = True
        surfaces.append({"locus_id": locus_id, "prior_robustness_surface": surf.to_dict()})
    out = {
        "schema_version": "ENTER-SIS-2.0",
        "command": "compare-priors",
        "n_records": len(surfaces),
        "results": surfaces,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if (len(surfaces) > 0 and not any_failed) else 1


def _cmd_audit_disagreement(args: argparse.Namespace) -> int:
    """COLOC-03: Classify MR-colocalization disagreements for a JSON record, list, or directory."""
    records = _load_json_records(args.results_path)
    pol = DisagreementPolicy(
        pp34_min_support=float(args.pp34_min_support),
        min_aligned_variants=int(args.min_aligned),
    )
    classified: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for idx, rec in enumerate(records):
        locus_id = str(rec["locus_id"]) if "locus_id" in rec else f"record_{idx}"
        mr_p = float(rec["mr_p"]) if "mr_p" in rec and rec["mr_p"] is not None else None
        mr_beta = float(rec["mr_beta"]) if "mr_beta" in rec and rec["mr_beta"] is not None else None
        pp_h3 = float(rec["pp_h3"]) if "pp_h3" in rec and rec["pp_h3"] is not None else None
        pp_h4 = float(rec["pp_h4"]) if "pp_h4" in rec and rec["pp_h4"] is not None else None
        n_aligned = int(rec["n_aligned_variants"]) if "n_aligned_variants" in rec and rec["n_aligned_variants"] is not None else None
        het = bool(rec["heterogeneous_signals"]) if "heterogeneous_signals" in rec and rec["heterogeneous_signals"] is not None else False
        ident = bool(rec["model_identifiable"]) if "model_identifiable" in rec and rec["model_identifiable"] is not None else True

        rep = classify_mr_coloc_disagreement(
            mr_p=mr_p,
            mr_beta=mr_beta,
            pp_h3=pp_h3,
            pp_h4=pp_h4,
            n_aligned_variants=n_aligned,
            heterogeneous_signals=het,
            model_identifiable=ident,
            policy=pol,
        )
        key = rep.relationship.value
        counts[key] = (counts[key] + 1) if key in counts else 1
        classified.append({"locus_id": locus_id, "disagreement": rep.to_dict()})

    out = {
        "schema_version": "ENTER-SIS-2.0",
        "command": "audit-disagreement",
        "n_records": len(classified),
        "relationship_counts": counts,
        "results": classified,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-coloc",
        description="Enter-Coloc v3.0.0 (ENTER-SIS 2.0): Five-stage formally audited genomic colocalization engine.",
    )
    parser.add_argument("--version", action="version", version=f"enter-coloc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lint = sub.add_parser("lint", help="Run AST invariant linter (EC001-EC012).")
    p_lint.add_argument("paths", nargs="+", help="Files or directories to lint.")
    p_lint.set_defaults(func=_cmd_lint)

    p_claims = sub.add_parser("claims", help="Claims register commands.")
    p_claims.add_argument("action", choices=["validate"], help="Action to execute.")
    p_claims.set_defaults(func=_cmd_claims)

    p_gate = sub.add_parser("gate", help="Run VPVNP-Bridge-0 & formal gate policy verifiers.")
    p_gate.add_argument("--replicates", type=int, default=30, help="Negative-control replicates.")
    p_gate.set_defaults(func=_cmd_gate)

    p_bench = sub.add_parser("benchmark", help="Run 6-phase Go/No-Go benchmark suite.")
    p_bench.add_argument("--smoke", action="store_true", help="Run fast CI smoke configuration.")
    p_bench.add_argument(
        "--profile",
        type=str,
        default="",
        choices=["smoke", "pr", "nightly", "release", "publication"],
        help="Named benchmark profile.",
    )
    p_bench.add_argument("--output", type=str, default="", help="Optional JSON output path.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_demo = sub.add_parser("demo", help="Run a clearly labeled synthetic demonstration locus.")
    p_demo.add_argument("--locus-id", type=str, default="DEMO_LOCUS_01", help="Demo locus identifier.")
    p_demo.add_argument("--ledger-out", type=str, default="", help="Optional Merkle ledger output path.")
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run 5-stage Enter-Coloc on an empirical shard + LD matrix.")
    p_run.add_argument("--shard", type=str, default="", help="Parquet/JSON summary shard path.")
    p_run.add_argument("--ld", type=str, default="", help="Empirical LD matrix path (.npy, .json, or whitespace text).")
    p_run.add_argument("--locus-id", type=str, default="", help="Locus identifier.")
    p_run.add_argument("--ledger-out", type=str, default="", help="Optional Merkle ledger output path.")
    p_run.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic AR(1) LD (simulations only).")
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

    p_val = sub.add_parser("validate", help="Validate a saved coloc_result_v2.json report.")
    p_val.add_argument("--report", type=str, required=True, help="Path to coloc_result_v2.json.")
    p_val.set_defaults(func=_cmd_validate)

    p_plot = sub.add_parser("plot", help="Render standalone LocusCompare2-style HTML/SVG audit report.")
    p_plot.add_argument("--report", type=str, default="", help="Path to saved report or locus JSON bundle.")
    p_plot.add_argument("--demo", action="store_true", help="Render synthetic demonstration plot.")
    p_plot.add_argument("--locus-id", type=str, default="DEMO_LOCUS_01", help="Locus identifier.")
    p_plot.add_argument("--output", type=str, required=True, help="Output HTML file path.")
    p_plot.set_defaults(func=_cmd_plot)

    p_cov = sub.add_parser("audit-coverage", help="Audit dense locus completeness certificate (COLOC-05).")
    p_cov.add_argument("locus_json", type=str, help="Path to locus JSON file.")
    p_cov.add_argument("--min-aligned", type=int, default=100, help="Minimum aligned variants required.")
    p_cov.add_argument("--min-ref-coverage", type=float, default=0.50, help="Minimum reference coverage fraction.")
    p_cov.add_argument("--min-lead-coverage", type=float, default=0.80, help="Minimum lead signal coverage fraction.")
    p_cov.set_defaults(func=_cmd_audit_coverage)

    p_shared = sub.add_parser("audit-shared-signals", help="Run ENTER-SIS 2.0 colocalization analysis (COLOC-01..08).")
    p_shared.add_argument("locus_json", type=str, help="Path to locus JSON file.")
    p_shared.add_argument("--model", type=str, default="abf", help="Colocalization model (abf, coloc_abf, exact_abf, multi_signal).")
    p_shared.add_argument("--min-aligned", type=int, default=100, help="Minimum aligned variants required.")
    p_shared.add_argument("--no-sensitivity", action="store_true", help="Disable prior robustness surface sweep.")
    p_shared.set_defaults(func=_cmd_audit_shared_signals)

    p_priors = sub.add_parser("compare-priors", help="Compute prior robustness sensitivity surface (COLOC-07).")
    p_priors.add_argument("results_path", type=str, help="Path to locus JSON or directory of locus JSONs.")
    p_priors.add_argument("--threshold", type=float, default=0.75, help="PP.H4 decision threshold.")
    p_priors.set_defaults(func=_cmd_compare_priors)

    p_dis = sub.add_parser("audit-disagreement", help="Classify MR-colocalization disagreements (COLOC-03).")
    p_dis.add_argument("results_path", type=str, help="Path to JSON record, list, or directory of results.")
    p_dis.add_argument("--pp34-min-support", type=float, default=0.50, help="Weak joint posterior guard threshold.")
    p_dis.add_argument("--min-aligned", type=int, default=100, help="Minimum aligned variants required.")
    p_dis.set_defaults(func=_cmd_audit_disagreement)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
