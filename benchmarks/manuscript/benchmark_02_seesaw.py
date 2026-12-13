#!/usr/bin/env python3
"""Manuscript Benchmark 02: Seesaw power budget vs posterior-support separation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from enter_coloc.power.seesaw import (
    compute_posterior_support,
    compute_seesaw_diagnostic,
    evaluate_seesaw_plugin_vs_expectation,
)
from enter_coloc.types.lifted import Lifted


def run_benchmark(seed: int = 202602) -> dict:
    scenarios = [
        {"name": "balanced_well_powered", "n1": 50000, "r2_1": 0.002, "n2": 20000, "r2_2": 0.005},
        {"name": "seesaw_bottleneck_eqtl", "n1": 200000, "r2_1": 0.001, "n2": 300, "r2_2": 0.02},
        {"name": "underpowered_both", "n1": 2000, "r2_1": 0.002, "n2": 500, "r2_2": 0.01},
    ]
    rows = []
    for idx, sc in enumerate(scenarios):
        diag = compute_seesaw_diagnostic(
            n_trait1=sc["n1"],
            r2_trait1=sc["r2_1"],
            n_trait2=sc["n2"],
            r2_trait2=sc["r2_2"],
        )
        mc = evaluate_seesaw_plugin_vs_expectation(
            n1=sc["n1"],
            n2=sc["n2"],
            r2_1=sc["r2_1"],
            r2_2=sc["r2_2"],
            n_snps=50,
            n_mc=40,
            seed=seed + idx,
        )
        post = compute_posterior_support(Lifted.observed(0.10), Lifted.observed(0.85))
        rows.append(
            {
                "scenario": sc["name"],
                "ncp_trait1": diag.ncp_trait1.unwrap(),
                "ncp_trait2": diag.ncp_trait2.unwrap(),
                "bottleneck": diag.bottleneck,
                "underpowered_warning": diag.underpowered_warning,
                "mc_summary": mc,
                "example_pp34": post.posterior_both_traits_active.unwrap(),
                "example_is_frequentist_power": post.is_frequentist_power,
            }
        )
    return {"benchmark": "benchmark_02_seesaw", "seed": seed, "rows": rows}


def main() -> int:
    out = run_benchmark()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    else:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
