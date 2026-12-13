#!/usr/bin/env python3
"""Manuscript Benchmark 03: Oai280-C 32-state tier lattice & 8 formal gate policy audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from enter_coloc.stage5_consensus.gates import (
    exact_binomial_upper_bound,
    verify_all_gate_policies,
)


def run_benchmark() -> dict:
    policy_report = verify_all_gate_policies()
    cp_0_30 = exact_binomial_upper_bound(0, 30, alpha=0.05)
    cp_1_100 = exact_binomial_upper_bound(1, 100, alpha=0.05)
    return {
        "benchmark": "benchmark_03_tier_lattice",
        "all_policies_passed": policy_report["all_passed"],
        "bar_increment": policy_report["bar_increment"],
        "checks": policy_report["checks"],
        "exact_binomial_upper_bound_0_of_30": round(cp_0_30, 6),
        "exact_binomial_upper_bound_1_of_100": round(cp_1_100, 6),
    }


def main() -> int:
    out = run_benchmark()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    else:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
