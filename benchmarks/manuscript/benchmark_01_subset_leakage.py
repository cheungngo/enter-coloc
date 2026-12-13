#!/usr/bin/env python3
"""Manuscript Benchmark 01: Multi-trait subset leakage & exact 2^(K+1)-K-1 lattice audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from enter_coloc.stage2_multiomics.lattice import (
    LatticeConfig,
    LatticeMode,
    compute_exact_partition_posteriors,
    exact_2k_subset_lattice,
)
from enter_coloc.types.rng import make_rng


def run_benchmark(seed: int = 202601) -> dict:
    rng = make_rng(seed)
    results = []
    for k in (2, 3, 4, 6):
        n_snps = 40
        z_mat = rng.normal(0.0, 0.5, size=(k, n_snps))
        z_mat[0, 5] = 6.5
        z_mat[1, 5] = 6.0
        res = exact_2k_subset_lattice(
            z_mat,
            config=LatticeConfig(mode=LatticeMode.ACTIVE_SUBSET_EXACT),
        )
        part = compute_exact_partition_posteriors(z_mat ** 2 * 0.4, max_k=6)
        results.append(
            {
                "k_traits": k,
                "expected_hypotheses_2k1_minus_k_minus_1": (2 ** (k + 1)) - k - 1,
                "mode": res.lattice_mode.value,
                "hypotheses_evaluated": res.hypotheses_evaluated,
                "best_subset": list(res.best_subset),
                "pp_shared": round(float(res.pp_shared.unwrap()), 6) if res.pp_shared.is_observed else None,
                "pp_subset_max": round(float(res.pp_subset_max.unwrap()), 6) if res.pp_subset_max.is_observed else None,
                "partition_posterior_sum": round(sum(part.values()), 12),
            }
        )
    return {"benchmark": "benchmark_01_subset_leakage", "seed": seed, "rows": results}


def main() -> int:
    out = run_benchmark()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    else:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
