"""Synthetic simulators and 6-phase Go/No-Go benchmark harness."""

from enter_coloc.benchmarks.runner import run_six_phase_benchmarks
from enter_coloc.benchmarks.simulators import (
    make_ar1_ld,
    make_block_ld,
    simulate_allele_swap_locus,
    simulate_eur_flatness_trap,
    simulate_multi_ancestry_shared,
    simulate_multiomics_partial_overlap,
)

__all__ = [
    "make_ar1_ld",
    "make_block_ld",
    "run_six_phase_benchmarks",
    "simulate_allele_swap_locus",
    "simulate_eur_flatness_trap",
    "simulate_multi_ancestry_shared",
    "simulate_multiomics_partial_overlap",
]
