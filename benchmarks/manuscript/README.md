# Reproducible Manuscript Benchmarks (`enter-coloc` v2.0.0)

Deterministic benchmark scripts reproducing core tables and invariants:

- `benchmark_01_subset_leakage.py` — Exact $2^{K+1} - K - 1$ multi-trait lattice enumeration and posterior conservation.
- `benchmark_02_seesaw.py` — Seesaw NCP bottleneck diagnostic, Monte Carlo $\mathbb{E}[\mathrm{PP}(H_4)]$ vs plug-in $\mathrm{PP}(H_4)$, and posterior-support separation.
- `benchmark_03_tier_lattice.py` — Exhaustive verification of all 8 formal gate policies (`Oai280-C`, `BAR_INCREMENT = 0`, Tier-2 fail-closed) and exact Clopper–Pearson bounds.

Run all benchmarks from the repository root via `make -C paper all` or individually with `python3 benchmarks/manuscript/benchmark_01_subset_leakage.py`.
