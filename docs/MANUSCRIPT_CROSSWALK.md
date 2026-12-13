# Manuscript Crosswalk (`enter-coloc` v2.0.0)

This crosswalk maps every formal claim, statistical estimator, and engineering invariant in `enter-coloc` v2.0.0 to its implementing module, formal status (`verified_proof`, `theorem_level_derivation`, `exact_finite_enumeration`, `asymptotic_approximation`, `heuristic_diagnostic`, `software_invariant`), and automated test coverage.

| Claim ID | Manuscript Concept | Status | Implementing Module(s) | Automated Verification |
| :--- | :--- | :--- | :--- | :--- |
| **MC-001** | Exact Wakefield log-ABF & cancellation-free log-sum-exp `H0..H4` posteriors (`log_offdiagonal_sum`) | `verified_proof` | `stats/logspace.py`, `stats/wakefield.py`, `stats/pairwise.py` | `tests/reference/coloc/test_pairwise_equivalence.py`, `tests/test_v200_comprehensive_upgrade.py` |
| **MC-002** | Exact $2^{K+1}-K-1$ multi-trait subset lattice + `PARTITION_EXACT` vs `TRUNCATED_BINOMIAL` | `exact_finite_enumeration` | `stage2_multiomics/lattice.py` | `tests/test_phase1_multiomics.py`, `tests/test_v200_comprehensive_upgrade.py` |
| **MC-003** | Monotonic partial order on 5-axis `MultiAxisEvidence` and 32-state `Oai280-C` gate truth table (`BAR_INCREMENT = 0`) | `verified_proof` | `types/evidence.py`, `stage5_consensus/gates.py` | `tests/test_phase4_consensus_ledger.py`, `tests/test_v200_comprehensive_upgrade.py` |
| **MC-004** | Exact Clopper–Pearson upper confidence bound for empirical false-positive / negative-control gates | `verified_proof` | `stage5_consensus/gates.py` (`exact_binomial_upper_bound`) | `tests/test_v200_comprehensive_upgrade.py` |
| **MC-005** | Small-effect NCP seesaw approximation ($\lambda_k \approx N_k R_k^2$) & posterior-support separation (`PP34`, $\rho_{4\mid 34}$) | `asymptotic_approximation` | `power/seesaw.py` | `tests/test_v200_comprehensive_upgrade.py`, `benchmarks/manuscript/benchmark_02_seesaw.py` |
| **EC-001..020** | Enter-sheet & OpenAI governance corpus (`Oai290-A`, `Oai282-A`, `Oai280-B/C`, `P2-GramRate-ST`, `VPVNP-Bridge-0`, `X-Form-Index-v4`, `ZERO_SIMULATION_LOCK`, `ANTI_THINNING_PRE_GATE`) | `software_invariant` | `governance/claims.py`, `governance/ast_guard.py`, `pipeline.py` | `enter-coloc claims validate`, `enter-coloc lint src/`, `enter-coloc gate` |
