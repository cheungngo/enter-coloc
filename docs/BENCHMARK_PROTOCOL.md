# Six-Phase Development & Benchmark Validation Protocol

Run the full automated 6-phase Go/No-Go benchmark suite via:

```bash
enter-coloc benchmark --smoke   # Fast CI smoke validation
enter-coloc benchmark           # Full simulation validation
```

## Phase Go/No-Go Gates

- **Phase 0 (Foundation Lock)**: Pure-null `pp_coloc < 0.05`; 100% allele-swap detection; 0 silent `0.0` missingness returns; CI green on Python 3.11 & 3.12.
- **Phase 1 (Multi-Omics Boosting + Exact 2^K)**: Multi-signal correlated LD with 30% missing SNP overlap (`NaN = ⊥_MISS`), calibrated `CoS`/`uCoS` and `Pos-Split-A` sign cones.
- **Phase 2 (Multi-Ancestry CAT(0) & Subspace)**: `>= 30%` median 95% `cvCLPP` credible-set size reduction vs. single-ancestry EUR while rejecting `>= 95%` of EUR-flatness false positives.
- **Phase 3 (Paving-Certified GPU/CPU Tensor Kernel)**: Batched 3D `[block × trait × effect_group]` kernel with FP32/FP64 parity within `1e-5` on all `Oai300`-certified tiles and automatic CPU fallback.
- **Phase 4 (Consensus & Governance)**: 6-method LocusCompare2 concordance, exhaustive 32-state `Oai280-C` truth-table verification (`BAR_INCREMENT = 0`), `VPVNP-Tower-Cut-A` dyadic FDR, and byte-identical `X-Form-Index-v4` Merkle ledgers.
- **Phase 5 (Release Packaging & External Replication)**: 0 AST violations (`enter-coloc lint src/`), verified `enter-coloc claims validate`, standalone LocusCompare HTML audit plots, and reproducible Colab/HPC script.
