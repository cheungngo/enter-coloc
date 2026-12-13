# Enter-Coloc (`v2.0.0`)

**Five-Stage, Formally Audited Genomic Colocalization Engine**

`enter-coloc` unifies five genomic colocalization frontiers—**ColocBoost** (multi-omics scaling), **SharePro** (correlated multi-signal LD), **MACA/SuSiEx** (cross-ancestry credible sets), **gpu-coloc** (batched GPU/CPU tensor throughput), and **LocusCompare2** (six-method concordance auditing)—under a unified cancellation-free statistical kernel, five-axis partial-order evidence contracts, formal Enter-sheet & OpenAI audit certificates, and strict epistemic locks (`BAR_INCREMENT = 0`, `⊥_MISS != 0.0`).

## Five-Stage Certified Architecture

| Stage | Frontier Mechanism | Key v2.0.0 Guarantees & Certificates |
| :--- | :--- | :--- |
| **Stage 1** | Dense Unthinned Harmonization, Anti-Thinning Pre-Gate, Schur-Kriging (`kriging_rss` logLR), LD Validation & Witness Lifting | `LDValidationReport`, `Oai290-A` (`Lifted[T]` with `ObservationState` + lossless JSON round-trip), `Oai282-A` (Z vs $\hat{\beta}$ scale separation), `P2-GramRate-ST`, `Enter-Frame-Perturb-A`, `Masullo-Causal-Disp-A` |
| **Stage 2** | Coupled Multi-Omics Variational Boosting, Exact $2^{K+1}-K-1$ Lattice (`PARTITION_EXACT` / `TRUNCATED_BINOMIAL`) & Resilient xQTL Connector | ColocBoost (`CoS`/`uCoS`), SharePro effect-group ELBO, `Enter-Coupled-Block-Split-A`, `Pos-Split-A` / `XI-E-Cone-A` polarity cones |
| **Stage 3** | Multi-Ancestry Fine-Mapping (`EUR`/`AFR`/`EAS`/`AMR`/`SAS`), Credible-Set Coverage Audit & Zero-Simulation Lock | MACA / SuSiEx `cvCLPP`, `AncestryStratumEvidence`, `ZeroSimulationGuard`, `VPVNP-CAT0-Price-A`, `P1-Subspace-A` |
| **Stage 4** | Batched 3D `[block × trait × effect_group]` Kernel with Precision-Parity & Memory Planner | `ComputeBackend` (`NumpyFP64Backend` + optional PyTorch GPU), `threshold_aware_recompute`, `plan_execution_chunks`, `Oai300-Paving-Audit-A`, `X-Kernel-IMS-A` |
| **Stage 5** | Six-Method Consensus, Honest R Bridge (`BackendKind`), Physical-Coordinate 4×9 Sensitivity Grid, Five-Axis Evidence & Merkle Ledger | `BackendKind` + `honest_label`, `MultiAxisEvidence` partial order, `PosteriorSupportDiagnostics` vs `SeesawDiagnostic`, Clopper–Pearson bounds, 8 formal gate verifiers, `X-Form-Index-v4` SHA-256 Merkle ledger (`BAR_INCREMENT = 0`) |

## Installation

```bash
pip install .
# Optional GPU / Parquet / enter-core / dev extras:
pip install ".[core,gpu,parquet,dev]"
```

Runs fully standalone with only `numpy` and `scipy`, and integrates optionally with `enter-core >= 0.6.0`, `torch >= 2.2`, `pyarrow >= 14.0`, and R (`coloc`, `susieR`, `hyprcoloc`).

## CLI Usage

```bash
enter-coloc demo --locus-id DEMO_01 --ledger-out ledger.json
enter-coloc validate --input-json locus.json
enter-coloc audit-locus --input-json locus.json --output-dir audit_out/
enter-coloc run --shard locus.parquet --ld ld_matrix.npy --locus-id LOCUS_01
enter-coloc benchmark --profile smoke
enter-coloc gate --replicates 30
enter-coloc lint src/
enter-coloc claims validate
enter-coloc plot --demo --output audit.html
```

## Testing, Linting & Reproducible Manuscript Benchmarks

```bash
pytest -v
enter-coloc lint src/
enter-coloc claims validate
enter-coloc gate
make -C paper all
```

## What's New in v2.0.0

- **Unified Statistical Kernel (`stats/`)**: Consolidated Wakefield ABF, cancellation-free `log_offdiagonal_sum`, canonical pairwise `coloc.abf`, posterior summaries, validation, multivariate helpers, and SMR-HEIDI into `enter_coloc.stats`, eliminating duplicate formulas and catastrophic cancellation.
- **Five-Axis Partial-Order Evidence & Lossless `Lifted[T]` (`types/`)**: Added `ObservationState` (`OBSERVED`, `MISSING`, `NOT_RUN`), `Lifted.not_run`, lossless JSON round-tripping, `DecisionState`, `GateDecision`, `MultiAxisEvidence` with `is_evidence_leq` / `are_evidence_incomparable`, `TraitDependence`, and `HarmonizedLocus`.
- **Seesaw Power vs. Posterior Support (`power/seesaw.py`)**: Strictly separated `PosteriorSupportDiagnostics` (`PP34`, $\rho_{4\mid 34}$, `is_frequentist_power=False`) from small-effect NCP `SeesawDiagnostic` and Monte Carlo `evaluate_seesaw_plugin_vs_expectation`.
- **Honest Backend Provenance & Formal Gates (`stage5_consensus/`)**: Added `BackendKind` and `honest_label` across all six consensus methods, physical-coordinate window sensitivity with universe deduplication, exact Clopper–Pearson upper bounds, fail-closed `adjudicate_tier2_effector`, and all 8 formal gate policy verifiers.
- **Expanded Governance & Reproducibility (`governance/`, `docs/`, `schemas/`, `benchmarks/manuscript/`, `tests/reference/`)**: Upgraded AST guard to rules `EC001`–`EC012` (catching silent `.unwrap() if ... else 0.0` and fabricated `H0 = 1.0`), added `MATHEMATICAL_CLAIMS_REGISTER` (`MC-001`–`MC-005`), calibration metrics (Brier, log-score, ECE), 6 formal specification docs, JSON schemas, reference equivalence tests, and `paper/Makefile`.

## License

MIT License — Copyright (c) 2026 Ngo Cheung.
