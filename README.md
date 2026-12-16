# Enter-Coloc (`v3.1.0` — ENTER-SIS 2.0)

**Five-Stage, Formally Audited Genomic Colocalization Engine**

`enter-coloc` unifies five genomic colocalization frontiers—**ColocBoost** (multi-omics scaling), **SharePro** (correlated multi-signal LD), **MACA/SuSiEx** (cross-ancestry credible sets), **gpu-coloc** (batched GPU/CPU tensor throughput), and **LocusCompare2** (six-method concordance auditing)—under the **ENTER-SIS 2.0** scientific interface standard: cancellation-free statistical kernels, mandatory posterior decomposition with weak-joint-posterior guards, MR–colocalization disagreement classification, dense locus completeness certificates, prior robustness surfaces, molecular phenotype hierarchy tracking, and strict epistemic locks (`BAR_INCREMENT = 0`, `⊥_MISS != 0.0`, zero replication derived from `PP.H4`).

## Five-Stage Certified Architecture

| Stage | Frontier Mechanism | Key v3.1.0 Guarantees & Certificates |
| :--- | :--- | :--- |
| **Stage 1** | Dense Unthinned Harmonization, Anti-Thinning Pre-Gate, Schur-Kriging (`kriging_rss` logLR), LD Validation & Witness Lifting | `DenseLocusCompletenessCertificate` (`COLOC-05`), `LDValidationReport`, `Oai290-A` (`Lifted[T]` with `ObservationState` + lossless JSON round-trip), `Oai282-A` (Z vs $\hat{\beta}$ scale separation) |
| **Stage 2** | Coupled Multi-Omics Variational Boosting, Exact $2^{K+1}-K-1$ Lattice (`PARTITION_EXACT` / `TRUNCATED_BINOMIAL`) & Resilient xQTL Connector | `SignalPairEvidence` (`COLOC-04`), `MolecularPhenotypeNode` (`COLOC-08`), ColocBoost (`CoS`/`uCoS`), SharePro effect-group ELBO |
| **Stage 3** | Multi-Ancestry Fine-Mapping (`EUR`/`AFR`/`EAS`/`AMR`/`SAS`), Credible-Set Coverage Audit & Zero-Simulation Lock | MACA / SuSiEx `cvCLPP`, `AncestryStratumEvidence`, `ZeroSimulationGuard` |
| **Stage 4** | Batched 3D `[block × trait × effect_group]` Kernel with Precision-Parity & Memory Planner | `ComputeBackend` (`NumpyFP64Backend` + optional PyTorch GPU), `threshold_aware_recompute`, `plan_execution_chunks` |
| **Stage 5** | Authoritative ENTER-SIS 2.0 Entry Point, MR–Coloc Disagreement Audit, Prior Robustness Surface, Six-Method Consensus & Merkle Ledger | `analyze_colocalization` (`COLOC-01`), mandatory `PP34` + guarded `rho_4_given_34` (`COLOC-02`), `MRColocRelationship` (`COLOC-03`), `PriorRobustnessSurface` (`COLOC-07`), `ColocBackendCertificate`, `BAR_INCREMENT = 0` |

## Installation

```bash
pip install .
# Optional GPU / Parquet / enter-core / dev extras:
pip install ".[core,gpu,parquet,dev]"
```

Runs fully standalone with only `numpy` and `scipy`, and integrates optionally with `enter-core >= 2.0.0`, `torch >= 2.2`, `pyarrow >= 14.0`, and R (`coloc`, `susieR`, `hyprcoloc`).

## CLI Usage

```bash
enter-coloc audit-coverage locus.json
enter-coloc audit-shared-signals locus.json
enter-coloc compare-priors results/
enter-coloc audit-disagreement results/
enter-coloc demo --locus-id DEMO_01 --ledger-out ledger.json
enter-coloc validate --report coloc_result_v2.json
enter-coloc audit-locus --input-json locus.json --output-dir audit_out/
enter-coloc run --shard locus.parquet --ld ld_matrix.npy --locus-id LOCUS_01
enter-coloc benchmark --profile smoke
enter-coloc gate --replicates 30
enter-coloc lint src/
enter-coloc claims validate
enter-coloc plot --demo --output audit.html
```

## Testing & Linting

```bash
pytest -q tests
enter-coloc lint src/enter_coloc/
enter-coloc claims validate
enter-coloc gate
```

## What's New in v3.1.0 (ENTER-SIS 2.0)

- **Authoritative Versioned Entry Point & Cancellation-Free Kernel (`api_v3.py`, COLOC-01/02/06)**: Added `analyze_colocalization(locus, model, priors, ld_reference=None, policy=None)` returning `ColocalizationAnalysisResult` with mandatory `pp34 = pp_h3 + pp_h4`, weak-joint-posterior-guarded `rho_4_given_34` (`E103-10`), `ColocBackendCertificate` (never silently swallowing backend errors), `ColocEvidenceCeiling` (`BAR_INCREMENT = 0`, never deriving independent replication from `pp_h4 >= 0.75`, fail-closed validation gates `E103-23`, clinical annotation isolation `E103-24`), and `compute_exact_coloc_abf_cancellation_free` ($O(M)$ log-domain prefix/suffix $S_3$).
- **MR–Colocalization Disagreement Classifier (`disagreement.py`, COLOC-03)**: Added `MRColocRelationship` enum and `classify_mr_coloc_disagreement` handling Study 103EvA cases (`IL1RL1` distinct signals `E103-09`, `CYSLTR1/2` insufficient joint support `E103-10`, `PDE4C` coverage-limited `E103-11`).
- **Dense Locus Completeness & Multi-Signal Exports (`certificates.py`, COLOC-04/05)**: Added `DenseLocusCompletenessCertificate` emitting `COLOCALIZATION_UNIDENTIFIABLE_DUE_TO_COVERAGE` on under-covered loci and `SignalPairEvidence` / `MultiSignalColocExport` preserving rejected and unidentifiable signal pairs.
- **Prior Robustness Surfaces & Molecular Phenotype Hierarchy (`sensitivity_and_phenotype.py`, COLOC-07/08)**: Added `PriorRobustnessSurface` (tipping points, stability, universe deduplication) and `MolecularPhenotypeNode` (`Gene -> Transcript -> Exon/Junction -> Protein`) keeping splice-junction colocalization at junction level unless isoform attribution is verified.
- **ENTER-SIS 2.0 CLI & CI (`cli/main.py`, `.github/workflows/ci.yml`)**: Added `audit-coverage`, `audit-shared-signals`, `compare-priors`, and `audit-disagreement` subcommands plus GitHub Actions CI for Python 3.11 and 3.12.

## License

MIT License — Copyright (c) 2026 Ngo Cheung.

## v3.1.0 (ENTER-SIS 2.0 Plan I & II Complete)
- Added `enter_coloc.adapters_v31`: strict `coloc_abf_arrays` adapter, `coloc_replication_gate` (`PP.H4` cannot increment replication), round-trip missing-reason mapping to `enter-core`, order-independent `SignalIdentity` tracking, and `ConsensusIndependenceAudit`.
- Aligned `_compat.py` floor to `enter-core>=2.1.0` with narrow `ModuleNotFoundError` handling, added `compatibility.toml`, `CHANGELOG.md`, and CI.
