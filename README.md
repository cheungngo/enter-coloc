# Enter-Coloc (`v1.2.0`)

**Five-Stage, GPU-Accelerated, Formally Audited Genomic Colocalization Engine**

`enter-coloc` unifies five state-of-the-art genomic colocalization frontiers—**ColocBoost** (multi-omics scaling), **SharePro** (correlated multi-signal LD), **MACA/SuSiEx** (cross-ancestry credible sets), **gpu-coloc** (batched GPU tensor throughput), and **LocusCompare2** (six-method concordance auditing)—under formal Enter-sheet and OpenAI audit certificates while preserving `BAR_INCREMENT = 0` and `⊥_MISS != 0.0`.

## Five-Stage Certified Architecture

| Stage | Frontier Mechanism | Enter-Sheet & OpenAI Certificates |
| :--- | :--- | :--- |
| **Stage 1** | Dense Unthinned Harmonization, Anti-Thinning Pre-Gate, Schur-Kriging (`kriging_rss` logLR) & Witness Lifting | `P2-GramRate-ST`, `Enter-Frame-Perturb-A`, `Masullo-Causal-Disp-A`, `X-Moment-Quotient-GS-A`, `Oai290-A` (`Lifted[T]`), `Oai282-A` (Z vs β scale separation) |
| **Stage 2** | Coupled Multi-Omics Variational Boosting, Exact 2^K Lattice & Resilient xQTL Connector | ColocBoost (`CoS`/`uCoS`), SharePro effect-group ELBO, `Enter-Coupled-Block-Split-A` (exact 2^K subset lattice + truncated-binomial pruning for K > 12), `Pos-Split-A` / `XI-E-Cone-A` polarity cones |
| **Stage 3** | Multi-Ancestry Fine-Mapping (`EUR`/`AFR`/`EAS`/`AMR`/`SAS`) & Zero-Simulation Lock | MACA / SuSiEx `cvCLPP`, `ZeroSimulationGuard`, `VPVNP-CAT0-Price-A` Fréchet-mean contraction `κ_anc`, `P1-Subspace-A` / `X-Horizon-Slack-ST` LD subspace decoupling |
| **Stage 4** | Batched 3D `[block × trait × effect_group]` GPU/CPU Kernel | PyTorch GPU kernel with automatic NumPy FP64 fallback, Parquet shard I/O, `Oai300-Paving-Audit-A` operator/HS condition monitor, `X-Kernel-IMS-A` quadratic partition-of-unity tiling |
| **Stage 5** | Six-Method Consensus, R Bridge, 4×9 Sensitivity Grid, Tier-1/Tier-2 Separation & Merkle Ledger | LocusCompare2 6-method audit, `RColocVerifier` (`coloc::coloc.susie`), `WindowPriorSensitivityGrid`, `VPVNP-Bridge-0` (< 0.05 FP gate), `Oai280-B` boundary margins, `Oai280-C` 32-state monotonic tier lattice, `VPVNP-Tower-Cut-A` dyadic FDR, `X-Form-Index-v4` / `Chrono-Extract-A` SHA-256 Merkle ledger (`BAR_INCREMENT = 0`) |

## Installation

```bash
pip install .
# Optional GPU / Parquet / enter-core extras:
pip install ".[core,gpu,parquet]"
```

Compatible with `enter-core >= 0.6.0` and `enter-twas >= 1.8.0`, and runs fully standalone with only `numpy` and `scipy`.

## CLI Usage

```bash
enter-coloc audit-locus --input-json locus.json --output-dir audit_out/
enter-coloc run --locus-id DEMO_01 --ledger-out ledger.json
enter-coloc benchmark --smoke
enter-coloc gate --replicates 30
enter-coloc lint src/
enter-coloc claims validate
enter-coloc plot --locus-id DEMO_01 --output audit.html
```

## Testing & Verification

```bash
pytest -v
enter-coloc lint src/
enter-coloc claims validate
```

## What's New in v1.2.0

- **Stage 1 Dense Unthinned Harmonization & Anti-Thinning Guard (`stage1_audit/harmonize.py`, `kriging.py`)**: Added `DenseLocusHarmonizer` (PLINK1 `.bed/.bim/.fam` binary reader, native GLGC 2021 `POOLED_ALT_AF`/`ALT_FREQ`/`AF_ALT` and PGC3 `FCON`/`FCAS`/`IMPINFO` schemas, strict strand/palindrome alignment, and SHA-256 `harmonization_audit.json`), Anti-Thinning Pre-Gate (`THINNED_DENSITY_WARNING` blocking `H2` promotion below 150 SNPs/Mb or 50% 1000G EUR coverage), and `kriging_rss` LD-mismatch filter (`logLR > 2 & |z| > 2`).
- **Stage 2 & Stage 5 Official R Bridge, 4×9 Sensitivity Grid & Resilient xQTL (`r_bridge.py`, `sensitivity.py`, `xqtl_io.py`)**: Added zero-dependency `RColocVerifier` (`coloc::coloc.abf`, `coloc::runsusie` + `coloc::coloc.susie`, `hyprcoloc::hyprcoloc`) with `BackendProvenance` on every `MethodAuditVote`, `WindowPriorSensitivityGrid` (±250 kb / ±500 kb / ±1 Mb / Berisa–Pickrell × 9 priors) with `H3_DISTINCT_SIGNALS_IN_LD` flagging, and `ResilientXQTLConnector` (Bryois 2022, GTEx v8, eQTL Catalogue v3→v2 with explicit HTTP 410/404 `Lifted.missing` handling).
- **Stage 3 Zero-Simulation Lock & Empirical Multi-Ancestry LD (`susiex.py`, `ast_guard.py`, `kriging.py`, `gates.py`)**: Quarantined AR(1) simulators to `benchmarks/simulators.py` with runtime `ZeroSimulationGuard` + AST `ZERO_SIMULATION_LOCK`, emitting `AWAITING_EMPIRICAL_1000G_PLINK` (`⊥_MISS`) when 1000G panels are unmounted; upgraded `validate_matched_pair_ld_across_ancestries()` with GRCh37/38 positions, per-ancestry EAFs, attenuation, and `ld_source`, and wired empirical Cochran's `Q_Het` into `classify_xanc_finemap_tier()`.
- **Tier-1 Regional vs. Tier-2 Effector Separation, Schema v2 & `audit-locus` CLI (`pipeline.py`, `schemas/coloc_result_v2.json`, `cli/main.py`)**: Split `LocusAuditReport` into `tier1_regional_verdict` and `tier2_effector_verdict` (requiring all-gene ±1 Mb xQTL + SMR-HEIDI `P_HEIDI > 0.05` to prevent single-gene bias), published `schemas/coloc_result_v2.json`, and added `enter-coloc audit-locus` outputting `MASTER_summary.txt`, `coloc_result_v2.json`, and SHA-256 `cache_manifest.json`.

## License

MIT License — Copyright (c) 2026 Ngo Cheung.
