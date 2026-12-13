# Enter-Coloc (`v1.1.0`)

**Five-Stage, GPU-Accelerated, Formally Audited Genomic Colocalization Engine**

`enter-coloc` unifies five state-of-the-art genomic colocalization frontiers—**ColocBoost** (multi-omics scaling), **SharePro** (correlated multi-signal LD), **MACA/SuSiEx** (cross-ancestry credible sets), **gpu-coloc** (batched GPU tensor throughput), and **LocusCompare2** (six-method concordance auditing)—under formal Enter-sheet and OpenAI audit certificates while preserving `BAR_INCREMENT = 0` and `⊥_MISS != 0.0`.

## Five-Stage Certified Architecture

| Stage | Frontier Mechanism | Enter-Sheet & OpenAI Certificates |
| :--- | :--- | :--- |
| **Stage 1** | Schur-Kriging LD Pre-Audit & Witness Lifting | `P2-GramRate-ST`, `Enter-Frame-Perturb-A`, `Masullo-Causal-Disp-A`, `X-Moment-Quotient-GS-A`, `Oai290-A` (`Lifted[T]`), `Oai282-A` (Z vs β scale separation) |
| **Stage 2** | Coupled Multi-Omics Variational Boosting + Exact 2^K Lattice | ColocBoost (`CoS`/`uCoS`), SharePro effect-group ELBO, `Enter-Coupled-Block-Split-A` (exact 2^K subset lattice + truncated-binomial pruning for K > 12), `Pos-Split-A` / `XI-E-Cone-A` polarity cones |
| **Stage 3** | Multi-Ancestry Fine-Mapping (`EUR`/`AFR`/`EAS`/`AMR`/`SAS`) | MACA / SuSiEx `cvCLPP`, `VPVNP-CAT0-Price-A` Fréchet-mean contraction `κ_anc`, `P1-Subspace-A` / `X-Horizon-Slack-ST` LD subspace decoupling |
| **Stage 4** | Batched 3D `[block × trait × effect_group]` GPU/CPU Kernel | PyTorch GPU kernel with automatic NumPy FP64 fallback, Parquet shard I/O, `Oai300-Paving-Audit-A` operator/HS condition monitor, `X-Kernel-IMS-A` quadratic partition-of-unity tiling |
| **Stage 5** | Six-Method Consensus, Negative Controls & Merkle Ledger | LocusCompare2 6-method audit, `VPVNP-Bridge-0` (< 0.05 FP gate), `Oai280-B` boundary margins, `Oai280-C` 32-state monotonic tier lattice, `VPVNP-Tower-Cut-A` dyadic FDR, `X-Form-Index-v4` / `Chrono-Extract-A` SHA-256 Merkle ledger (`BAR_INCREMENT = 0`) |

## Installation

```bash
pip install .
# Optional GPU / Parquet extras:
pip install ".[gpu,parquet]"
```

Compatible with `enter-core >= 0.5.0` and `enter-twas >= 1.7.0`, and runs fully standalone with only `numpy` and `scipy`.

## Quickstart (Python)

```python
import numpy as np
from enter_coloc import EnterColocPipeline, render_locuscompare_html
from enter_coloc.benchmarks import simulate_multi_ancestry_shared

strata = simulate_multi_ancestry_shared(n_snps=50, causal_snp=25, seed=303)
eur = strata["EUR"]
Z = np.vstack([eur.z_trait1, eur.z_trait2])

pipeline = EnterColocPipeline()
report = pipeline.run_locus(
    locus_id="LOCUS_DEMO_01",
    z_matrix=Z,
    ld_matrix=eur.ld_matrix,
    trait_names=["GWAS", "xQTL"],
    ancestry_strata=strata,
)

print(report.evidence_tier.value, report.merkle_entry_hash[:16])
render_locuscompare_html(report, eur.z_trait1, eur.z_trait2, eur.ld_matrix, output_path="audit.html")
```

## CLI Usage

```bash
enter-coloc run --locus-id DEMO_01 --ledger-out ledger.json
enter-coloc benchmark --smoke
enter-coloc gate --replicates 30
enter-coloc lint src/
enter-coloc claims validate
enter-coloc plot --locus-id DEMO_01 --output audit.html
```

## Testing & Verification

```bash
python -m unittest discover -s tests -v
```

## Documentation

- `docs/ARCHITECTURE.md` — Five-stage mathematical specification
- `docs/ENTER_SHEET_CROSSWALK.md` — Complete 1,518-file Enter-sheet & OpenAI audit cross-walk
- `docs/BENCHMARK_PROTOCOL.md` — Six-phase Go/No-Go validation & external replication protocol
- `notebooks/enter_coloc_colab_quickstart.py` — Reproducible Colab/HPC runner

## License

MIT License — Copyright (c) 2026 Ngo Cheung.


## What's New in v1.1.0

- **`enter-core>=0.6.0` Ecosystem Wiring (`enter_coloc._compat`)**: Added `[project.optional-dependencies] core = ["enter-core>=0.6.0"]` with lossless `to_core_lifted()` / `from_core_lifted()` / `parse_lifted_float()` bridges and automatic delegation of stratified colocalization and matched-SNP-pair LD decoupling (preserving standalone execution when `enter-core` is absent).
- **Stratified Cross-Ancestry Fine-Mapping Tiers (`enter_coloc.stage5_consensus.gates`)**: Added `classify_xanc_finemap_tier()` emitting `H2_FINEMAP_XANC`, `H1_HELD_AFR_INVERTED_LD`, `H1_HET_NOMINAL`, and `H1_MHC_UNSHRUNK` with `BAR_INCREMENT == 0` enforced structurally.
- **Stage 1 Matched-SNP-Pair LD Pre-Audit (`enter_coloc.stage1_audit.kriging`)**: Added `validate_matched_pair_ld_across_ancestries()` prior to Stage 3 SuSiEx pooling.
- **Enter-TWAS Locus Adapter (`enter_coloc.pipeline.from_enter_twas_locus`)**: Direct bridge for escalating `enter-twas` candidate loci into stratified anchor-trait colocalization + cross-ancestry LD auditing.
- **Memory-Bounded Chunked Tensor Kernel (`enter_coloc.stage4_kernel.tensor_kernel`)**: Added `run_batched_tensor_kernel_chunked()` for Colab T4/L4 GPU VRAM bounds with exact CPU/GPU parity.
