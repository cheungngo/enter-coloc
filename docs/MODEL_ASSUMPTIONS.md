# Model Assumptions (`enter-coloc` v2.0.0)

Every statistical estimator in `enter-coloc` records its explicit modeling assumptions in structured provenance objects (`TraitDependence`, `LDValidationReport`, `BackendKind`, `InputProvenance`).

1. **Single-Causal-Variant ABF Assumption (`stats/pairwise.py`):**
   Standard Wakefield `coloc.abf` assumes at most one causal variant per trait in the tested region. Multi-signal loci require SuSiE/SharePro decomposition (`stage2_multiomics/sharepro.py`, `stage5_consensus/r_bridge.py` with `coloc.susie`).
2. **Sample Overlap & Trait Dependence (`types/dependence.py`):**
   Marginal ABF products assume independent summary statistics (`model_assumption = "independent_marginal_abf_product"`). When sample overlap is present or unknown, `TraitDependence` explicitly records `DependenceStatus` (`INDEPENDENT`, `OVERLAPPING_UNKNOWN_COV`, `OVERLAPPING_ADJUSTED`, `DEPENDENCE_UNKNOWN`) rather than silently assuming independence.
3. **Reference LD Panel Fidelity (`ld/validation.py`, `stage1_audit/kriging.py`):**
   LD matrices must be symmetric, unit-diagonal, and positive semidefinite (within tolerance). Non-PSD or rank-deficient matrices fail closed (`LD_MISMATCH`). Production paths reject synthetic AR(1) LD matrices (`ZERO_SIMULATION_LOCK`).
4. **Effect-Size Scale Separation (`types/locus.py`, `stats/wakefield.py`):**
   $Z$-scores are never silently substituted for $\hat{\beta}$ (`Oai282-A`). Quantified $\hat{\beta}$ + $\mathrm{SE}$ inputs are preferred; $Z$-only inputs explicitly declare their assumed variance scale.
5. **Cross-Ancestry Effect Heterogeneity (`ancestry/models.py`):**
   Multi-ancestry fine-mapping tracks ancestry-specific LD matrices, allele frequencies, and Cochran's $Q_{\text{Het}}$ heterogeneity rather than assuming homogeneous effect sizes across ancestries.
6. **Physical Window Definition (`stage5_consensus/sensitivity.py`):**
   Window sensitivity grids (±250 kb, ±500 kb, ±1 Mb, Berisa–Pickrell) require physical genomic coordinates (`pos_bp`) and deduplicated variant universes.
