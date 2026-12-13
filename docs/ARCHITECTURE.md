# Enter-Coloc Five-Stage Mathematical Specification

## Stage 1 · Schur-Kriging LD Pre-Audit & Witness Lifting

Given summary statistics $(\beta_t, s_t, z_t)$ and an ancestry-matched LD panel $R_a$:

1. **Gram-Schur Positivity (`P2-GramRate-ST`)**: Symmetrize $R$, verify $\lambda_{\min}(R) \ge \tau_{\text{PSD}}$, effective rank sufficiency, and Schur complement positivity.
2. **Exact Leave-One-Out Ridge Kriging**:
   $$\hat{z}_i = R_{i,-i}(R_{-i,-i} + \lambda I)^{-1} z_{-i}, \qquad \varepsilon_{\text{LD}} = \frac{\|z - \hat{z}\|_2}{\|z\|_2}$$
   computed in $O(p^3)$ via $A = R + \lambda I$, $P = A^{-1}$, $\hat{z}_i = z_i - (Pz)_i / P_{ii}$.
3. **Quarantine & Witness Lifting (`Oai290-A`, `Oai282-A`)**: Allele-swapped and Kriging-outlier variants are quarantined as `Lifted.missing(reason, witness)` ($\bot_{\text{MISS}} \neq 0.0$). Dimensionless $Z$-scale and raw $\beta$-scale quantities are strictly separated.
4. **Spectral & Dispersion Certificates**: `Enter-Frame-Perturb-A` Weyl spectral floor, `Masullo-Causal-Disp-A` cis-window bleed check, and `X-Moment-Quotient-GS-A` weak-Z shrinkage.

## Stage 2 · Coupled Multi-Omics Variational Boosting + Exact $2^K$ Lattice

1. **Proximity-Adaptive Boosting (ColocBoost)**: Extracts candidate `CoS` (multi-trait) and `uCoS` (single-trait) confidence sets under partial SNP overlap.
2. **Sparse-Projection LD Effect Groups (SharePro)**: Coordinate-ascent variational ELBO updates resolving multiple correlated causal signals.
3. **Exact $2^K$ Subset-Lattice Posterior (`Enter-Coupled-Block-Split-A`)**:
   $$P(H_{\text{shared}} \mid D) = \frac{\exp(\ell_{\text{shared}})}{\exp(\ell_0) + \sum_{\emptyset \subset S \subset [K]} \exp(\ell_S) + \exp(\ell_{\text{indep}}) + \exp(\ell_{\text{shared}})}$$
   with exact enumeration for $K \le 12$ and truncated-binomial pruning (including all $K-1$ drop-one subsets) for $K > 12$.
4. **Biological Polarity Cones (`Pos-Split-A` / `XI-E-Cone-A`)**: Tags shared signals as `concordant_positive`, `concordant_negative`, `discordant`, or `null_cone`.

## Stage 3 · Multi-Ancestry CAT(0) Contraction & Subspace Decoupling

1. **Cross-Ancestry Pooling (MACA / SuSiEx)**: Pools log-BFs across `EUR`, `AFR`, `EAS`, `AMR`, and `SAS` strata to compute `cvCLPP` and 95% credible sets.
2. **CAT(0) Contraction (`VPVNP-CAT0-Price-A`)**: Computes $\kappa_{\text{anc}}$ measuring genuine Fréchet-mean support contraction while rejecting EUR LD plateau traps lacking non-EUR support.
3. **Subspace Decoupling (`P1-Subspace-A` / `X-Horizon-Slack-ST`)**: Principal-angle Grassmannian distance across ancestry LD subspaces.

## Stage 4 · Paving-Certified Batched 3D Tensor Kernel

1. **Batched 3D `[block × trait × effect_group]` Kernel**: PyTorch GPU `coloc.bf_bf` log-sum-exp reductions with automatic NumPy FP64 fallback and FP32/FP64 parity verification ($\le 10^{-5}$).
2. **Paving Monitor (`Oai300-Paving-Audit-A`)**: Compares operator norm vs. Hilbert-Schmidt norm and Gram condition number before committing FP32 tiles.
3. **IMS Tiling (`X-Kernel-IMS-A`)**: Quadratic partition of unity $\sum_m \chi_m^2(j) = 1$ with boundary commutator error budget.

## Stage 5 · Six-Method Consensus, Negative Controls & Merkle Ledger

1. **Six-Method Concordance (LocusCompare2)**: `Enter-Coloc`, `ColocBoost`, `SharePro`, `SuSiE-coloc`, `SMR+HEIDI`, `TWAS/PrediXcan`.
2. **Formal Gates**: `VPVNP-Bridge-0` (< 0.05 FP across pure-null, permuted-LD, and shifted-window regimes), `Oai280-B` Hoeffding boundary margins, `Oai280-C` 32-state monotonic tier lattice (`H0`, `H1`, `H2_COLOC_ONLY`, `H2_FINEMAPPED`, `H2_FINEMAP_COLOC`), and `VPVNP-Tower-Cut-A` two-level dyadic FDR.
3. **Append-Only Merkle Ledger (`X-Form-Index-v4`, `Chrono-Extract-A`, `Dual-Ledger-DM-Mind-Obs-A/B`)**: Byte-identical canonical SHA-256 Merkle ledger enforcing `BAR_INCREMENT = 0`.
