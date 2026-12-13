# Statistical Specification (`enter-coloc` v2.0.0)

## 1. Unified Pairwise Colocalization Kernel (`stats/`)

All pairwise ABF colocalization computations across `stage5_consensus/methods.py`, `stage5_consensus/sensitivity.py`, and `power/seesaw.py` delegate to the single canonical kernel in `enter_coloc.stats`:

1. **Wakefield Approximate Bayes Factor (`stats/wakefield.py`):**
   Given effect estimate $\hat{\beta}_j$, standard error $s_j > 0$ (variance $V_j = s_j^2$), and prior variance $W > 0$:
   $$r_j = \frac{W}{V_j + W}, \qquad z_j = \frac{\hat{\beta}_j}{s_j}, \qquad \log \mathrm{ABF}_j = \frac{1}{2}\left[\log(1 - r_j) + r_j z_j^2\right].$$
   When only $Z$-scores are provided (`EffectScale.Z_ONLY`), the kernel requires an explicit `assumed_se_variance` and records `exact_beta_se = False` in provenance rather than silently treating $Z$ as $\hat{\beta}$.

2. **Cancellation-Free Pairwise Posteriors (`stats/pairwise.py`, `stats/logspace.py`):**
   For $m$ shared variants with log-ABFs $\ell^{(1)}, \ell^{(2)}$ and prior vector $(p_1, p_2, p_{12})$ satisfying $p_1 > 0, p_2 > 0, p_{12} > 0$:
   - $\log S_0 = 0$
   - $\log S_1 = \log p_1 + \mathrm{LSE}(\ell^{(1)})$
   - $\log S_2 = \log p_2 + \mathrm{LSE}(\ell^{(2)})$
   - $\log S_3 = \log p_1 + \log p_2 + \mathrm{LSE}_{i \neq j}(\ell^{(1)}_i + \ell^{(2)}_j)$
   - $\log S_4 = \log p_{12} + \mathrm{LSE}_i(\ell^{(1)}_i + \ell^{(2)}_i)$

   Critically, $\mathrm{LSE}_{i \neq j}(\ell^{(1)}_i + \ell^{(2)}_j)$ is computed via `log_offdiagonal_sum` using an exact $\mathcal{O}(m)$ prefix/suffix or max-split decomposition that **never subtracts two exponentials**, preventing catastrophic cancellation when a single causal SNP dominates both traits.

## 2. Posterior Support vs. Frequentist Power (`power/seesaw.py`)

- **Posterior Support (`PosteriorSupportDiagnostics`):**
  - `posterior_both_traits_active` $= \mathrm{PP}(H_3) + \mathrm{PP}(H_4)$
  - `conditional_shared_posterior` $= \mathrm{PP}(H_4) / (\mathrm{PP}(H_3) + \mathrm{PP}(H_4))$
  - Explicitly tagged `is_frequentist_power = False`.
- **Seesaw Power Budget (`SeesawDiagnostic`):**
  - Small-effect NCP approximation $\lambda_k \approx N_k R_k^2$ (or observed peak $Z_k^2$ fallback).
  - Bottleneck trait $\arg\min_k \lambda_k$, flagging `underpowered_warning = True` when $\min_k \lambda_k < 16.0$ (configurable).
- **Monte Carlo Design Power (`evaluate_seesaw_plugin_vs_expectation`):**
  - Estimates $\mathbb{E}[\mathrm{PP}(H_4)]$ under simulated sampling noise and reports it separately from deterministic plug-in $\mathrm{PP}(H_4 \mid Z = \mathbb{E}[Z])$.

## 3. Multi-Trait Subset Lattice (`stage2_multiomics/lattice.py`)

For $K$ traits, the exact hypothesis count is $2^{K+1} - K - 1$ (enumerating empty, singleton, pairwise, and higher-order colocalization subsets). For $K \le 12$, `enter-coloc` evaluates the exact lattice (`PARTITION_EXACT`); for $K > 12$, it switches to truncated-binomial pruning (`TRUNCATED_BINOMIAL`) and records the exact pruning bound in the result provenance.

## 4. Exact Finite-Sample Gate Bounds (`stage5_consensus/gates.py`)

Empirical false-positive rates on null replicates use the exact Clopper–Pearson upper confidence bound via `scipy.stats.beta.ppf(1 - alpha, k + 1, n - k)` rather than normal approximations.
