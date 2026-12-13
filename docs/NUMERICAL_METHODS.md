# Numerical Methods (`enter-coloc` v2.0.0)

1. **Cancellation-Free Log-Sum-Exp (`stats/logspace.py`):**
   - `safe_logsumexp(x)` shifts by $\max(x)$ and handles $-\infty$ cleanly without generating `NaN`.
   - `log_offdiagonal_sum(a, b)` computes $\log \sum_{i \neq j} \exp(a_i + b_j)$ in $\mathcal{O}(m)$ time without ever evaluating $\exp(u) - \exp(v)$, eliminating catastrophic cancellation even when $a_{i^*} = b_{i^*} = 10^4$.
   - `log_sub_exp` is guarded and used only where mathematically guaranteed non-negative with strict domain checks.
2. **Spectral Conditioning & Paving (`stage1_audit/spectral.py`, `stage4_kernel/paving.py`):**
   - Eigenvalue decomposition checks $\lambda_{\min}(R)$ and condition number $\kappa(R) = \lambda_{\max}/\lambda_{\min}$.
   - `Oai300-Paving-Audit-A` partitions ill-conditioned LD blocks and enforces quadratic partition-of-unity tiling (`X-Kernel-IMS-A`).
3. **Precision Parity & Compute Backends (`compute/backend.py`, `compute/memory.py`):**
   - CPU FP64 (`numpy`) is the canonical reference precision.
   - Optional PyTorch GPU execution validates FP32-vs-FP64 parity and enforces explicit memory budgets before tensor allocation.
4. **Deterministic Replay (`types/rng.py`, `stage5_consensus/ledger.py`):**
   - All stochastic operations (null calibration replicates, Monte Carlo power) use explicit `numpy.random.Generator(PCG64(seed))` instances via `make_rng(seed)`.
   - Merkle ledgers serialize canonical sorted JSON with deterministic SHA-256 digests.
