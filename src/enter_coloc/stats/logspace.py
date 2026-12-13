"""Cancellation-free log-space numerical primitives for Enter-Coloc (Plan Section 4.3).

Eliminates catastrophic cancellation and arbitrary numerical floors (such as `-10.0`)
by evaluating off-diagonal and non-all-shared sums strictly via additive log-sum-exp
prefix/suffix decompositions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp


def safe_logsumexp(values: np.ndarray) -> float:
    """Compute log-sum-exp safely, returning -inf for empty or all -inf inputs."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return float("-inf")
    if not np.any(np.isfinite(arr)):
        return float("-inf")
    return float(logsumexp(arr))


def _prefix_suffix_excl(vec: np.ndarray) -> np.ndarray:
    """For 1D log-weights b, return array where entry i is log(sum_{j != i} exp(b_j))."""
    b = np.asarray(vec, dtype=np.float64)
    n = b.size
    prefix = np.full(n, -np.inf, dtype=np.float64)
    suffix = np.full(n, -np.inf, dtype=np.float64)
    if n > 1:
        prefix[1:] = np.logaddexp.accumulate(b[:-1])
        suffix[:-1] = np.logaddexp.accumulate(b[:0:-1])[::-1]
    return np.logaddexp(prefix, suffix)


def log_offdiagonal_sum(
    log_bf1: np.ndarray,
    log_bf2: np.ndarray,
) -> float:
    """Cancellation-free O(M) computation of log(sum_{i != j} exp(a_i + b_j)).

    Uses prefix and suffix log-sum-exp arrays to exclude the diagonal i == j
    directly without subtracting two nearly equal large exponentials.
    """
    a = np.asarray(log_bf1, dtype=np.float64)
    b = np.asarray(log_bf2, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Expected equally sized 1D arrays.")
    if a.size < 2:
        raise ValueError("At least two SNPs are required for off-diagonal H3 sum.")
    excluding_self = _prefix_suffix_excl(b)
    return safe_logsumexp(a + excluding_self)


def log_not_all_shared_sum(log_abf_matrix: np.ndarray) -> float:
    """Cancellation-free O(K*M) computation of log(prod_k sum_j exp(A_{k,j}) - sum_j prod_k exp(A_{k,j})).

    Decomposes all non-constant K-tuples (j_1, ..., j_K) by the unique first index
    k in {1, ..., K-1} (0-based) where j_k != j_0:
      - traits 0..k-1 share SNP j
      - trait k selects any j_k != j (via prefix-suffix log-sum-exp)
      - traits k+1..K-1 select freely (product of marginal log-sums)
    Purely additive in log-space; immune to catastrophic cancellation even at Z = 100.
    For K = 2, identical to log_offdiagonal_sum(A[0], A[1]).
    """
    A = np.asarray(log_abf_matrix, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("Expected 2D array of shape (K, M).")
    K, M = A.shape
    if K < 2:
        raise ValueError("At least 2 traits are required.")
    if M < 2:
        return float("-inf")

    if K == 2:
        return log_offdiagonal_sum(A[0], A[1])

    row_lse = np.array([safe_logsumexp(A[k]) for k in range(K)], dtype=np.float64)
    tail_sums = np.zeros(K, dtype=np.float64)
    for k in range(K - 2, -1, -1):
        tail_sums[k] = tail_sums[k + 1] + row_lse[k + 1]

    cum_shared = A[0].copy()
    branch_logs: list[float] = []
    for k in range(1, K):
        excl_k = _prefix_suffix_excl(A[k])
        term_k = safe_logsumexp(cum_shared + excl_k) + tail_sums[k]
        if math.isfinite(term_k):
            branch_logs.append(float(term_k))
        cum_shared = cum_shared + A[k]

    if not branch_logs:
        return float("-inf")
    return safe_logsumexp(np.asarray(branch_logs, dtype=np.float64))


def normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector of log-weights to probabilities summing to 1.0."""
    lw = np.asarray(log_weights, dtype=np.float64)
    denom = safe_logsumexp(lw)
    if not math.isfinite(denom):
        return np.full_like(lw, np.nan, dtype=np.float64)
    out = np.exp(lw - denom)
    return out
