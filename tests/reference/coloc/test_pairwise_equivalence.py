"""Reference numerical equivalence tests against canonical coloc.abf closed-form math.

Verifies exact cancellation-free agreement between enter_coloc.stats.pairwise and
high-precision log-sum-exp reference calculations (equivalent to R coloc::coloc.abf).
"""

from __future__ import annotations

import math

import numpy as np

from enter_coloc.stats.logspace import log_offdiagonal_sum, safe_logsumexp
from enter_coloc.stats.pairwise import compute_coloc_abf_from_log_bf
from enter_coloc.stats.priors import ColocPriors
from enter_coloc.stats.wakefield import wakefield_log_abf


def _brute_force_log_h3(l1: np.ndarray, l2: np.ndarray) -> float:
    """Exact O(m^2) reference for log sum_{i != j} exp(l1_i + l2_j)."""
    vals = [float(l1[i] + l2[j]) for i in range(len(l1)) for j in range(len(l2)) if i != j]
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def test_log_offdiagonal_sum_matches_brute_force() -> None:
    rng = np.random.default_rng(12345)
    l1 = rng.normal(0.0, 5.0, size=25)
    l2 = rng.normal(0.0, 5.0, size=25)
    fast = log_offdiagonal_sum(l1, l2)
    ref = _brute_force_log_h3(l1, l2)
    assert math.isclose(fast, ref, rel_tol=1e-12, abs_tol=1e-12)


def test_log_offdiagonal_sum_no_catastrophic_cancellation() -> None:
    l1 = np.array([1000.0, 1.0, 2.0, -3.0])
    l2 = np.array([1000.0, 0.5, 3.0, -1.0])
    fast = log_offdiagonal_sum(l1, l2)
    ref = _brute_force_log_h3(l1, l2)
    assert math.isfinite(fast)
    assert math.isclose(fast, ref, rel_tol=1e-12, abs_tol=1e-12)


def test_wakefield_log_abf_closed_form_parity() -> None:
    beta = np.array([0.0, 0.25, -0.40])
    se = np.array([0.05, 0.05, 0.08])
    w = 0.04
    got = wakefield_log_abf(beta=beta, se=se, prior_var_w=w).log_abf
    for j in range(len(beta)):
        v = se[j] ** 2
        r = w / (v + w)
        z = beta[j] / se[j]
        expected = 0.5 * (math.log(1.0 - r) + r * (z ** 2))
        assert math.isclose(float(got[j]), expected, rel_tol=1e-12, abs_tol=1e-12)


def test_pairwise_coloc_abf_matches_exact_reference_posteriors() -> None:
    beta1 = np.array([0.35, 0.02, -0.01, 0.00, 0.03])
    se1 = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
    beta2 = np.array([0.30, -0.01, 0.01, 0.02, -0.02])
    se2 = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
    priors = ColocPriors(p1=1e-4, p2=1e-4, p12=1e-5)

    l1 = wakefield_log_abf(beta=beta1, se=se1, prior_var_w=0.04).log_abf
    l2 = wakefield_log_abf(beta=beta2, se=se2, prior_var_w=0.04).log_abf
    res = compute_coloc_abf_from_log_bf(l1, l2, priors=priors)

    log_terms = np.array(
        [
            0.0,
            math.log(priors.p1) + safe_logsumexp(l1),
            math.log(priors.p2) + safe_logsumexp(l2),
            math.log(priors.p1) + math.log(priors.p2) + _brute_force_log_h3(l1, l2),
            math.log(priors.p12) + safe_logsumexp(l1 + l2),
        ]
    )
    denom = safe_logsumexp(log_terms)
    expected = np.exp(log_terms - denom)

    h0 = float(res.pp_h0.unwrap())
    h1 = float(res.pp_h1.unwrap())
    h2 = float(res.pp_h2.unwrap())
    h3 = float(res.pp_h3.unwrap())
    h4 = float(res.pp_h4.unwrap())

    assert math.isclose(h0, float(expected[0]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(h1, float(expected[1]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(h2, float(expected[2]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(h3, float(expected[3]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(h4, float(expected[4]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(h0 + h1 + h2 + h3 + h4, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert h4 > 0.90
