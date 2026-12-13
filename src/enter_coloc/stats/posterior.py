"""Posterior normalization, credible-set extraction, and partition enumeration helpers."""

from __future__ import annotations

import math
from typing import Iterator, Sequence

import numpy as np

from enter_coloc.stats.logspace import safe_logsumexp


def normalize_posteriors(log_evidences: dict[str, float]) -> dict[str, float]:
    """Normalize a mapping of hypothesis -> log-evidence to posterior probabilities."""
    keys = list(log_evidences.keys())
    vals = np.array([float(log_evidences[k]) for k in keys], dtype=np.float64)
    denom = safe_logsumexp(vals)
    if not math.isfinite(denom):
        return {k: float("nan") for k in keys}
    return {k: (float(math.exp(v - denom)) if math.isfinite(v) else 0.0) for k, v in zip(keys, vals)}


def enumerate_set_partitions(items: Sequence[int]) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Yield all canonical set partitions of `items` (Bell number B_n)."""
    seq = tuple(items)
    if not seq:
        yield ()
        return
    if len(seq) == 1:
        yield ((seq[0],),)
        return
    first = seq[0]
    for smaller in enumerate_set_partitions(seq[1:]):
        for idx, block in enumerate(smaller):
            new_part = smaller[:idx] + (tuple(sorted((first,) + block)),) + smaller[idx + 1 :]
            yield tuple(sorted(new_part))
        yield tuple(sorted(((first,),) + smaller))


def build_credible_set(posterior: np.ndarray, coverage: float = 0.95) -> tuple[int, ...]:
    """Return sorted SNP indices forming the minimal credible set achieving >= coverage."""
    p = np.asarray(posterior, dtype=np.float64)
    finite_idx = np.where(np.isfinite(p) & (p >= 0.0))[0]
    if finite_idx.size == 0:
        return ()
    order = finite_idx[np.argsort(-p[finite_idx])]
    cs: list[int] = []
    cum = 0.0
    for idx in order:
        cs.append(int(idx))
        cum += float(p[idx])
        if cum >= coverage:
            break
    return tuple(sorted(cs))
