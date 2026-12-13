"""Explicit deterministic RNG utilities (ADR-009)."""

from __future__ import annotations

import hashlib
import numpy as np


def make_rng(seed: int | str) -> np.random.Generator:
    """Create a deterministic numpy Generator from an integer or string seed."""
    if isinstance(seed, str):
        digest = hashlib.sha256(seed.encode("utf-8")).digest()
        int_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    else:
        int_seed = int(seed)
    return np.random.default_rng(np.random.SeedSequence(int_seed))
