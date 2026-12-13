"""Stage 4C: Parquet-sharded summary statistics I/O with lossless local fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _try_import_pyarrow() -> Any | None:
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        return pa, pq
    except ImportError:
        return None


def write_summary_shard(
    path: str | Path,
    snp_ids: list[str],
    trait_names: list[str],
    z_matrix: np.ndarray,
) -> Path:
    """Write a summary-statistics shard to Parquet (if pyarrow installed) or JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Z = np.asarray(z_matrix, dtype=np.float64)

    pa_mod = _try_import_pyarrow()
    if pa_mod is not None and out.suffix == ".parquet":
        pa, pq = pa_mod
        cols: dict[str, Any] = {"snp_id": snp_ids}
        for k, name in enumerate(trait_names):
            cols[name] = [None if not np.isfinite(v) else float(v) for v in Z[k]]
        table = pa.table(cols)
        pq.write_table(table, out)
        return out

    # Lossless JSON shard preserving null for ⊥_MISS (never 0.0)
    payload = {
        "format": "enter_coloc_shard_v1",
        "snp_ids": list(snp_ids),
        "trait_names": list(trait_names),
        "z_matrix": [
            [None if not np.isfinite(v) else float(v) for v in row]
            for row in Z
        ],
    }
    if out.suffix == ".parquet":
        out = out.with_suffix(".json")
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out


def read_summary_shard(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    """Read a summary-statistics shard from Parquet or JSON, preserving NaN for ⊥_MISS."""
    p = Path(path)
    pa_mod = _try_import_pyarrow()
    if pa_mod is not None and p.suffix == ".parquet":
        _, pq = pa_mod
        table = pq.read_table(p)
        data = table.to_pydict()
        snp_ids = [str(s) for s in data["snp_id"]]
        trait_names = [k for k in data.keys() if k != "snp_id"]
        Z = np.array(
            [[np.nan if v is None else float(v) for v in data[t]] for t in trait_names],
            dtype=np.float64,
        )
        return snp_ids, trait_names, Z

    payload = json.loads(p.read_text(encoding="utf-8"))
    snp_ids = [str(s) for s in payload["snp_ids"]]
    trait_names = [str(t) for t in payload["trait_names"]]
    Z = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in payload["z_matrix"]],
        dtype=np.float64,
    )
    return snp_ids, trait_names, Z
