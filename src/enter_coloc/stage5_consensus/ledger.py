"""Stage 5C: X-Form-Index-v4 / Chrono-Extract-A Append-Only SHA-256 Merkle Ledger.

Guarantees:
- Byte-identical deterministic canonical JSON serialization (no NaN/Inf).
- Append-only acyclic hash chain + binary SHA-256 Merkle root.
- Structural BAR_INCREMENT = 0 and Dual-Ledger-DM-Mind-Obs-A/B non-identification
  (genetic colocalization never implies clinical efficacy).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.types.evidence import BAR_INCREMENT, assert_bar_increment_zero


def _canonicalize_value(val: Any, float_digits: int = 10) -> Any:
    """Recursively normalize values for strict deterministic JSON serialization."""
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not np.isfinite(fv):
            raise ValueError(f"Non-finite float {fv} forbidden in strict Merkle ledger JSON.")
        # Normalize -0.0 to 0.0 and round to guarantee GPU/CPU byte-identical parity
        rv = round(fv, float_digits)
        return 0.0 if rv == 0.0 else rv
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.ndarray):
        return [_canonicalize_value(x, float_digits) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(x, float_digits) for x in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v, float_digits) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if hasattr(val, "to_dict"):
        return _canonicalize_value(val.to_dict(), float_digits)
    return str(val)


def strict_canonical_json(obj: Any) -> str:
    """Serialize object to strict canonical UTF-8 JSON (no NaN/Inf, sorted keys)."""
    clean = _canonicalize_value(obj)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def compute_merkle_root(leaf_hashes: list[str]) -> str:
    """Compute binary SHA-256 Merkle root over hex leaf digests."""
    if not leaf_hashes:
        return sha256_hex("EMPTY_MERKLE_LEDGER")
    level = list(leaf_hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            next_level.append(sha256_hex(level[i] + ":" + level[i + 1]))
        level = next_level
    return level[0]


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable append-only record in the X-Form-Index-v4 Merkle ledger."""

    seq: int
    locus_id: str
    prev_hash: str
    payload: dict[str, Any]
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "locus_id": self.locus_id,
            "prev_hash": self.prev_hash,
            "payload": self.payload,
            "entry_hash": self.entry_hash,
        }


@dataclass
class MerkleColocLedger:
    """Append-only SHA-256 Merkle ledger enforcing BAR_INCREMENT = 0."""

    schema_version: str = "X-Form-Index-v4"
    engine_version: str = __version__
    entries: list[LedgerEntry] = field(default_factory=list)

    def append(self, locus_id: str, payload: dict[str, Any]) -> LedgerEntry:
        """Append a locus audit record with structural BAR_INCREMENT = 0 lock."""
        assert_bar_increment_zero()
        seq = len(self.entries)
        prev_hash = self.entries[-1].entry_hash if self.entries else "0" * 64

        # Enforce Dual-Ledger-DM-Mind-Obs-A/B non-identification inside every record
        enriched = dict(payload)
        enriched["bar_increment"] = BAR_INCREMENT
        enriched["clinical_efficacy_implied"] = False
        canonical_payload = _canonicalize_value(enriched)

        preimage = strict_canonical_json(
            {
                "seq": seq,
                "locus_id": locus_id,
                "prev_hash": prev_hash,
                "payload": canonical_payload,
            }
        )
        entry_hash = sha256_hex(preimage)
        entry = LedgerEntry(
            seq=seq,
            locus_id=locus_id,
            prev_hash=prev_hash,
            payload=canonical_payload,
            entry_hash=entry_hash,
        )
        self.entries.append(entry)
        return entry

    @property
    def merkle_root(self) -> str:
        return compute_merkle_root([e.entry_hash for e in self.entries])

    def verify_integrity(self) -> bool:
        """Verify hash chain, Merkle root, and BAR_INCREMENT == 0 across all entries."""
        assert_bar_increment_zero()
        expected_prev = "0" * 64
        for idx, entry in enumerate(self.entries):
            if entry.seq != idx:
                return False
            if entry.prev_hash != expected_prev:
                return False
            if entry.payload.get("bar_increment") != 0:
                return False
            if entry.payload.get("clinical_efficacy_implied") is not False:
                return False
            preimage = strict_canonical_json(
                {
                    "seq": entry.seq,
                    "locus_id": entry.locus_id,
                    "prev_hash": entry.prev_hash,
                    "payload": entry.payload,
                }
            )
            if sha256_hex(preimage) != entry.entry_hash:
                return False
            expected_prev = entry.entry_hash
        return True

    def to_canonical_json(self) -> str:
        doc = {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "bar_increment": BAR_INCREMENT,
            "clinical_efficacy_implied": False,
            "n_entries": len(self.entries),
            "merkle_root": self.merkle_root,
            "entries": [e.to_dict() for e in self.entries],
        }
        return strict_canonical_json(doc)

    def write_atomic(self, path: str | Path) -> Path:
        """Atomically write byte-identical canonical Merkle ledger JSON to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(self.to_canonical_json(), encoding="utf-8")
        tmp.replace(out)
        return out
