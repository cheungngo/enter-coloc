# Changelog

## [3.1.0] - 2026-12-16
- Implemented Plan I (`CO-1`–`CO-5`) and Plan II (`CO-6`–`CO-12`) upgrades.
- Added `enter_coloc.adapters_v31`: strict `coloc_abf_arrays` adapter (`VALIDATED` vs `PREALIGNED_SYNTHETIC_FIXTURE`), `coloc_replication_gate` (enforcing `PP.H4` never increments replication count), round-trip missing-reason mapping to `enter-core`, order-independent `SignalIdentity` tracking, and `ConsensusIndependenceAudit`.
- Hardened `_compat.py` to enforce `MIN_ENTER_CORE_VERSION = "2.1.0"` via `packaging.version.Version` and catch only `ModuleNotFoundError` for genuine absence (eliminating silent bare `except Exception` fallback).
- Added `compatibility.toml`, GitHub Actions CI, and synchronized `README.md`, `CITATION.cff`, and `docs/KNOWN_LIMITATIONS.md` to `3.1.0`.

## [3.0.0] - 2026-12-15
- ENTER-SIS 2.0 release: `api_v3.py`, `disagreement.py`, `certificates.py`, and `sensitivity_and_phenotype.py`.

## [2.1.0] - 2026-12-14
- Added `multilocus` package (`adjudication.py`, `effector.py`, `signal_tracking.py`).
