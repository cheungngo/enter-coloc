"""Stage 2: Resilient xQTL Connector (v1.2.0).

Supports:
  1. Local mounted Bryois 2022 Parquet/CSV cell-type eQTL files.
  2. Local GTEx v8 MASHR/PredictDB CSV/TSV/SQLite weight & eQTL tables.
  3. eQTL Catalogue v3/v2 REST endpoints with automatic v3 -> v2 fallback
     and explicit HTTP 410/404 handling.

Strictly preserves ⊥_MISS != 0.0: empty xQTL overlaps or HTTP 410/404 errors
always return ``Lifted.missing(MissingReason.XQTL_ENDPOINT_UNAVAILABLE)`` or
``MissingReason.UNDERPOWERED_OVERLAP`` and never silently coerce to null H4 = 0.0.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from enter_coloc.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class XQTLRecord:
    """Single variant-gene xQTL summary record."""

    gene_id: str
    snp_id: str
    z_score: float
    beta: float | None = None
    se: float | None = None
    source: str = "local"


@dataclass(frozen=True)
class XQTLLocusResult:
    """Audited xQTL retrieval result carrying Lifted Z-vector and provenance."""

    gene_id: str
    source_used: str
    http_status: int | None
    z_vector: Lifted[np.ndarray]
    n_matched_snps: int
    fallback_chain: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_id": self.gene_id,
            "source_used": self.source_used,
            "http_status": self.http_status,
            "n_matched_snps": int(self.n_matched_snps),
            "fallback_chain": list(self.fallback_chain),
            "z_status": "OBSERVED" if self.z_vector.is_observed else "MISSING",
            "missing_reasons": [r.value for r in self.z_vector.reasons],
        }


def _align_records_to_snps(
    records: Sequence[XQTLRecord],
    snp_ids: Sequence[str],
    gene_id: str,
    source_used: str,
    fallback_chain: tuple[str, ...],
    http_status: int | None = None,
) -> XQTLLocusResult:
    rec_map = {r.snp_id: r.z_score for r in records if np.isfinite(r.z_score)}
    z_arr = np.full(len(snp_ids), np.nan, dtype=np.float64)
    matched = 0
    for i, sid in enumerate(snp_ids):
        if sid in rec_map:
            z_arr[i] = rec_map[sid]
            matched += 1
    if matched < 2:
        return XQTLLocusResult(
            gene_id=gene_id,
            source_used=source_used,
            http_status=http_status,
            z_vector=Lifted.missing(
                MissingReason.UNDERPOWERED_OVERLAP,
                sheet_ref="Oai290-A",
                detail=f"xQTL overlap for {gene_id} has only {matched} matched SNPs (< 2); never coerced to null H4.",
                metrics={"gene_id": gene_id, "n_matched_snps": matched, "source": source_used},
            ),
            n_matched_snps=matched,
            fallback_chain=fallback_chain,
        )
    return XQTLLocusResult(
        gene_id=gene_id,
        source_used=source_used,
        http_status=http_status,
        z_vector=Lifted.observed(z_arr),
        n_matched_snps=matched,
        fallback_chain=fallback_chain,
    )


class ResilientXQTLConnector:
    """Multi-source xQTL loader with local Bryois/GTEx priority and eQTL Catalogue v3->v2 fallback."""

    EQTL_CAT_V3_BASE = "https://www.ebi.ac.uk/eqtl/api/v3"
    EQTL_CAT_V2_BASE = "https://www.ebi.ac.uk/eqtl/api/v2"

    def __init__(
        self,
        *,
        bryois_path: str | Path | None = None,
        gtex_path: str | Path | None = None,
        http_fetcher: Callable[[str], tuple[int, str]] | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.bryois_path = Path(bryois_path) if bryois_path else None
        self.gtex_path = Path(gtex_path) if gtex_path else None
        self._http_fetcher = http_fetcher or self._default_http_fetch
        self.timeout_sec = float(timeout_sec)

    def _default_http_fetch(self, url: str) -> tuple[int, str]:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "enter-coloc/1.2.0 (+https://github.com/cheungngo/enter-coloc)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return int(exc.code), str(exc)
        except Exception as exc:  # noqa: BLE001
            return 599, str(exc)

    def load_local_table(self, path: Path, gene_id: str) -> list[XQTLRecord]:
        """Load xQTL rows for gene_id from local CSV, TSV, Parquet, or PredictDB SQLite."""
        if not path.exists():
            return []
        suffix = path.suffix.lower()
        records: list[XQTLRecord] = []

        if suffix == ".db" or suffix == ".sqlite":
            with sqlite3.connect(str(path)) as conn:
                cur = conn.execute(
                    "SELECT gene, rsid, weight FROM weights WHERE gene = ?",
                    (gene_id,),
                )
                for g, rsid, w in cur.fetchall():
                    if w is not None and np.isfinite(float(w)):
                        records.append(XQTLRecord(gene_id=str(g), snp_id=str(rsid), z_score=float(w), source=path.name))
            return records

        if suffix == ".parquet":
            try:
                import pandas as pd  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError("pandas/pyarrow required to read Parquet xQTL files.") from exc
            df = pd.read_parquet(path)
            cols = {c.lower(): c for c in df.columns}
            g_col = cols.get("gene_id") or cols.get("gene") or cols.get("symbol")
            s_col = cols.get("snp_id") or cols.get("rsid") or cols.get("snp")
            z_col = cols.get("z") or cols.get("z_score") or cols.get("t_stat")
            b_col = cols.get("beta") or cols.get("slope")
            se_col = cols.get("se") or cols.get("slope_se")
            if g_col and s_col:
                sub = df[df[g_col].astype(str) == gene_id]
                for _, row in sub.iterrows():
                    z_val = float(row[z_col]) if z_col and np.isfinite(row[z_col]) else None
                    if z_val is None and b_col and se_col and float(row[se_col]) > 0.0:
                        z_val = float(row[b_col]) / float(row[se_col])
                    if z_val is not None and np.isfinite(z_val):
                        records.append(XQTLRecord(gene_id=gene_id, snp_id=str(row[s_col]), z_score=z_val, source=path.name))
            return records

        # CSV / TSV
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            for row in reader:
                low = {k.lower(): v for k, v in row.items() if k is not None}
                g = low.get("gene_id") or low.get("gene") or low.get("symbol") or ""
                if g != gene_id:
                    continue
                sid = low.get("snp_id") or low.get("rsid") or low.get("snp") or ""
                z_s = low.get("z") or low.get("z_score") or low.get("t_stat")
                b_s = low.get("beta") or low.get("slope")
                se_s = low.get("se") or low.get("slope_se")
                z_val: float | None = None
                if z_s not in (None, ""):
                    z_val = float(z_s)
                elif b_s not in (None, "") and se_s not in (None, "") and float(se_s) > 0.0:
                    z_val = float(b_s) / float(se_s)
                if sid and z_val is not None and np.isfinite(z_val):
                    records.append(XQTLRecord(gene_id=gene_id, snp_id=sid, z_score=z_val, source=path.name))
        return records

    def fetch_eqtl_catalogue(
        self,
        dataset_id: str,
        gene_id: str,
        snp_ids: Sequence[str],
    ) -> XQTLLocusResult:
        """Query eQTL Catalogue v3 with automatic v2 fallback and explicit HTTP 410/404 handling."""
        chain: list[str] = []
        last_status: int | None = None
        for label, base in (("eqtl_catalogue_v3", self.EQTL_CAT_V3_BASE), ("eqtl_catalogue_v2", self.EQTL_CAT_V2_BASE)):
            url = f"{base}/datasets/{dataset_id}/associations?gene_id={gene_id}"
            status, body = self._http_fetcher(url)
            last_status = status
            chain.append(f"{label}:HTTP_{status}")
            if status == 200:
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    continue
                rows = parsed if isinstance(parsed, list) else parsed.get("associations", [])
                recs: list[XQTLRecord] = []
                for item in rows:
                    sid = str(item.get("rsid") or item.get("variant") or "")
                    beta = item.get("beta")
                    se = item.get("se")
                    if sid and beta is not None and se is not None and float(se) > 0.0:
                        recs.append(
                            XQTLRecord(
                                gene_id=gene_id,
                                snp_id=sid,
                                z_score=float(beta) / float(se),
                                beta=float(beta),
                                se=float(se),
                                source=label,
                            )
                        )
                return _align_records_to_snps(
                    recs, snp_ids, gene_id, label, tuple(chain), http_status=status
                )
            if status in (404, 410):
                # Explicitly record deprecated/missing endpoint and continue fallback chain
                continue

        return XQTLLocusResult(
            gene_id=gene_id,
            source_used="eqtl_catalogue_unavailable",
            http_status=last_status,
            z_vector=Lifted.missing(
                MissingReason.XQTL_ENDPOINT_UNAVAILABLE,
                sheet_ref="Oai290-A",
                detail=f"eQTL Catalogue endpoints unavailable for {dataset_id}/{gene_id} (last HTTP {last_status}).",
                metrics={"dataset_id": dataset_id, "gene_id": gene_id, "last_http_status": last_status},
            ),
            n_matched_snps=0,
            fallback_chain=tuple(chain),
        )

    def fetch_gene_xqtl(
        self,
        gene_id: str,
        snp_ids: Sequence[str],
        *,
        dataset_id: str | None = None,
    ) -> XQTLLocusResult:
        """Resolve xQTL Z-scores across Bryois 2022 -> GTEx v8 -> eQTL Catalogue v3/v2."""
        chain: list[str] = []
        if self.bryois_path is not None:
            chain.append("bryois_2022_local")
            recs = self.load_local_table(self.bryois_path, gene_id)
            if recs:
                return _align_records_to_snps(recs, snp_ids, gene_id, "bryois_2022_local", tuple(chain))

        if self.gtex_path is not None:
            chain.append("gtex_v8_local")
            recs = self.load_local_table(self.gtex_path, gene_id)
            if recs:
                return _align_records_to_snps(recs, snp_ids, gene_id, "gtex_v8_local", tuple(chain))

        if dataset_id:
            res = self.fetch_eqtl_catalogue(dataset_id, gene_id, snp_ids)
            return XQTLLocusResult(
                gene_id=res.gene_id,
                source_used=res.source_used,
                http_status=res.http_status,
                z_vector=res.z_vector,
                n_matched_snps=res.n_matched_snps,
                fallback_chain=tuple(chain) + res.fallback_chain,
            )

        return XQTLLocusResult(
            gene_id=gene_id,
            source_used="none",
            http_status=None,
            z_vector=Lifted.missing(
                MissingReason.UNDERPOWERED_OVERLAP,
                sheet_ref="Oai290-A",
                detail=f"No local or remote xQTL source matched gene {gene_id}.",
                metrics={"gene_id": gene_id},
            ),
            n_matched_snps=0,
            fallback_chain=tuple(chain),
        )
