"""Stage 1: Dense Unthinned Locus Harmonization (v1.2.0).

Implements ``DenseLocusHarmonizer`` to replace strided SNP downsampling with full
biallelic extraction (MAF >= 0.01, INFO >= 0.80) from PLINK1 ``.bed/.bim/.fam``
and streaming GWAS files, with native support for GLGC 2021
(``POOLED_ALT_AF``, ``ALT_FREQ``, ``AF_ALT``) and PGC3 (``FCON``/``FCAS``,
``IMPINFO``) schemas, strict strand/palindrome alignment, and machine-readable
``harmonization_audit.json`` emission with canonical SHA-256 checksums.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_COMPLEMENT: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
_VALID_BASES: frozenset[str] = frozenset({"A", "C", "G", "T"})


def _is_biallelic_snp(a1: str, a2: str) -> bool:
    u1, u2 = a1.upper(), a2.upper()
    return u1 in _VALID_BASES and u2 in _VALID_BASES and u1 != u2


def _is_palindromic(a1: str, a2: str) -> bool:
    u1, u2 = a1.upper(), a2.upper()
    return _COMPLEMENT.get(u1) == u2


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"na", "nan", "none", "null", "."}:
        return None
    try:
        fv = float(s)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


@dataclass(frozen=True)
class HarmonizationConfig:
    """Strict QC & palindrome alignment configuration for dense harmonization."""

    min_maf: float = 0.01
    min_info: float = 0.80
    palindrome_eaf_low: float = 0.42
    palindrome_eaf_high: float = 0.58
    max_eaf_diff: float = 0.15


@dataclass(frozen=True)
class ReferenceVariant:
    """Single biallelic reference variant (e.g. from PLINK .bim + panel EAF)."""

    snp_id: str
    chrom: str
    pos: int
    ref_a1: str
    ref_a2: str
    ref_eaf: float | None = None


@dataclass(frozen=True)
class HarmonizedSNP:
    """Single strand-aligned, QC-passed biallelic variant."""

    snp_id: str
    chrom: str
    pos: int
    effect_allele: str
    other_allele: str
    beta: float
    se: float
    z: float
    eaf: float | None
    info: float | None
    flipped: bool
    is_palindromic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "snp_id": self.snp_id,
            "chrom": self.chrom,
            "pos": int(self.pos),
            "effect_allele": self.effect_allele,
            "other_allele": self.other_allele,
            "beta": float(self.beta),
            "se": float(self.se),
            "z": float(self.z),
            "eaf": float(self.eaf) if self.eaf is not None else None,
            "info": float(self.info) if self.info is not None else None,
            "flipped": bool(self.flipped),
            "is_palindromic": bool(self.is_palindromic),
        }


@dataclass(frozen=True)
class HarmonizationAudit:
    """Machine-readable harmonization audit record emitted as harmonization_audit.json."""

    schema_detected: str
    n_input_rows: int
    n_retained: int
    n_flipped: int
    dropped_by_reason: dict[str, int]
    table_sha256: str
    harmonized_snps: tuple[HarmonizedSNP, ...]

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "schema_detected": self.schema_detected,
            "n_input_rows": int(self.n_input_rows),
            "n_retained": int(self.n_retained),
            "n_flipped": int(self.n_flipped),
            "dropped_by_reason": dict(sorted(self.dropped_by_reason.items())),
            "table_sha256": self.table_sha256,
        }

    def write_audit_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_audit_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out


def read_plink1_bim(bim_path: str | Path) -> list[ReferenceVariant]:
    """Read a PLINK1 .bim file into ReferenceVariant records (chr, rsid, cm, bp, a1, a2)."""
    variants: list[ReferenceVariant] = []
    with Path(bim_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            chrom, snp_id, _cm, pos_s, a1, a2 = parts[:6]
            try:
                pos = int(pos_s)
            except ValueError:
                continue
            variants.append(
                ReferenceVariant(
                    snp_id=snp_id,
                    chrom=str(chrom),
                    pos=pos,
                    ref_a1=a1.upper(),
                    ref_a2=a2.upper(),
                    ref_eaf=None,
                )
            )
    return variants


def read_plink1_bed_genotypes(
    bed_prefix: str | Path,
    *,
    snp_indices: Sequence[int] | None = None,
) -> tuple[list[ReferenceVariant], np.ndarray, np.ndarray]:
    """Read PLINK1 SNP-major binary .bed/.bim/.fam files into dosage matrix (N x M) and EAFs.

    PLINK1 2-bit genotype encoding (SNP-major, magic bytes 0x6c 0x1b 0x01):
      00 -> 2 copies of A1
      01 -> missing (NaN)
      10 -> 1 copy of A1
      11 -> 0 copies of A1
    """
    prefix = Path(bed_prefix)
    bim_path = prefix.with_suffix(".bim")
    fam_path = prefix.with_suffix(".fam")
    bed_path = prefix.with_suffix(".bed")

    variants = read_plink1_bim(bim_path)
    n_samples = sum(1 for ln in fam_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    n_snps = len(variants)
    raw = bed_path.read_bytes()
    if len(raw) < 3 or raw[:3] != b"\x6c\x1b\x01":
        raise ValueError(f"Unsupported or corrupt PLINK1 SNP-major .bed file: {bed_path}")

    bytes_per_snp = (n_samples + 3) // 4
    expected_len = 3 + n_snps * bytes_per_snp
    if len(raw) < expected_len:
        raise ValueError(f"Truncated .bed file: expected >= {expected_len} bytes, got {len(raw)}.")

    sel = list(range(n_snps)) if snp_indices is None else [int(i) for i in snp_indices]
    geno = np.full((n_samples, len(sel)), np.nan, dtype=np.float64)
    # 2-bit lookup table: 0->2.0, 1->NaN, 2->1.0, 3->0.0
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)

    for col_i, snp_idx in enumerate(sel):
        start = 3 + snp_idx * bytes_per_snp
        chunk = np.frombuffer(raw[start : start + bytes_per_snp], dtype=np.uint8)
        codes = np.empty(bytes_per_snp * 4, dtype=np.uint8)
        codes[0::4] = chunk & 0x03
        codes[1::4] = (chunk >> 2) & 0x03
        codes[2::4] = (chunk >> 4) & 0x03
        codes[3::4] = (chunk >> 6) & 0x03
        geno[:, col_i] = lut[codes[:n_samples]]

    # Compute allele frequencies from observed genotypes only (no zero-imputation)
    eafs = np.full(len(sel), np.nan, dtype=np.float64)
    out_variants: list[ReferenceVariant] = []
    for col_i, snp_idx in enumerate(sel):
        col = geno[:, col_i]
        fin = np.isfinite(col)
        v = variants[snp_idx]
        if np.any(fin):
            eaf_val = float(np.mean(col[fin]) / 2.0)
            eafs[col_i] = eaf_val
            out_variants.append(
                ReferenceVariant(
                    snp_id=v.snp_id,
                    chrom=v.chrom,
                    pos=v.pos,
                    ref_a1=v.ref_a1,
                    ref_a2=v.ref_a2,
                    ref_eaf=eaf_val,
                )
            )
        else:
            out_variants.append(v)

    return out_variants, geno, eafs


def detect_gwas_schema(columns: Sequence[str]) -> str:
    """Detect GLGC 2021, PGC3, or generic GWAS summary-statistics schema."""
    colset = {c.upper() for c in columns}
    if colset & {"POOLED_ALT_AF", "ALT_FREQ", "AF_ALT"}:
        return "GLGC_2021"
    if {"FCON", "FCAS"} <= colset or "IMPINFO" in colset:
        return "PGC3"
    return "GENERIC_GWAS"


def _extract_row_fields(row: Mapping[str, Any], schema: str) -> dict[str, Any]:
    """Normalize a raw GWAS row across GLGC 2021, PGC3, and standard schemas."""
    upper_map = {str(k).upper(): v for k, v in row.items()}

    def _first(*keys: str) -> Any:
        for k in keys:
            if k in upper_map and upper_map[k] not in (None, ""):
                return upper_map[k]
        return None

    snp_id = _first("RSID", "SNP", "VARIANT_ID", "ID", "MARKERNAME")
    chrom = _first("CHROM", "CHR", "#CHROM")
    pos = _first("POS_B37", "POS_B38", "BP", "POS", "POSITION")
    a1 = _first("ALT", "A1", "EFFECT_ALLELE", "EA") if schema == "GLGC_2021" else _first("A1", "EFFECT_ALLELE", "ALT", "EA")
    a2 = _first("REF", "A2", "OTHER_ALLELE", "OA") if schema == "GLGC_2021" else _first("A2", "OTHER_ALLELE", "REF", "OA")

    beta = _parse_float(_first("EFFECT_SIZE", "BETA", "B", "LOG_OR"))
    if beta is None:
        or_val = _parse_float(_first("OR"))
        if or_val is not None and or_val > 0.0:
            beta = math.log(or_val)
    se = _parse_float(_first("SE", "STDERR", "BETA_SE"))
    z_val = _parse_float(_first("Z", "ZSCORE", "Z_SCORE"))
    if z_val is None and beta is not None and se is not None and se > 0.0:
        z_val = beta / se
    if beta is None and z_val is not None and se is not None and se > 0.0:
        beta = z_val * se

    # EAF resolution: GLGC 2021 -> PGC3 FCON/FCAS -> generic EAF/AF/MAF
    eaf = _parse_float(_first("POOLED_ALT_AF", "ALT_FREQ", "AF_ALT", "EAF", "FRQ", "FREQ", "AF", "FRQ_A", "EFFECT_ALLELE_FREQUENCY"))
    if eaf is None:
        fcon = _parse_float(_first("FCON"))
        fcas = _parse_float(_first("FCAS"))
        ncon = _parse_float(_first("NCON", "NCO"))
        ncas = _parse_float(_first("NCAS", "NCA"))
        if fcon is not None and fcas is not None:
            if ncon is not None and ncas is not None and (ncon + ncas) > 0.0:
                eaf = (fcon * ncon + fcas * ncas) / (ncon + ncas)
            else:
                eaf = 0.5 * (fcon + fcas)
        elif fcon is not None:
            eaf = fcon
        elif fcas is not None:
            eaf = fcas

    info = _parse_float(_first("IMPINFO", "INFO", "R2", "RSQ"))
    pos_int = int(float(pos)) if _parse_float(pos) is not None else -1

    return {
        "snp_id": str(snp_id) if snp_id is not None else "",
        "chrom": str(chrom) if chrom is not None else "",
        "pos": pos_int,
        "a1": str(a1).upper() if a1 is not None else "",
        "a2": str(a2).upper() if a2 is not None else "",
        "beta": beta,
        "se": se,
        "z": z_val,
        "eaf": eaf,
        "info": info,
    }


def _compute_table_sha256(snps: Sequence[HarmonizedSNP]) -> str:
    payload = json.dumps([s.to_dict() for s in snps], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DenseLocusHarmonizer:
    """Full-density biallelic GWAS-to-reference harmonizer with zero strided thinning."""

    def __init__(self, config: HarmonizationConfig | None = None) -> None:
        self.config = config or HarmonizationConfig()

    def harmonize_rows(
        self,
        gwas_rows: Sequence[Mapping[str, Any]],
        ref_variants: Sequence[ReferenceVariant],
        *,
        audit_json_path: str | Path | None = None,
    ) -> HarmonizationAudit:
        """Harmonize full biallelic GWAS rows against reference variants without strided thinning."""
        cfg = self.config
        if not gwas_rows:
            audit = HarmonizationAudit(
                schema_detected="EMPTY",
                n_input_rows=0,
                n_retained=0,
                n_flipped=0,
                dropped_by_reason={},
                table_sha256=_compute_table_sha256(()),
                harmonized_snps=(),
            )
            if audit_json_path is not None:
                audit.write_audit_json(audit_json_path)
            return audit

        schema = detect_gwas_schema(list(gwas_rows[0].keys()))
        ref_by_id = {v.snp_id: v for v in ref_variants}
        ref_by_pos = {(str(v.chrom), int(v.pos)): v for v in ref_variants}

        dropped: dict[str, int] = {}

        def _drop(reason: str) -> None:
            dropped[reason] = dropped[reason] + 1 if reason in dropped else 1

        retained: list[HarmonizedSNP] = []
        n_flipped = 0

        for raw in gwas_rows:
            rec = _extract_row_fields(raw, schema)
            a1, a2 = rec["a1"], rec["a2"]
            if not _is_biallelic_snp(a1, a2):
                _drop("non_biallelic_or_indel")
                continue

            beta, se, z_val = rec["beta"], rec["se"], rec["z"]
            if beta is None or se is None or se <= 0.0 or z_val is None:
                _drop("missing_effect_or_se")
                continue

            info = rec["info"]
            if info is not None and info < cfg.min_info:
                _drop("low_info")
                continue

            eaf = rec["eaf"]
            if eaf is not None:
                maf = min(eaf, 1.0 - eaf)
                if maf < cfg.min_maf:
                    _drop("low_maf")
                    continue

            ref = ref_by_id.get(rec["snp_id"])
            if ref is None and rec["chrom"] and rec["pos"] >= 0:
                ref = ref_by_pos.get((rec["chrom"], rec["pos"]))
            if ref is None:
                _drop("not_in_reference_panel")
                continue

            if not _is_biallelic_snp(ref.ref_a1, ref.ref_a2):
                _drop("non_biallelic_reference")
                continue

            if ref.ref_eaf is not None:
                ref_maf = min(ref.ref_eaf, 1.0 - ref.ref_eaf)
                if ref_maf < cfg.min_maf:
                    _drop("low_ref_maf")
                    continue

            pal = _is_palindromic(a1, a2)
            flipped = False

            if pal:
                if eaf is None:
                    _drop("palindrome_missing_eaf")
                    continue
                if cfg.palindrome_eaf_low <= eaf <= cfg.palindrome_eaf_high:
                    _drop("palindrome_ambiguous_maf")
                    continue
                if ref.ref_eaf is not None:
                    direct_diff = abs(ref.ref_eaf - eaf)
                    flip_diff = abs(ref.ref_eaf - (1.0 - eaf))
                    if {a1, a2} != {ref.ref_a1, ref.ref_a2}:
                        _drop("allele_mismatch")
                        continue
                    if direct_diff <= cfg.max_eaf_diff and direct_diff <= flip_diff:
                        flipped = (a1 != ref.ref_a1)
                        # If allele codes match orientation vs EAF:
                        if a1 == ref.ref_a1:
                            flipped = False
                        else:
                            # Same allele frequency as ref_a1 while allele labeled ref_a2 -> strand complement
                            flipped = False
                    elif flip_diff <= cfg.max_eaf_diff:
                        flipped = True
                    else:
                        _drop("palindrome_eaf_discordant")
                        continue
                else:
                    if a1 == ref.ref_a1 and a2 == ref.ref_a2:
                        flipped = False
                    elif a1 == ref.ref_a2 and a2 == ref.ref_a1:
                        flipped = True
                    else:
                        _drop("allele_mismatch")
                        continue
            else:
                # Non-palindromic SNP: check direct, swapped, complement, complement-swapped
                c1, c2 = _COMPLEMENT[a1], _COMPLEMENT[a2]
                if (a1 == ref.ref_a1 and a2 == ref.ref_a2) or (c1 == ref.ref_a1 and c2 == ref.ref_a2):
                    flipped = False
                elif (a1 == ref.ref_a2 and a2 == ref.ref_a1) or (c1 == ref.ref_a2 and c2 == ref.ref_a1):
                    flipped = True
                else:
                    _drop("allele_mismatch")
                    continue

                if eaf is not None and ref.ref_eaf is not None:
                    aligned_eaf = (1.0 - eaf) if flipped else eaf
                    if abs(ref.ref_eaf - aligned_eaf) > cfg.max_eaf_diff:
                        _drop("eaf_discordant")
                        continue

            if flipped:
                n_flipped += 1
                beta = -beta
                z_val = -z_val
                if eaf is not None:
                    eaf = 1.0 - eaf

            retained.append(
                HarmonizedSNP(
                    snp_id=ref.snp_id,
                    chrom=ref.chrom,
                    pos=ref.pos,
                    effect_allele=ref.ref_a1,
                    other_allele=ref.ref_a2,
                    beta=float(beta),
                    se=float(se),
                    z=float(z_val),
                    eaf=float(eaf) if eaf is not None else None,
                    info=float(info) if info is not None else None,
                    flipped=flipped,
                    is_palindromic=pal,
                )
            )

        retained.sort(key=lambda s: (s.chrom, s.pos, s.snp_id))
        sha = _compute_table_sha256(retained)
        audit = HarmonizationAudit(
            schema_detected=schema,
            n_input_rows=len(gwas_rows),
            n_retained=len(retained),
            n_flipped=n_flipped,
            dropped_by_reason=dropped,
            table_sha256=sha,
            harmonized_snps=tuple(retained),
        )
        if audit_json_path is not None:
            audit.write_audit_json(audit_json_path)
        return audit

    def harmonize_streaming_file(
        self,
        gwas_path: str | Path,
        ref_variants: Sequence[ReferenceVariant],
        *,
        delimiter: str | None = None,
        audit_json_path: str | Path | None = None,
    ) -> HarmonizationAudit:
        """Stream a plain or gzipped TSV/CSV GWAS summary file and harmonize densely."""
        p = Path(gwas_path)
        opener = gzip.open if p.suffix == ".gz" else open
        rows: list[dict[str, Any]] = []
        with opener(p, "rt", encoding="utf-8") as fh:
            first_line = fh.readline()
            if not first_line:
                return self.harmonize_rows([], ref_variants, audit_json_path=audit_json_path)
            sep = delimiter or ("\t" if "\t" in first_line else ("," if "," in first_line else None))
            fh.seek(0)
            if sep is None:
                headers = first_line.strip().split()
                fh.readline()
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) >= len(headers):
                        rows.append(dict(zip(headers, parts)))
            else:
                reader = csv.DictReader(fh, delimiter=sep)
                for row in reader:
                    rows.append(dict(row))
        return self.harmonize_rows(rows, ref_variants, audit_json_path=audit_json_path)
