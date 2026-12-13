"""Stage 5: Backend Provenance Taxonomy (Plan Section 15.1) & Optional Rscript Cross-Verification Bridge."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from enter_coloc._version import __version__
from enter_coloc.types.lifted import Lifted, MissingReason


class BackendKind(str, Enum):
    """Honest provenance category for every statistical backend (Plan Section 15.1)."""

    OFFICIAL_PACKAGE = "official_package"
    REFERENCE_IMPLEMENTATION = "reference_implementation"
    VALIDATED_REIMPLEMENTATION = "validated_reimplementation"
    NATIVE_APPROXIMATION = "native_approximation"
    INSPIRED_DIAGNOSTIC = "inspired_diagnostic"
    EXPERIMENTAL = "experimental"


@dataclass(frozen=True)
class BackendProvenance:
    """Exact software backend provenance logged in every MethodAuditVote and schema v2."""

    package_name: str
    package_version: str
    function_name: str
    r_version: str | None = None
    is_r_backend: bool = False
    backend_kind: BackendKind = BackendKind.NATIVE_APPROXIMATION
    reference_equivalence_verified: bool = False
    primary_evidence_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_name": self.package_name,
            "package_version": self.package_version,
            "function_name": self.function_name,
            "r_version": self.r_version,
            "is_r_backend": bool(self.is_r_backend),
            "backend_kind": self.backend_kind.value,
            "reference_equivalence_verified": bool(self.reference_equivalence_verified),
            "primary_evidence_eligible": bool(self.primary_evidence_eligible),
        }


def native_python_provenance(
    function_name: str,
    *,
    backend_kind: BackendKind = BackendKind.NATIVE_APPROXIMATION,
    reference_equivalence_verified: bool = False,
    primary_evidence_eligible: bool = False,
) -> BackendProvenance:
    """Create canonical BackendProvenance for native Python enter-coloc functions."""
    return BackendProvenance(
        package_name="enter-coloc",
        package_version=__version__,
        function_name=function_name,
        r_version=None,
        is_r_backend=False,
        backend_kind=backend_kind,
        reference_equivalence_verified=reference_equivalence_verified,
        primary_evidence_eligible=primary_evidence_eligible,
    )


@dataclass(frozen=True)
class RColocVerificationResult:
    """Cross-verification result from official R coloc / hyprcoloc."""

    available: bool
    provenance: BackendProvenance
    pp_h3: Lifted[float]
    pp_h4: Lifted[float]
    n_cs_pairs: int = 0
    raw_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "provenance": self.provenance.to_dict(),
            "pp_h3": self.pp_h3.to_dict(),
            "pp_h4": self.pp_h4.to_dict(),
            "n_cs_pairs": int(self.n_cs_pairs),
            "raw_summary": self.raw_summary,
        }


class RColocVerifier:
    """Zero-dependency Rscript bridge to official CRAN coloc and hyprcoloc."""

    def __init__(self, rscript_bin: str | None = None, timeout_sec: float = 120.0) -> None:
        self.rscript_bin = rscript_bin or shutil.which("Rscript")
        self.timeout_sec = float(timeout_sec)

    @property
    def is_r_available(self) -> bool:
        return self.rscript_bin is not None

    def _run_r_script(self, script_text: str) -> tuple[bool, str, str]:
        if not self.rscript_bin:
            return False, "", "Rscript executable not found on PATH."
        with tempfile.TemporaryDirectory(prefix="enter_coloc_r_") as tmpdir:
            script_path = Path(tmpdir) / "run_coloc.R"
            script_path.write_text(script_text, encoding="utf-8")
            proc = subprocess.run(
                [self.rscript_bin, "--vanilla", str(script_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            return proc.returncode == 0, proc.stdout, proc.stderr

    def probe_r_environment(self) -> dict[str, Any]:
        """Inspect R version and installed CRAN coloc / hyprcoloc package versions."""
        if not self.is_r_available:
            return {"r_available": False, "r_version": None, "coloc_version": None, "hyprcoloc_version": None}
        code = (
            'rv <- R.version.string\n'
            'cv <- if (requireNamespace("coloc", quietly=TRUE)) as.character(packageVersion("coloc")) else ""\n'
            'hv <- if (requireNamespace("hyprcoloc", quietly=TRUE)) as.character(packageVersion("hyprcoloc")) else ""\n'
            'cat(sprintf("{\\"r_version\\":\\"%s\\",\\"coloc_version\\":\\"%s\\",\\"hyprcoloc_version\\":\\"%s\\"}\\n", rv, cv, hv))\n'
        )
        ok, stdout, _stderr = self._run_r_script(code)
        if not ok or not stdout.strip():
            return {"r_available": False, "r_version": None, "coloc_version": None, "hyprcoloc_version": None}
        try:
            data = json.loads(stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            return {"r_available": False, "r_version": None, "coloc_version": None, "hyprcoloc_version": None}
        return {
            "r_available": True,
            "r_version": data.get("r_version") or None,
            "coloc_version": data.get("coloc_version") or None,
            "hyprcoloc_version": data.get("hyprcoloc_version") or None,
        }

    def run_coloc_susie(
        self,
        beta1: np.ndarray,
        varbeta1: np.ndarray,
        beta2: np.ndarray,
        varbeta2: np.ndarray,
        ld_matrix: np.ndarray,
        snp_ids: Sequence[str],
        *,
        n1: int = 50_000,
        n2: int = 50_000,
        L: int = 10,
        p1: float = 1e-4,
        p2: float = 1e-4,
        p12: float = 1e-5,
    ) -> RColocVerificationResult:
        """Invoke official CRAN coloc::runsusie + coloc::coloc.susie (L=10)."""
        env = self.probe_r_environment()
        if not env["r_available"] or not env["coloc_version"]:
            prov = BackendProvenance(
                package_name="coloc",
                package_version="unavailable",
                function_name="coloc::coloc.susie",
                r_version=env["r_version"],
                is_r_backend=True,
                backend_kind=BackendKind.OFFICIAL_PACKAGE,
                reference_equivalence_verified=False,
                primary_evidence_eligible=False,
            )
            miss = Lifted.missing(
                MissingReason.UNDERPOWERED_OVERLAP,
                sheet_ref="Oai290-A",
                detail="Official R coloc::coloc.susie backend unavailable in current environment.",
                metrics={"r_available": env["r_available"]},
            )
            return RColocVerificationResult(available=False, provenance=prov, pp_h3=miss, pp_h4=miss)

        with tempfile.TemporaryDirectory(prefix="enter_coloc_susie_") as tmpdir:
            td = Path(tmpdir)
            np.savetxt(td / "d1.csv", np.column_stack([beta1, varbeta1]), delimiter=",")
            np.savetxt(td / "d2.csv", np.column_stack([beta2, varbeta2]), delimiter=",")
            np.savetxt(td / "ld.csv", ld_matrix, delimiter=",")
            (td / "snps.txt").write_text("\n".join(snp_ids) + "\n", encoding="utf-8")

            r_code = f"""
            suppressPackageStartupMessages(library(coloc))
            snps <- readLines("{td.as_posix()}/snps.txt")
            d1m <- as.matrix(read.csv("{td.as_posix()}/d1.csv", header=FALSE))
            d2m <- as.matrix(read.csv("{td.as_posix()}/d2.csv", header=FALSE))
            R <- as.matrix(read.csv("{td.as_posix()}/ld.csv", header=FALSE))
            rownames(R) <- snps; colnames(R) <- snps
            d1 <- list(beta=d1m[,1], varbeta=d1m[,2], snp=snps, position=seq_along(snps), type="quant", N={int(n1)}, sdY=1, LD=R)
            d2 <- list(beta=d2m[,1], varbeta=d2m[,2], snp=snps, position=seq_along(snps), type="quant", N={int(n2)}, sdY=1, LD=R)
            s1 <- runsusie(d1, L={int(L)})
            s2 <- runsusie(d2, L={int(L)})
            res <- coloc.susie(s1, s2, p1={float(p1)}, p2={float(p2)}, p12={float(p12)})
            if (is.null(res$summary) || nrow(res$summary) == 0) {{
                cat('{{"n_pairs":0,"max_h3":null,"max_h4":null}}\\n')
            }} else {{
                h3 <- max(res$summary$PP.H3.abf, na.rm=TRUE)
                h4 <- max(res$summary$PP.H4.abf, na.rm=TRUE)
                cat(sprintf('{{"n_pairs":%d,"max_h3":%.8f,"max_h4":%.8f}}\\n', nrow(res$summary), h3, h4))
            }}
            """
            ok, stdout, stderr = self._run_r_script(r_code)
            prov = BackendProvenance(
                package_name="coloc",
                package_version=str(env["coloc_version"]),
                function_name="coloc::coloc.susie",
                r_version=env["r_version"],
                is_r_backend=True,
                backend_kind=BackendKind.OFFICIAL_PACKAGE,
                reference_equivalence_verified=True,
                primary_evidence_eligible=True,
            )
            if not ok or not stdout.strip():
                miss = Lifted.missing(
                    MissingReason.NO_CONVERGENCE,
                    sheet_ref="Oai290-A",
                    detail=f"R coloc::coloc.susie failed: {stderr.strip()[:200]}",
                )
                return RColocVerificationResult(available=True, provenance=prov, pp_h3=miss, pp_h4=miss)
            parsed = json.loads(stdout.strip().splitlines()[-1])
            if parsed.get("max_h4") is None:
                miss = Lifted.missing(MissingReason.NO_CONVERGENCE, sheet_ref="Oai290-A", detail="No SuSiE CS pairs.")
                return RColocVerificationResult(
                    available=True, provenance=prov, pp_h3=miss, pp_h4=miss, n_cs_pairs=0, raw_summary=parsed
                )
            return RColocVerificationResult(
                available=True,
                provenance=prov,
                pp_h3=Lifted.observed(float(parsed["max_h3"])),
                pp_h4=Lifted.observed(float(parsed["max_h4"])),
                n_cs_pairs=int(parsed["n_pairs"]),
                raw_summary=parsed,
            )
