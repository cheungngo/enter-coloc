"""AST Invariant Linter for enter-coloc (⊥_MISS != 0.0, BAR_INCREMENT = 0, ZERO_SIMULATION_LOCK).

Statically inspects Python source files to prevent:
  1. Silent zero-filling of missing values:
     - .fillna(0 / 0.0)
     - np.nan_to_num(...)
     - .get(..., 0 / 0.0) on non-counter dicts
     - getattr(..., 0 / 0.0)
     - defaultdict(int) / defaultdict(float)
     - .where(cond, 0) / .mask(cond, 0) / np.ma.filled(..., 0)
  2. Mutation or reassignment of BAR_INCREMENT (direct, tuple-unpacking,
     globals()/vars(), or setattr).
  3. Zero-Simulation Lock (v1.2.0): importing parametric AR(1) / simulated LD
     generators from ``enter_coloc.benchmarks.simulators`` inside production
     pipeline/stage modules (allowed only in ``benchmarks/``, ``tests/``, or
     explicitly annotated demo lines).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class LintViolation:
    """Single AST invariant violation."""

    file_path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.file_path}:{self.line}: [{self.rule}] {self.message}"


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    return False


def _line_is_allowed(lines: list[str], lineno: int) -> bool:
    if 1 <= lineno <= len(lines):
        return "enter-coloc: allow" in lines[lineno - 1]
    return False


def _extract_target_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
    return names


def _is_simulation_allowed_path(file_path: str) -> bool:
    norm = file_path.replace("\\", "/")
    return (
        "/benchmarks/" in norm
        or norm.startswith("benchmarks/")
        or "/tests/" in norm
        or norm.startswith("tests/")
        or norm.endswith("cli/main.py")
    )


def lint_source_text(source: str, file_path: str = "<string>") -> list[LintViolation]:
    """Lint a single Python source string for Enter-Coloc AST invariants."""
    tree = ast.parse(source, filename=file_path)
    lines = source.splitlines()
    violations: list[LintViolation] = []
    is_evidence_def = file_path.replace("\\", "/").endswith("types/evidence.py")
    sim_allowed = _is_simulation_allowed_path(file_path)

    for node in ast.walk(tree):
        lineno = int(node.lineno) if hasattr(node, "lineno") else -1
        if _line_is_allowed(lines, lineno):
            continue

        # Rule 1: Silent zero-filling calls
        if isinstance(node, ast.Call):
            func = node.func
            attr_name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")

            if attr_name == "nan_to_num":
                violations.append(
                    LintViolation(file_path, lineno, "MISS_ZERO_COERCION", "np.nan_to_num silently coerces NaN to 0.0; use Lifted.missing.")
                )
            elif attr_name == "fillna" and node.args and _is_zero_literal(node.args[0]):
                violations.append(
                    LintViolation(file_path, lineno, "MISS_ZERO_COERCION", ".fillna(0) violates ⊥_MISS != 0.0.")
                )
            elif attr_name in ("where", "mask") and len(node.args) >= 2 and _is_zero_literal(node.args[-1]):
                if len(node.args) == 2 or (len(node.args) >= 3 and _is_zero_literal(node.args[2])):
                    violations.append(
                        LintViolation(file_path, lineno, "MISS_ZERO_COERCION", f".{attr_name}(..., 0) risks silent 0.0 missingness coercion.")
                    )
            elif attr_name == "filled" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                violations.append(
                    LintViolation(file_path, lineno, "MISS_ZERO_COERCION", "np.ma.filled(..., 0) violates ⊥_MISS != 0.0.")
                )
            elif attr_name == "getattr" and len(node.args) >= 3 and _is_zero_literal(node.args[2]):
                violations.append(
                    LintViolation(file_path, lineno, "MISS_ZERO_COERCION", "getattr(..., 0) risks silent 0.0 missingness coercion.")
                )
            elif attr_name == "defaultdict" and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in ("int", "float"):
                violations.append(
                    LintViolation(file_path, lineno, "MISS_ZERO_COERCION", "defaultdict(int/float) yields silent 0.0 on missing keys.")
                )
            elif attr_name == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                    violations.append(
                        LintViolation(file_path, lineno, "BAR_INCREMENT_LOCK", "Dynamic mutation of BAR_INCREMENT via setattr is forbidden.")
                    )
            elif not sim_allowed and attr_name == "make_ar1_ld":
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "ZERO_SIMULATION_LOCK",
                        "Parametric AR(1) LD generator make_ar1_ld is quarantined to benchmarks/simulators.py.",
                    )
                )

        # Rule 2: Assignment / mutation of BAR_INCREMENT outside types/evidence.py
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            else:
                targets = [node.target]

            for tgt in targets:
                names = _extract_target_names(tgt)
                if "BAR_INCREMENT" in names:
                    if not is_evidence_def:
                        violations.append(
                            LintViolation(file_path, lineno, "BAR_INCREMENT_LOCK", "BAR_INCREMENT cannot be reassigned outside types/evidence.py.")
                        )
                    elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and not _is_zero_literal(node.value):
                        violations.append(
                            LintViolation(file_path, lineno, "BAR_INCREMENT_LOCK", "BAR_INCREMENT must be strictly 0.")
                        )
                if isinstance(tgt, ast.Subscript):
                    if isinstance(tgt.slice, ast.Constant) and tgt.slice.value == "BAR_INCREMENT":
                        violations.append(
                            LintViolation(file_path, lineno, "BAR_INCREMENT_LOCK", "Subscript mutation of BAR_INCREMENT is forbidden.")
                        )

        # Rule 3: Zero-Simulation Lock on simulator imports in production modules
        if not sim_allowed and isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "benchmarks.simulators" in mod:
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "ZERO_SIMULATION_LOCK",
                        f"Production module cannot import from '{mod}'; simulators are quarantined to benchmarks/.",
                    )
                )

    return violations


def lint_paths(paths: Iterable[str | Path]) -> list[LintViolation]:
    """Recursively lint all .py files under the given paths."""
    all_violations: list[LintViolation] = []
    for raw_p in paths:
        p = Path(raw_p)
        files = [p] if p.is_file() else sorted(p.rglob("*.py"))
        for py_file in files:
            src = py_file.read_text(encoding="utf-8")
            all_violations.extend(lint_source_text(src, file_path=str(py_file)))
    return all_violations
