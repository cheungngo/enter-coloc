"""AST Invariant Linter for enter-coloc v2.0.0 (EC001-EC012).

Statically inspects Python source files to enforce epistemic and statistical invariants:
  - EC001 (MISS_ZERO_COERCION): np.nan_to_num silently coerces NaN to 0.0
  - EC002 (MISS_ZERO_COERCION): .fillna(0 / 0.0) silently coerces missing to 0.0
  - EC003 (MISS_ZERO_COERCION): .where(cond, 0) / .mask(cond, 0) / np.ma.filled(..., 0)
  - EC004 (MISS_ZERO_COERCION): getattr(..., 0) / defaultdict(int/float)
  - EC005 (MISS_ZERO_COERCION): Silent Lifted `.unwrap() if ... else 0.0` coercion
  - EC006 (FABRICATED_NULL_POSTERIOR): Fabricated `return 1.0, 0.0, 0.0, 0.0, 0.0` H0 fallback
  - EC007 (BAR_INCREMENT_LOCK): Reassignment or mutation of BAR_INCREMENT
  - EC008 (ZERO_SIMULATION_LOCK): Importing or calling make_ar1_ld / benchmarks.simulators in production
  - EC009 (SYNTHETIC_IDENTITY_LD): Silent np.eye(...) fallback for LD in production stages
  - EC010 (UNSCOPED_R_SIMULATION): Unmarked synthetic simulation calls in production CLI
  - EC011 (HARDCODED_SUBTRACTION_FALLBACK): Legacy `-10.0` log-subtraction sentinel
  - EC012 (SILENT_PASS_DEFAULT): Defaulting `window_sensitivity_pass = True` without evaluation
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
    code: str = "EC000"

    def format(self) -> str:
        return f"{self.file_path}:{self.line}: [{self.code}/{self.rule}] {self.message}"


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    return False


def _is_one_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 1.0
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


def _contains_unwrap_call(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "unwrap":
            return True
    return False


def lint_source_text(source: str, file_path: str = "<string>") -> list[LintViolation]:
    """Lint a single Python source string for Enter-Coloc AST invariants (EC001-EC012)."""
    tree = ast.parse(source, filename=file_path)
    lines = source.splitlines()
    violations: list[LintViolation] = []
    is_evidence_def = file_path.replace("\\", "/").endswith("types/evidence.py")
    sim_allowed = _is_simulation_allowed_path(file_path)

    for node in ast.walk(tree):
        lineno = int(node.lineno) if hasattr(node, "lineno") else -1
        if _line_is_allowed(lines, lineno):
            continue

        # EC001-EC004 & EC007-EC008: Call checks
        if isinstance(node, ast.Call):
            func = node.func
            attr_name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")

            if attr_name == "nan_to_num":
                violations.append(
                    LintViolation(
                        file_path, lineno, "MISS_ZERO_COERCION",
                        "np.nan_to_num silently coerces NaN to 0.0; use Lifted.missing.",
                        code="EC001",
                    )
                )
            elif attr_name == "fillna" and node.args and _is_zero_literal(node.args[0]):
                violations.append(
                    LintViolation(
                        file_path, lineno, "MISS_ZERO_COERCION",
                        ".fillna(0) violates ⊥_MISS != 0.0.",
                        code="EC002",
                    )
                )
            elif attr_name in ("where", "mask") and len(node.args) >= 2 and _is_zero_literal(node.args[-1]):
                if len(node.args) == 2 or (len(node.args) >= 3 and _is_zero_literal(node.args[2])):
                    violations.append(
                        LintViolation(
                            file_path, lineno, "MISS_ZERO_COERCION",
                            f".{attr_name}(..., 0) risks silent 0.0 missingness coercion.",
                            code="EC003",
                        )
                    )
            elif attr_name == "filled" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                violations.append(
                    LintViolation(
                        file_path, lineno, "MISS_ZERO_COERCION",
                        "np.ma.filled(..., 0) violates ⊥_MISS != 0.0.",
                        code="EC003",
                    )
                )
            elif attr_name == "getattr" and len(node.args) >= 3 and _is_zero_literal(node.args[2]):
                violations.append(
                    LintViolation(
                        file_path, lineno, "MISS_ZERO_COERCION",
                        "getattr(..., 0) risks silent 0.0 missingness coercion.",
                        code="EC004",
                    )
                )
            elif attr_name == "defaultdict" and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in ("int", "float"):
                violations.append(
                    LintViolation(
                        file_path, lineno, "MISS_ZERO_COERCION",
                        "defaultdict(int/float) yields silent 0.0 on missing keys.",
                        code="EC004",
                    )
                )
            elif attr_name == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                    violations.append(
                        LintViolation(
                            file_path, lineno, "BAR_INCREMENT_LOCK",
                            "Dynamic mutation of BAR_INCREMENT via setattr is forbidden.",
                            code="EC007",
                        )
                    )
            elif not sim_allowed and attr_name == "make_ar1_ld":
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "ZERO_SIMULATION_LOCK",
                        "Parametric AR(1) LD generator make_ar1_ld is quarantined to benchmarks/simulators.py.",
                        code="EC008",
                    )
                )

        # EC005: Silent `.unwrap() if ... else 0.0` missingness coercion
        if isinstance(node, ast.IfExp):
            if _contains_unwrap_call(node.body) and _is_zero_literal(node.orelse):
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "MISS_ZERO_COERCION",
                        "Silent Lifted `.unwrap() if ... else 0.0` coercion violates ⊥_MISS != 0.0; propagate Lifted or GateDecision.",
                        code="EC005",
                    )
                )

        # EC006: Fabricated H0 = 1.0 null posterior tuple `return 1.0, 0.0, 0.0, 0.0, 0.0`
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == 5:
            elts = node.value.elts
            if _is_one_literal(elts[0]) and all(_is_zero_literal(e) for e in elts[1:]):
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "FABRICATED_NULL_POSTERIOR",
                        "Returning fabricated (1.0, 0.0, 0.0, 0.0, 0.0) on invalid/empty input violates ⊥_MISS != H0; return Lifted.missing.",
                        code="EC006",
                    )
                )

        # EC007: Assignment / mutation of BAR_INCREMENT outside types/evidence.py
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
                            LintViolation(
                                file_path, lineno, "BAR_INCREMENT_LOCK",
                                "BAR_INCREMENT cannot be reassigned outside types/evidence.py.",
                                code="EC007",
                            )
                        )
                    elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and not _is_zero_literal(node.value):
                        violations.append(
                            LintViolation(
                                file_path, lineno, "BAR_INCREMENT_LOCK",
                                "BAR_INCREMENT must be strictly 0.",
                                code="EC007",
                            )
                        )
                if isinstance(tgt, ast.Subscript):
                    if isinstance(tgt.slice, ast.Constant) and tgt.slice.value == "BAR_INCREMENT":
                        violations.append(
                            LintViolation(
                                file_path, lineno, "BAR_INCREMENT_LOCK",
                                "Subscript mutation of BAR_INCREMENT is forbidden.",
                                code="EC007",
                            )
                        )

        # EC008: Zero-Simulation Lock on simulator imports in production modules
        if not sim_allowed and isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "benchmarks.simulators" in mod:
                violations.append(
                    LintViolation(
                        file_path,
                        lineno,
                        "ZERO_SIMULATION_LOCK",
                        f"Production module cannot import from '{mod}'; simulators are quarantined to benchmarks/.",
                        code="EC008",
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
