"""Governance, claims register, and AST invariant linting."""

from enter_coloc.governance.ast_guard import LintViolation, lint_paths, lint_source_text
from enter_coloc.governance.claims import (
    CLAIMS_REGISTER,
    CORPUS_PARTITION_COUNTS,
    EXCLUDED_FAMILIES,
    TOTAL_SURVEYED_FILES,
    ClaimRecord,
    validate_claims,
)

__all__ = [
    "CLAIMS_REGISTER",
    "CORPUS_PARTITION_COUNTS",
    "EXCLUDED_FAMILIES",
    "TOTAL_SURVEYED_FILES",
    "ClaimRecord",
    "LintViolation",
    "lint_paths",
    "lint_source_text",
    "validate_claims",
]
