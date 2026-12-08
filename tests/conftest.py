"""Shared fixtures: locate the FORTRAN reference data in kfold/tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def kfold_tests_dir() -> Path:
    """``KFOLD_TESTS_DIR`` or the kfold checkout next to this repo."""
    default = HERE.parent.parent / "kfold" / "tests"
    return Path(os.environ.get("KFOLD_TESTS_DIR", default))


def load_manifest(kind: str) -> list[dict[str, str]]:
    """Rows of ``fixtures/manifest.tsv`` of one kind (empty if absent)."""
    path = kfold_tests_dir() / "fixtures" / "manifest.tsv"
    if not path.is_file():
        return []
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, ln.split("\t"))) for ln in lines[1:] if ln]
    return [row for row in rows if row["kind"] == kind]


@pytest.fixture(scope="session")
def tests_dir() -> Path:
    """Folder with the FORTRAN fixtures; skips if it is missing."""
    path = kfold_tests_dir()
    if not (path / "fixtures" / "manifest.tsv").is_file():
        pytest.skip(f"KFOLD fixtures not found at {path}")
    return path
