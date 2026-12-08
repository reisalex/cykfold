"""Reading and writing KFOLD's text formats.

The writers reproduce ``Kfold.x`` byte for byte: trajectory records are
``2E16.8`` (time, energy) followed by the sequence and the structure as
``(10000A1)`` records, and the log file lists first passage times as
``E16.8``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .structure import KfoldError

A1_RECORD = 10000


def fortran_e(value: float, width: int = 16, digits: int = 8) -> str:
    """Format ``value`` like gfortran's ``Ew.d`` edit descriptor.

    >>> fortran_e(0.01)
    '  0.10000000E-01'
    """
    if value == 0.0:
        body = "0." + "0" * digits + "E+00"
    elif math.isnan(value):
        body = "NaN"
    elif math.isinf(value):
        body = "Infinity" if value > 0 else "-Infinity"
    else:
        # Python gives d.ddd..e<exp>; FORTRAN wants 0.dddd..E<exp+1>
        mant, exp = f"{abs(value):.{digits - 1}e}".split("e")
        exponent = int(exp) + 1
        sign = "-" if value < 0 else ""
        esign = "-" if exponent < 0 else "+"
        if abs(exponent) <= 99:
            etext = f"E{esign}{abs(exponent):02d}"
        else:
            etext = f"{esign}{abs(exponent):03d}"
        body = f"{sign}0.{mant.replace('.', '')}{etext}"
    return body.rjust(width)


def _a1_record(text: str) -> str:
    """Lines of a ``(10000A1)`` record, wrapped as FORTRAN does."""
    if not text:
        return "\n"
    return "".join(
        text[k : k + A1_RECORD] + "\n"
        for k in range(0, len(text), A1_RECORD)
    )


def trajectory_text(
    sequence: str,
    times: Sequence[float],
    energies: Sequence[float],
    structures: Sequence[str],
) -> str:
    """Render snapshots exactly as KFOLD writes its ``-o`` file."""
    seq_record = _a1_record(sequence)
    parts = []
    for time, energy, structure in zip(times, energies, structures):
        parts.append(fortran_e(time) + fortran_e(energy) + "\n")
        parts.append(seq_record)
        parts.append(_a1_record(structure))
    return "".join(parts)


def log_text(times: Sequence[float]) -> str:
    """Render first passage times as KFOLD writes its ``-l`` file."""
    return "".join(fortran_e(t) + "\n" for t in times)


@dataclass(frozen=True)
class StartFile:
    """Contents of a KFOLD input file."""

    sequence: str
    start: Optional[str] = None
    stop: Optional[str] = None


def parse_start_file(text: str) -> StartFile:
    """Parse the text of a KFOLD ``.start`` file.

    Like KFOLD's list-directed reads, each record contributes its first
    whitespace-separated token and blank lines are skipped. Structures
    are cut or padded with ``.`` to the sequence length.
    """
    tokens = [ln.split()[0] for ln in text.splitlines() if ln.split()]
    if not tokens:
        raise KfoldError("input file is empty")
    sequence = tokens[0]
    n = len(sequence)

    # Fit optional start and stop structures to the sequence length
    fitted = [tok[:n].ljust(n, ".") for tok in tokens[1:3]]
    fitted += [None] * (2 - len(fitted))
    return StartFile(sequence, fitted[0], fitted[1])


def read_start_file(path: str | Path) -> StartFile:
    """Read and parse a KFOLD ``.start`` file from disk."""
    return parse_start_file(Path(path).read_text())
