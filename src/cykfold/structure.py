"""Sequence and dot-bracket helpers (``CONVERT``, ``V2CT``).

Pair tables are 1-based lists of length ``n + 1``: ``pairs[i]`` is the
partner of nucleotide ``i`` or 0, and index 0 is unused. This is the
layout KFOLD uses internally and the one :mod:`cykfold._core` expects.
"""

from __future__ import annotations

NUCLEOTIDES = frozenset("ACGUTacgut")

# Watson-Crick and G-U wobble pairs, with T read as U
CANONICAL_PAIRS = frozenset({"AU", "UA", "GC", "CG", "GU", "UG"})


class KfoldError(ValueError):
    """Invalid sequence, structure or simulation input."""


def validate_sequence(sequence: str) -> str:
    """Check that ``sequence`` holds only A, C, G, U or T (any case).

    Returns the sequence unchanged so the call can be chained.
    """
    if not sequence:
        raise KfoldError("sequence is empty")
    for pos, ch in enumerate(sequence, start=1):
        if ch not in NUCLEOTIDES:
            raise KfoldError(f"invalid nucleotide {ch!r} at {pos}")
    return sequence


def pair_table(structure: str) -> list[int]:
    """Convert dot-bracket notation to a 1-based pair table.

    Characters other than ``(`` and ``)`` are unpaired, as in KFOLD.
    """
    pairs = [0] * (len(structure) + 1)
    stack: list[int] = []
    for i, ch in enumerate(structure, start=1):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if not stack:
                raise KfoldError(f"unbalanced ')' at {i}")
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
    if stack:
        raise KfoldError(f"unbalanced '(' at {stack[-1]}")
    return pairs


def dot_bracket(pairs: list[int]) -> str:
    """Convert a 1-based pair table to dot-bracket notation."""
    n = len(pairs) - 1
    out = ["."] * n
    for i in range(1, n + 1):
        j = pairs[i]
        if j > i:
            out[i - 1] = "("
            out[j - 1] = ")"
    return "".join(out)


def validate_structure(sequence: str, structure: str) -> list[int]:
    """Check a structure against a sequence and return its pair table.

    The structure must have the sequence's length, be balanced, use
    only Watson-Crick or G-U pairs and close hairpins of at least 3 nt.
    """
    if len(structure) != len(sequence):
        raise KfoldError(
            f"structure length {len(structure)} != sequence length "
            f"{len(sequence)}"
        )
    pairs = pair_table(structure)
    rna = sequence.upper().replace("T", "U")
    for i in range(1, len(sequence) + 1):
        j = pairs[i]
        if j > i:
            if rna[i - 1] + rna[j - 1] not in CANONICAL_PAIRS:
                raise KfoldError(f"non-canonical pair ({i}, {j})")
            if j - i - 1 < 3:
                raise KfoldError(f"hairpin closed by ({i}, {j}) < 3 nt")
    return pairs
