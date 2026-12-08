"""Extract the Turner energy tables from the KFOLD FORTRAN sources.

Parses the ``DATA`` statements in ``kfold/src/ENERGY/*.f90`` and writes
the same tables as source code for the Rust port (``params.rs``) or as a
C header for the Cython port (``kfold_params.h``), so no value is ever
transcribed by hand.

Every table that is keyed on a closing base pair is written as one array
with the pair type first, in the KFOLD order AU, CG, GC, UA, GU, UG.
All other indices are shifted to start at 0. Values keep the literal
text of the FORTRAN source, so they round to the same single precision
numbers.

Usage::

    python3 tools/extract_params.py rust ../kfold/src/ENERGY \\
        > src/params.rs
    python3 tools/extract_params.py c ../kfold/src/ENERGY \\
        > src/cykfold/kfold_params.h
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PAIR_ORDER = ("au", "cg", "gc", "ua", "gu", "ug")

# (file stem, output name, inner dimensions) for pair-keyed tables
PAIR_TABLES = (
    ("tstack", "TSTACK", (4, 4)),
    ("tstackh", "TSTACKH", (4, 4)),
    ("tstacki", "TSTACKI", (4, 4)),
    ("tdangle3", "TDANGLE3", (4,)),
    ("tdangle5", "TDANGLE5", (4,)),
    ("tint11", "TINT11", (4, 24)),
    ("tint12", "TINT12", (16, 24)),
    ("tint22", "TINT22", (96, 16)),
)

# (file stem, array name, output name) for 1D loop tables
LOOP_TABLES = (
    ("ehair", "elh", "HAIRPIN_INIT"),
    ("ebulge", "elb", "BULGE_INIT"),
    ("ebulge", "eli", "INTERIOR_INIT"),
    ("ebulge", "f", "ASYMMETRY"),
    ("tloop", "ener", "TETRALOOP_BONUS"),
)

DATA_RE = re.compile(
    r"DATA\s*\(\s*(\w+)\s*\(([^)]*)\)\s*,\s*\w+\s*=\s*1\s*,\s*(\d+)\s*\)"
    r"\s*/(.*?)/",
    re.S,
)


def read_data(path: Path) -> dict[str, dict[tuple[int, ...], list[str]]]:
    """Return ``{array: {fixed_indices: [literal values]}}`` for a file.

    Comment lines are dropped and continuation ampersands removed
    before matching ``DATA (name(r, i), i=1, n) / ... /`` statements.
    """
    lines = [
        ln
        for ln in path.read_text().splitlines()
        if not ln.lstrip().startswith("!")
    ]
    text = " ".join(lines).replace("&", " ")
    out: dict[str, dict[tuple[int, ...], list[str]]] = {}
    for name, idx, count, body in DATA_RE.findall(text):
        fixed = tuple(
            int(tok) for tok in idx.split(",") if tok.strip().isdigit()
        )
        values = [v.strip() for v in body.split(",") if v.strip()]
        if len(values) != int(count):
            raise ValueError(f"{path.name}:{name}{fixed} count mismatch")
        out.setdefault(name, {})[fixed] = values
    return out


def literal(value: str) -> str:
    """Normalise a FORTRAN real literal (e.g. ``-0.30e0``, ``1.70``)."""
    value = value.replace("d", "e").replace("D", "e")
    if value.startswith("+"):
        value = value[1:]
    return value


def pair_table(
    data: dict[str, dict[tuple[int, ...], list[str]]],
    dims: tuple[int, ...],
) -> list:
    """Return a nested list ``[pair][dims...]`` of literal strings."""
    table = []
    for pair in PAIR_ORDER:
        rows = data[pair]
        if len(dims) == 1:
            table.append([literal(v) for v in rows[()]])
        else:
            table.append(
                [
                    [literal(v) for v in rows[(r + 1,)]]
                    for r in range(dims[0])
                ]
            )
    return table


def tetraloops(path: Path) -> list[str]:
    """Return the 30 tetraloop hexamers listed in ``tloop.f90``."""
    text = " ".join(
        ln
        for ln in path.read_text().splitlines()
        if not ln.lstrip().startswith("!")
    )
    body = re.search(r"DATA\s*\(cseq\(i\).*?/(.*?)/", text, re.S)
    seqs = re.findall(r"'([ACGU]{6})'", body.group(1))
    if len(seqs) != 30:
        raise ValueError("expected 30 tetraloops")
    return seqs


def collect(energy_dir: Path) -> dict:
    """Read every table from the ENERGY directory."""
    tables: dict = {"pair": {}, "loop": {}}
    for stem, name, dims in PAIR_TABLES:
        data = read_data(energy_dir / f"{stem}.f90")
        tables["pair"][name] = (dims, pair_table(data, dims))
    for stem, arr, name in LOOP_TABLES:
        data = read_data(energy_dir / f"{stem}.f90")
        tables["loop"][name] = [literal(v) for v in data[arr][()]]
    tables["tetraloops"] = tetraloops(energy_dir / "tloop.f90")
    return tables


def fmt_rust(value, depth: int = 0) -> str:
    """Format a nested list of literals as a Rust array expression."""
    if isinstance(value, str):
        return f"{value}f32" if "." in value or "e" in value else value
    pad = "    " * (depth + 1)
    if isinstance(value[0], str):
        items = [fmt_rust(v) for v in value]
        rows = [
            ", ".join(items[i : i + 8]) for i in range(0, len(items), 8)
        ]
        inner = (",\n" + pad).join(rows)
        return "[\n" + pad + inner + ",\n" + "    " * depth + "]"
    inner = (",\n" + pad).join(fmt_rust(v, depth + 1) for v in value)
    return "[\n" + pad + inner + ",\n" + "    " * depth + "]"


def emit_rust(tables: dict) -> str:
    """Return the generated Rust module source."""
    out = [
        "//! Turner energy tables from KFOLD (generated, do not edit).",
        "//!",
        "//! Generated by `tools/extract_params.py` from",
        "//! `kfold/src/ENERGY/*.f90`. Pair-keyed tables are indexed",
        "//! `[pair][..]` with pairs ordered AU, CG, GC, UA, GU, UG and",
        "//! nucleotides A=0, C=1, G=2, U=3.",
        "",
        "#![allow(clippy::excessive_precision)]",
        "#![allow(clippy::approx_constant)]",
        "",
    ]
    for name, (dims, table) in tables["pair"].items():
        shape = "f32"
        for d in reversed(dims):
            shape = f"[{shape}; {d}]"
        out.append(
            f"pub static {name}: [{shape}; 6] = " f"{fmt_rust(table)};\n"
        )
    for name, values in tables["loop"].items():
        out.append(
            f"pub static {name}: [f32; {len(values)}] = "
            f"{fmt_rust(values)};\n"
        )
    seqs = ", ".join(f'*b"{s}"' for s in tables["tetraloops"])
    out.append(f"pub static TETRALOOPS: [[u8; 6]; 30] = [{seqs}];\n")
    return "\n".join(out)


def flat(value) -> list[str]:
    """Flatten a nested list of literals in row-major order."""
    if isinstance(value, str):
        return [value]
    return [x for v in value for x in flat(v)]


def emit_c(tables: dict) -> str:
    """Return the generated C header used by the Cython port.

    Tables are flat, row-major ``static const float`` arrays. Values
    are written as C ``float`` literals so they round exactly like the
    FORTRAN ``REAL`` constants (no detour through double precision).
    """
    out = [
        "/* Turner energy tables from KFOLD (generated, do not edit).",
        " *",
        " * Generated by tools/extract_params.py from the DATA tables in",
        " * kfold/src/ENERGY. Pair-keyed tables are flat, row-major",
        " * [pair][..] arrays with pairs ordered AU, CG, GC, UA, GU, UG",
        " * and nucleotides A=0, C=1, G=2, U=3.",
        " */",
        "#ifndef KFOLD_PARAMS_H",
        "#define KFOLD_PARAMS_H",
        "",
    ]

    def c_float(v: str) -> str:
        v = v if ("." in v or "e" in v) else v + ".0"
        return v + "f"

    def c_array(name: str, values: list[str]) -> None:
        items = [c_float(v) for v in values]
        out.append(f"static const float {name}[{len(items)}] = {{")
        for i in range(0, len(items), 6):
            out.append("    " + ", ".join(items[i : i + 6]) + ",")
        out.append("};")
        out.append("")

    for name, (dims, table) in tables["pair"].items():
        c_array(name, flat(table))
    for name, values in tables["loop"].items():
        c_array(name, values)
    seqs = [f'"{s}"' for s in tables["tetraloops"]]
    out.append("static const char TETRALOOPS[30][7] = {")
    for i in range(0, len(seqs), 6):
        out.append("    " + ", ".join(seqs[i : i + 6]) + ",")
    out.append("};")
    out.append("")
    out.append("#endif")
    out.append("")
    return "\n".join(out)


def main() -> None:
    """Parse arguments and print the generated source."""
    if len(sys.argv) != 3 or sys.argv[1] not in ("rust", "c"):
        sys.exit(__doc__)
    tables = collect(Path(sys.argv[2]))
    if sys.argv[1] == "rust":
        sys.stdout.write(emit_rust(tables))
    else:
        sys.stdout.write(emit_c(tables))


if __name__ == "__main__":
    main()
