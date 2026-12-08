"""Drop-in replacement for KFOLD's ``Kfold.x`` command line program.

Arguments and defaults match ``Kfold.x``; output files are
byte-identical for the same seed::

    cykfold -n nsim -i seqfile -o trajectory -l logfile -t tmax -s seed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .formats import read_start_file
from .kfold import DEFAULT_SEED, run_kfold
from .structure import KfoldError


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (single-dash flags, as Kfold.x)."""
    parser = argparse.ArgumentParser(
        prog="cykfold",
        description="Kinetic Monte Carlo RNA folding (KFOLD).",
    )
    parser.add_argument("-n", type=int, default=1, help="simulations")
    parser.add_argument("-i", default="seq.fasta", help="input file")
    parser.add_argument("-o", default="seq.traj", help="trajectory")
    parser.add_argument("-l", default="seq.log", help="passage log")
    parser.add_argument("-t", type=float, default=1.0, help="time (us)")
    parser.add_argument("-s", type=int, default=DEFAULT_SEED, help="seed")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line program and return its exit status."""
    args = build_parser().parse_args(argv)
    try:
        start_file = read_start_file(args.i)
        out = run_kfold(start_file, args.n, args.t, args.s)
    except (OSError, KfoldError) as err:
        print(f"cykfold: {err}", file=sys.stderr)
        return 1

    # Write the trajectory and first passage time files
    Path(args.o).write_text(out.trajectory_text())
    Path(args.l).write_text(out.log_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
