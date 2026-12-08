"""cykfold: Cython port of KFOLD, kinetic Monte Carlo RNA folding.

Trajectories are bit-identical to the original FORTRAN95 KFOLD for the
same seed. Start with :class:`KFold`.
"""

from ._core import nucleation_table, random_stream
from .formats import (
    StartFile,
    fortran_e,
    log_text,
    parse_start_file,
    read_start_file,
    trajectory_text,
)
from .kfold import (
    DEFAULT_SEED,
    KFold,
    KfoldOutput,
    Trajectory,
    run_kfold,
    structure_energy,
)
from .structure import (
    KfoldError,
    dot_bracket,
    pair_table,
    validate_sequence,
    validate_structure,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SEED",
    "KFold",
    "KfoldError",
    "KfoldOutput",
    "StartFile",
    "Trajectory",
    "dot_bracket",
    "fortran_e",
    "log_text",
    "nucleation_table",
    "pair_table",
    "parse_start_file",
    "random_stream",
    "read_start_file",
    "run_kfold",
    "structure_energy",
    "trajectory_text",
    "validate_sequence",
    "validate_structure",
]
