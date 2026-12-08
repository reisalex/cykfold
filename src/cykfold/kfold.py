"""Modern Python interface to the KFOLD simulation core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from . import _core
from .formats import StartFile, log_text, trajectory_text
from .structure import KfoldError, validate_sequence, validate_structure

if TYPE_CHECKING:
    import pandas as pd

DEFAULT_SEED = 61928712
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def _check_seed(seed: int) -> int:
    """Return ``seed`` if it fits KFOLD's 32-bit INTEGER."""
    if not INT32_MIN <= int(seed) <= INT32_MAX:
        raise KfoldError(f"seed {seed} does not fit in 32 bits")
    return int(seed)


def structure_energy(sequence: str, structure: str) -> float:
    """Free energy (kcal/mol) of a dot-bracket structure (``ESTRUC``).

    The value is KFOLD's single precision energy, returned as a Python
    float.

    >>> round(structure_energy("GGACUUCGGUCC", "((((....))))"), 2)
    -7.1
    """
    validate_sequence(sequence)
    pairs = validate_structure(sequence, structure)
    return _core.structure_energy(sequence, pairs)


@dataclass
class Trajectory:
    """One simulation run, sampled on KFOLD's output schedule.

    Snapshots are taken at 0.01, 0.02, ... 0.09, 0.1, 0.2, ... us
    (9 points per decade) and record the structure present at that
    time.
    """

    sequence: str
    times: list[float] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)
    structures: list[str] = field(default_factory=list)
    first_passage: Optional[float] = None
    end_time: float = 0.0
    steps: int = 0

    def __len__(self) -> int:
        return len(self.times)

    def to_kfold_text(self) -> str:
        """The snapshots as KFOLD writes its trajectory (``-o``) file."""
        return trajectory_text(
            self.sequence, self.times, self.energies, self.structures
        )

    def to_dataframe(self) -> "pd.DataFrame":
        """Snapshots as a pandas DataFrame (requires pandas).

        Columns are ``time_us``, ``energy_kcal_mol`` and ``structure``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "time_us": self.times,
                "energy_kcal_mol": self.energies,
                "structure": self.structures,
            }
        )


class KFold:
    """Stochastic folding simulation of one RNA, reproducing KFOLD.

    Parameters
    ----------
    sequence
        Nucleotides A, C, G, U (T is read as U, case is ignored).
    start
        Initial dot-bracket structure; unfolded if omitted.
    seed
        Random seed (KFOLD ``-s``), any 32-bit integer.

    Examples
    --------
    >>> sim = KFold("GGACUUCGGUCC", seed=1234)
    >>> traj = sim.run(10.0, stop="((((....))))")
    >>> traj.end_time > 0
    True
    """

    def __init__(
        self,
        sequence: str,
        start: Optional[str] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        validate_sequence(sequence)
        start_pairs = None
        if start is not None:
            start_pairs = validate_structure(sequence, start)
        self._sequence = sequence
        self._start = start if start is not None else "." * len(sequence)
        self._engine = _core.Engine(
            sequence, start_pairs, _check_seed(seed)
        )

    def __repr__(self) -> str:
        return (
            f"KFold(n={self.n}, time={self.time:.6g}, "
            f"structure={self.structure!r})"
        )

    @property
    def sequence(self) -> str:
        """The simulated sequence."""
        return self._sequence

    @property
    def start(self) -> str:
        """The start structure in dot-bracket notation."""
        return self._start

    @property
    def n(self) -> int:
        """Number of nucleotides."""
        return self._engine.n

    @property
    def time(self) -> float:
        """Current simulation time (us)."""
        return self._engine.time

    @property
    def steps(self) -> int:
        """Reactions fired since the last restart."""
        return self._engine.steps

    @property
    def structure(self) -> str:
        """Current structure in dot-bracket notation."""
        return self._engine.structure

    @property
    def pairs(self) -> list[int]:
        """Current 1-based pair table (index 0 unused)."""
        return self._engine.pairs

    @property
    def energy(self) -> float:
        """Free energy of the current structure (kcal/mol)."""
        return self._engine.energy

    @property
    def total_rate(self) -> float:
        """Total rate (1/us) of leaving the current structure."""
        return self._engine.total_rate

    @property
    def rng_seed(self) -> int:
        """Current internal state of the random number generator."""
        return self._engine.rng_seed

    def step(self) -> float:
        """Fire one reaction and return the new time (us)."""
        return self._engine.step()

    def restart(self) -> None:
        """Return to the start structure at time zero.

        The random number stream continues, as between KFOLD's ``-n``
        simulations.
        """
        self._engine.restart()

    def run(self, tmax: float, stop: Optional[str] = None) -> Trajectory:
        """Restart and simulate until ``tmax`` us or ``stop`` is reached.

        Parameters
        ----------
        tmax
            Maximum simulation time in microseconds.
        stop
            Optional target structure; the run ends when it is first
            reached and its time is stored as ``first_passage``.
        """
        stop_pairs = None
        if stop is not None:
            stop_pairs = validate_structure(self._sequence, stop)
        times, energies, structures, fpt, end, steps = self._engine.run(
            float(tmax), stop_pairs
        )
        return Trajectory(
            self._sequence, times, energies, structures, fpt, end, steps
        )

    def first_passage_times(
        self, stop: str, tmax: float, nsim: int
    ) -> list[Optional[float]]:
        """Run ``nsim`` simulations and return each first passage time.

        An entry is None when ``tmax`` was reached before ``stop``.
        """
        stop_pairs = validate_structure(self._sequence, stop)
        return [
            self._engine.run(float(tmax), stop_pairs)[3]
            for _ in range(nsim)
        ]


@dataclass
class KfoldOutput:
    """Everything ``Kfold.x`` writes for one invocation."""

    sequence: str
    trajectories: list[Trajectory]
    first_passage_times: list[float]

    def trajectory_text(self) -> str:
        """Contents of the trajectory (``-o``) file."""
        return "".join(t.to_kfold_text() for t in self.trajectories)

    def log_text(self) -> str:
        """Contents of the first passage time log (``-l``) file."""
        return log_text(self.first_passage_times)


def run_kfold(
    start_file: StartFile,
    nsim: int = 1,
    tmax: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> KfoldOutput:
    """Reproduce a complete ``Kfold.x -n nsim -t tmax -s seed`` run."""
    sim = KFold(start_file.sequence, start_file.start, seed)
    trajectories = [sim.run(tmax, start_file.stop) for _ in range(nsim)]
    fpts = [
        t.first_passage
        for t in trajectories
        if t.first_passage is not None
    ]
    return KfoldOutput(start_file.sequence, trajectories, fpts)
