# cykfold

A Cython port of [KFOLD](https://github.com/reisalex/kfold), the
kinetic Monte Carlo simulator of RNA folding by E. C. Dykeman. The
core is a line-by-line translation of the FORTRAN95
code, so trajectories are **bit-identical** to the original program for
the same random seed. On top sits a small, typed Python API.

## Install

Needs Python 3.9 or newer and a C compiler (Xcode command line tools on
macOS, `build-essential` on Linux, MSVC on Windows). There are no
runtime dependencies.

```bash
git clone https://github.com/reisalex/cykfold.git
cd cykfold
python -m pip install .
```

For development, install in editable mode with the test extras:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

After editing `_core.pyx`, run the editable install again to rebuild the
extension.

## Python API

```python
from cykfold import KFold, structure_energy

sim = KFold("GGACUUCGGUCC", seed=1234)

# One trajectory, up to 1 ms or until the hairpin first forms
traj = sim.run(1000.0, stop="((((....))))")
print(traj.first_passage, traj.steps)
traj_df = traj.to_dataframe()  # needs pandas

# Step by step
sim.restart()
while sim.time < 5.0:
    sim.step()
print(sim.structure, sim.energy, sim.total_rate)

# First passage times of 100 independent runs
fpts = sim.first_passage_times("((((....))))", tmax=1.0e5, nsim=100)

# Energy of any structure (kcal/mol)
structure_energy("GGACUUCGGUCC", "((((....))))")
```

`KFold` validates its inputs: sequences may use A, C, G, U or T in any
case, and structures must be balanced, use only Watson-Crick or G-U
pairs, and close hairpins of at least three nucleotides. Times are in
microseconds and energies in kcal/mol. Successive `run` calls continue
the same random number stream, like KFOLD's `-n` option.

`Trajectory` holds the snapshots that KFOLD writes, taken at
0.01, 0.02, ..., 0.09, 0.1, 0.2, ... us (nine per decade). Each snapshot
records the structure present at that time.

A longer, runnable tour (energies, a trajectory, occupancy, first
passage times and a pandas summary) is in `examples/quickstart.py`:

```bash
python examples/quickstart.py
```

## Command line

`cykfold` is a drop-in replacement for `Kfold.x`, with the same flags,
defaults and input format, and byte-identical output files:

```bash
cykfold -i seq.start -o seq.traj -l seq.log -n 10 -t 1000 -s 61928712
```

The input file holds the sequence, an optional start structure and an
optional stop structure, one per line.

## Exactness

KFOLD stores energies in single precision and rates in double
precision. The port keeps the same types and order of operations, uses
`logf` for single precision logarithms, writes the energy tables as C
`float` literals (`kfold_params.h`, generated from the FORTRAN `DATA`
statements by `tools/extract_params.py`), and is compiled with
`-ffp-contract=off` so the compiler never fuses a multiply and an add.

`tests/test_fixtures.py` checks every step of 27 seeded trajectories
(time, total rate, energy and structure), complete `Kfold.x` output
files, structure energies, the random number stream and the nucleation
rates against reference output of the original FORTRAN program. Those
fixtures live in the kfold repository under `tests/`; keep the kfold
checkout next to this one or set `KFOLD_TESTS_DIR`. Without them the
fixture tests are skipped.

To regenerate the energy tables after changing the FORTRAN sources:

```bash
python tools/extract_params.py c ../kfold/src/ENERGY \
    > src/cykfold/kfold_params.h
```

## Layout

- `src/cykfold/_core.pyx`: Cython port of the KFOLD kinetics and
  energy routines
- `src/cykfold/kfold.py`: `KFold`, `Trajectory`, `run_kfold`,
  `structure_energy`
- `src/cykfold/structure.py`: sequence and dot-bracket validation
- `src/cykfold/formats.py`: KFOLD input and output formats
- `src/cykfold/cli.py`: `Kfold.x` compatible command line
- `tests/`: unit tests and FORTRAN comparison tests

## Code style

Python follows PEP 8 and is formatted with Black; the Cython core is
checked with cython-lint. All files keep lines to 75 characters:

```bash
python -m pip install black cython-lint flake8
black --check src tests tools setup.py
cython-lint --max-line-length 75 src/cykfold/_core.pyx
flake8 src tests tools setup.py
```

## License

BSD 2-Clause, as the original KFOLD. See `LICENSE`.

Please cite E. C. Dykeman if your work uses this software.
