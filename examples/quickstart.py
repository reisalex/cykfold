"""Quickstart: simulate a 20-nt RNA and explore the trajectory.

Run from the repository root after ``pip install .``::

    python examples/quickstart.py
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

import cykfold
from cykfold import KFold

SEQUENCE = "UUGCUAAGCAACCAUUGGUU"
HAIRPIN = "..(((((.......)))))."
SEED = 42


def main() -> None:
    """Run each part of the example in turn."""
    # 1. Energy of any structure (kcal/mol)
    dg = cykfold.structure_energy(SEQUENCE, HAIRPIN)
    print(f"Sequence   {SEQUENCE}")
    print(f"Hairpin    {HAIRPIN}  dG = {dg:+.2f} kcal/mol\n")

    # 2. One trajectory from the unfolded state, sampled like KFOLD
    sim = KFold(SEQUENCE, seed=SEED)
    traj = sim.run(tmax=100.0)
    print(
        f"Ran {traj.steps} reactions to t = {traj.end_time:.1f} us, "
        f"{len(traj)} snapshots"
    )
    print(f"{'time (us)':>10}  {'dG':>6}  structure")
    rows = zip(traj.times, traj.energies, traj.structures)
    for k, (time, energy, structure) in enumerate(rows):
        # Every fourth snapshot keeps the table short
        if k % 4 == 0:
            print(f"{time:10.2f}  {energy:+6.2f}  {structure}")

    # 3. Lowest-energy snapshot and the final state
    k = min(range(len(traj)), key=traj.energies.__getitem__)
    print(
        f"\nLowest dG  {traj.structures[k]}  {traj.energies[k]:+.2f} "
        f"at {traj.times[k]:.2f} us"
    )
    print(f"At the end  {sim.structure}  {sim.energy:+.2f}\n")

    # 4. Step by step: time spent in each structure over 100 us
    sim.restart()
    dwell: dict[str, float] = defaultdict(float)
    while sim.time < 100.0:
        structure, start = sim.structure, sim.time
        sim.step()
        dwell[structure] += min(sim.time, 100.0) - start
    print("Most occupied structures (fraction of 100 us)")
    ranked = sorted(dwell.items(), key=lambda item: -item[1])
    for structure, time_us in ranked[:5]:
        print(f"  {structure}  {time_us / 100.0:6.1%}")

    # 5. First passage times to the hairpin over 50 runs
    fpts = sim.first_passage_times(HAIRPIN, tmax=1.0e4, nsim=50)
    reached = [t for t in fpts if t is not None]
    print(
        f"\nFirst passage to the hairpin: {len(reached)}/50 runs, "
        f"mean {statistics.mean(reached):.2f} us, "
        f"median {statistics.median(reached):.2f} us"
    )

    # 6. Optional: the trajectory as a pandas DataFrame
    try:
        traj_df = traj.to_dataframe()
    except ImportError:
        print("\n(install pandas to export trajectories as DataFrames)")
        return
    traj_df["decade_us"] = traj_df["time_us"].map(
        lambda t: 10.0 ** math.floor(math.log10(t) + 1e-9)
    )
    traj_df["is_hairpin"] = traj_df["structure"] == HAIRPIN
    summary_df = traj_df.groupby("decade_us").agg(
        snapshots=("structure", "size"),
        mean_dg=("energy_kcal_mol", "mean"),
        hairpin_fraction=("is_hairpin", "mean"),
    )
    print("\nTrajectory summary by time decade:")
    print(summary_df.round(2))


if __name__ == "__main__":
    main()
