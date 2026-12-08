"""Unit tests of the Python API, independent of the FORTRAN fixtures."""

from __future__ import annotations

import pytest

import cykfold
from cykfold import KFold, KfoldError
from cykfold.cli import main
from cykfold.formats import fortran_e, parse_start_file, trajectory_text
from cykfold.structure import (
    dot_bracket,
    pair_table,
    validate_sequence,
    validate_structure,
)

HAIRPIN = "GGACUUCGGUCC"
HAIRPIN_FOLD = "((((....))))"


# Sequence and structure helpers


def test_validate_sequence_accepts_dna_and_lower_case():
    assert validate_sequence("ACGUacgutT") == "ACGUacgutT"


@pytest.mark.parametrize("bad", ["", "ACGN", "AC GU"])
def test_validate_sequence_rejects_bad_input(bad):
    with pytest.raises(KfoldError):
        validate_sequence(bad)


def test_dot_bracket_round_trip():
    db = "((..((...))..)).."
    pairs = pair_table(db)
    assert pairs[1] == 15 and pairs[15] == 1
    assert dot_bracket(pairs) == db


@pytest.mark.parametrize("bad", ["(()", "())", ")("])
def test_unbalanced_structures_are_rejected(bad):
    with pytest.raises(KfoldError):
        pair_table(bad)


@pytest.mark.parametrize(
    ("sequence", "structure"),
    [
        ("GGGAAAAAA", "(((...)))"),
        ("GGAACC", "((..))"),
        ("GGAACC", "(...)"),
    ],
)
def test_validate_structure_rejects_bad_pairs(sequence, structure):
    with pytest.raises(KfoldError):
        validate_structure(sequence, structure)


def test_validate_structure_accepts_wobble_and_dna():
    assert validate_structure("GGGAAATTT", "(((...)))")[1] == 9
    assert validate_structure("GGGAAAUUU", "(((...)))")[3] == 7


# Energies


def test_structure_energy_of_open_chain_is_zero():
    assert cykfold.structure_energy(HAIRPIN, "." * 12) == 0.0


def test_structure_energy_of_hairpin_is_stable():
    assert cykfold.structure_energy(HAIRPIN, HAIRPIN_FOLD) < -3.0


def test_structure_energy_validates():
    with pytest.raises(KfoldError):
        cykfold.structure_energy(HAIRPIN, "((((...)))))")


# Random numbers and nucleation rates


def test_park_miller_check_value():
    # Park and Miller (1988): seed 1 gives 1043618065 after 10000 draws
    assert cykfold.random_stream(1, 10000)[-1][0] == 1043618065


def test_negative_seed_matches_kfold():
    assert cykfold.random_stream(-987654, 1)[0][0] == 580365562


def test_nucleation_table_shape():
    pnuc = cykfold.nucleation_table(30)
    assert len(pnuc) == 31
    assert pnuc[1:5] == [0.0] * 4
    assert all(p > 0 for p in pnuc[5:])


# Simulation


def test_unfolded_start():
    sim = KFold(HAIRPIN)
    assert sim.structure == "." * 12
    assert sim.energy == 0.0
    assert sim.total_rate > 0
    assert sim.time == 0.0 and sim.steps == 0


def test_step_advances_time_and_keeps_valid_structure():
    sim = KFold(HAIRPIN, seed=1)
    last = 0.0
    for _ in range(200):
        now = sim.step()
        assert now > last
        last = now
        validate_structure(HAIRPIN, sim.structure)
        assert sim.energy == cykfold.structure_energy(
            HAIRPIN, sim.structure
        )
    assert sim.steps == 200


def test_same_seed_same_trajectory():
    run_a = KFold(HAIRPIN, seed=9).run(50.0)
    run_b = KFold(HAIRPIN, seed=9).run(50.0)
    assert run_a == run_b
    assert len(run_a) > 0


def test_different_seed_different_trajectory():
    assert KFold(HAIRPIN, seed=9).run(5.0) != KFold(HAIRPIN, seed=10).run(
        5.0
    )


def test_output_schedule():
    traj = KFold(HAIRPIN, seed=3).run(1.0)
    expected = [0.01 * k for k in range(1, 10)]
    assert traj.times[:9] == pytest.approx(expected)
    assert traj.end_time >= 1.0


def test_restart_returns_to_start():
    sim = KFold(HAIRPIN, start=HAIRPIN_FOLD)
    for _ in range(20):
        sim.step()
    sim.restart()
    assert sim.structure == HAIRPIN_FOLD
    assert sim.time == 0.0 and sim.steps == 0


def test_hairpin_reaches_its_fold():
    fpts = KFold(HAIRPIN, seed=1234).first_passage_times(
        HAIRPIN_FOLD, 1.0e5, 5
    )
    assert len(fpts) == 5
    assert all(t is not None and t > 0 for t in fpts)


def test_run_stops_at_target():
    traj = KFold(HAIRPIN, seed=1234).run(1.0e5, stop=HAIRPIN_FOLD)
    assert traj.first_passage == traj.end_time


@pytest.mark.parametrize("seed", [2**31, -(2**31) - 1])
def test_seed_must_fit_32_bits(seed):
    with pytest.raises(KfoldError):
        KFold(HAIRPIN, seed=seed)


def test_bad_start_structure():
    with pytest.raises(KfoldError):
        KFold(HAIRPIN, start="((....))")


def test_dataframe_export():
    pd = pytest.importorskip("pandas")
    traj_df = KFold(HAIRPIN, seed=3).run(1.0).to_dataframe()
    assert isinstance(traj_df, pd.DataFrame)
    assert list(traj_df.columns) == [
        "time_us",
        "energy_kcal_mol",
        "structure",
    ]


# Formats and command line


def test_fortran_e_matches_gfortran():
    assert fortran_e(0.01) == "  0.10000000E-01"
    assert fortran_e(0.0) == "  0.00000000E+00"
    assert fortran_e(-0.50000036) == " -0.50000036E+00"
    assert fortran_e(1000.0) == "  0.10000000E+04"
    assert fortran_e(1.0e120) == "  0.10000000+121"


def test_parse_start_file_variants():
    assert parse_start_file("GGGAAACCC\n").start is None
    parsed = parse_start_file("GGGAAACCC\n(((...)))\n...\n")
    assert parsed.start == "(((...)))"
    assert parsed.stop == "........."
    with pytest.raises(KfoldError):
        parse_start_file("\n")


def test_long_records_wrap_at_10000():
    text = trajectory_text("A" * 10001, [0.01], [0.0], ["." * 10001])
    assert len(text.splitlines()) == 5


def test_cli_writes_kfold_files(tmp_path):
    seq_file = tmp_path / "hp.start"
    seq_file.write_text(f"{HAIRPIN}\n{'.' * 12}\n{HAIRPIN_FOLD}\n")
    traj_file = tmp_path / "hp.traj"
    log_file = tmp_path / "hp.log"
    args = [
        "-i",
        str(seq_file),
        "-o",
        str(traj_file),
        "-l",
        str(log_file),
        "-n",
        "3",
        "-t",
        "1000",
        "-s",
        "42",
    ]
    assert main(args) == 0
    expected = cykfold.run_kfold(
        cykfold.read_start_file(seq_file), 3, 1000.0, 42
    )
    assert traj_file.read_text() == expected.trajectory_text()
    assert len(log_file.read_text().splitlines()) == 3


def test_cli_reports_missing_file(tmp_path, capsys):
    assert main(["-i", str(tmp_path / "none.start")]) == 1
    assert "cykfold:" in capsys.readouterr().err
