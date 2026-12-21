"""
Tests for the OUTCAR parsing and serialisation part of vacancy_generator.ml_database
(outcar, cost, slurm, vasp_version, arrays).

The first sections are the tests of the copied modules, ported from
vasp_pipeline/tests (convergence_calcs, commit c595414) with only the import paths,
logger names and patch targets changed (core.x → vacancy_generator.ml_database.x) and helpers renamed where
two source files used the same name (outcar() → cost_outcar() / force_outcar(); the
vasp_version headers → VV_HEADER_*). Left out: everything that needs the
vasp_pipeline database or its stage packages (collect_result, record_vasp_version,
set_calc_cost, the job-template --no-requeue check).
  test_cost.py          parse_cores ... calculation_cost / cost_of_dir
  test_max_force.py     max_force_eV_per_A, free_atom_mask
  test_scf_check.py     last_scf_converged
  test_vasp_version.py  parse_vasp_version, read_vasp_version
  test_slurm.py         all of core.slurm (subprocess mocked; the soft-stop tests run
                        bash with a fake VASP, never sbatch)

The last sections are new: the real example OUTCAR (example_files/OUTCAR_example),
last_forces / last_stress_kB, the stress conversion, .npy and HDF5 blobs.
"""

import io
import logging
import subprocess
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from vacancy_generator.ml_database import slurm
from vacancy_generator.ml_database.arrays import (
    array_to_npy_bytes,
    hdf5_bytes_to_structure,
    npy_bytes_to_array,
    stress_kB_to_voigt_eV_per_A3,
    structure_to_hdf5_bytes,
)
from vacancy_generator.ml_database.cost import (
    CalcCost,
    LegCost,
    calculation_cost,
    cost_of_dir,
    outcar_legs,
    parse_cores,
    parse_wall_s,
    read_leg_cost,
)
from vacancy_generator.ml_database.outcar import (
    OutcarEnergies,
    free_atom_mask,
    last_forces,
    last_scf_converged,
    last_stress_kB,
    max_force_eV_per_A,
    parse_energies,
)
from vacancy_generator.ml_database.slurm import (
    SlurmError,
    cancel_job,
    job_status,
    mail_directives,
    softstop_seconds,
    submit_job,
    vasp_run_lines,
    verified_job_status,
    wall_time_seconds,
)
from vacancy_generator.ml_database.vasp_version import (
    parse_vasp_version,
    read_vasp_version,
)

# ══════════════════════════════════════════════════════════════════════════════
# Ported: vasp_pipeline/tests/test_cost.py
# ══════════════════════════════════════════════════════════════════════════════

# ── OUTCAR snippets ───────────────────────────────────────────────────────────

# Header lines as VASP writes them (first lines of the OUTCAR)
HEADER_VASP5 = (
    " vasp.5.4.4.18Apr17-6-g9f103f2a35 (build Jan 29 2020 12:00:00) complex\n"
    "  \n"
    " executed on             LinuxIFC date 2020.03.01  10:00:00\n"
    " running on   48 total cores\n"
    " distrk:  each k-point on   48 cores,    1 groups\n"
)

HEADER_VASP63_OMP = (
    " vasp.6.4.2 20Jul23 (build Nov 10 2023 12:00:00) complex\n"
    "  \n"
    " executed on             LinuxIFC date 2024.03.01  10:00:00\n"
    " running   24 mpi-ranks, with    2 threads/rank, on    1 nodes\n"
    " distrk:  each k-point on   24 cores,    1 groups\n"
)

HEADER_VASP63_MPI = (
    " vasp.6.4.2 20Jul23 (build Nov 10 2023 12:00:00) complex\n"
    "  \n"
    " executed on             LinuxIFC date 2024.03.01  10:00:00\n"
    " running   96 mpi-ranks, on    2 nodes\n"
    " distrk:  each k-point on   96 cores,    1 groups\n"
)


def timing_block(elapsed: float) -> str:
    """VASP 6 timing block written at a normal end (Elapsed time = wall time)."""
    return textwrap.dedent(f"""\
         General timing and accounting informations for this job:
         ========================================================

                          Total CPU time used (sec):     1234.567
                                    User time (sec):     1200.123
                                  System time (sec):       34.444
                                 Elapsed time (sec):     {elapsed:.3f}

                           Maximum memory used (kb):      812345.
                           Average memory used (kb):          N/A

                                  Minor page faults:        123456
                                  Major page faults:             0
                         Voluntary context switches:          4321
    """)


def cost_outcar(header: str = "", body: str = "", elapsed: float | None = None) -> str:
    """An OUTCAR: optional header, body, optional timing block (None: killed run)."""
    return header + body + (timing_block(elapsed) if elapsed is not None else "")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ── parse_cores ───────────────────────────────────────────────────────────────

class TestParseCores:
    def test_vasp5_total_cores(self):
        assert parse_cores(HEADER_VASP5) == 48

    def test_vasp63_ranks_times_threads(self):
        assert parse_cores(HEADER_VASP63_OMP) == 48

    def test_vasp63_without_threads_part(self):
        assert parse_cores(HEADER_VASP63_MPI) == 96

    def test_distrk_line_alone_is_not_a_core_count(self):
        assert parse_cores(" distrk:  each k-point on   48 cores,    1 groups\n") is None

    def test_no_header_returns_none(self):
        assert parse_cores("   NIONS =       7\n") is None
        assert parse_cores("") is None


# ── parse_wall_s ──────────────────────────────────────────────────────────────

class TestParseWallS:
    def test_elapsed_from_timing_block(self):
        assert parse_wall_s(timing_block(1300.25)) == pytest.approx(1300.25)

    def test_cpu_time_is_not_taken_as_wall_time(self):
        text = "                  Total CPU time used (sec):     1234.567\n"
        assert parse_wall_s(text) is None

    def test_integer_value(self):
        assert parse_wall_s("  Elapsed time (sec):     42\n") == pytest.approx(42.0)

    def test_last_occurrence_wins(self):
        text = timing_block(10.0) + timing_block(20.0)
        assert parse_wall_s(text) == pytest.approx(20.0)

    def test_no_timing_block_returns_none(self):
        assert parse_wall_s("  LOOP+:  cpu time   12.0: real time   12.1\n") is None


# ── read_leg_cost ─────────────────────────────────────────────────────────────

class TestReadLegCost:
    def test_small_outcar(self, tmp_path):
        path = _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, "body\n", 1300.25))
        assert read_leg_cost(path) == LegCost(cores=48, wall_s=pytest.approx(1300.25))

    def test_large_outcar_header_at_start_timing_at_end(self, tmp_path):
        filler = "      LOOP+:  cpu time   12.0: real time   12.1\n" * 2000   # ~100 kB
        text = cost_outcar(HEADER_VASP63_OMP, filler, 7200.5)
        assert len(text.encode()) > 32 * 1024
        path = _write(tmp_path / "OUTCAR", text)

        leg = read_leg_cost(path)
        assert leg.cores == 48
        assert leg.wall_s == pytest.approx(7200.5)

    def test_large_outcar_ignores_the_middle(self, tmp_path):
        """Only both ends are read: a timing block in the middle is not the final one."""
        filler = "x" * 40_000 + "\n"
        text = HEADER_VASP5 + filler + timing_block(1.0) + filler
        path = _write(tmp_path / "OUTCAR", text)
        assert read_leg_cost(path) == LegCost(cores=48, wall_s=None)

    def test_killed_run_has_no_wall_time(self, tmp_path):
        path = _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, "body\n"))
        assert read_leg_cost(path) == LegCost(cores=48, wall_s=None)

    def test_missing_file_raises_oserror(self, tmp_path):
        with pytest.raises(OSError):
            read_leg_cost(tmp_path / "OUTCAR")


# ── outcar_legs ───────────────────────────────────────────────────────────────

class TestOutcarLegs:
    def test_single_outcar(self, tmp_path):
        _write(tmp_path / "OUTCAR", "x")
        assert outcar_legs(tmp_path) == [tmp_path / "OUTCAR"]

    def test_restart_dirs_numeric_order_then_outcar(self, tmp_path):
        for n in (10, 2, 1):
            _write(tmp_path / f"restart_{n}" / "OUTCAR", "x")
        _write(tmp_path / "OUTCAR", "x")
        assert outcar_legs(tmp_path) == [
            tmp_path / "restart_1" / "OUTCAR",
            tmp_path / "restart_2" / "OUTCAR",
            tmp_path / "restart_10" / "OUTCAR",
            tmp_path / "OUTCAR",
        ]

    def test_non_matching_names_ignored(self, tmp_path):
        _write(tmp_path / "restart_1" / "OUTCAR", "x")
        _write(tmp_path / "restart_x" / "OUTCAR", "x")
        _write(tmp_path / "restart_2a" / "OUTCAR", "x")
        _write(tmp_path / "old_restart_3" / "OUTCAR", "x")
        _write(tmp_path / "restart_3", "a file, not a directory")
        assert outcar_legs(tmp_path) == [tmp_path / "restart_1" / "OUTCAR"]

    def test_restart_dir_without_outcar_skipped(self, tmp_path):
        (tmp_path / "restart_1").mkdir()                     # half-prepared archive
        _write(tmp_path / "restart_2" / "OUTCAR", "x")
        assert outcar_legs(tmp_path) == [tmp_path / "restart_2" / "OUTCAR"]

    def test_archives_only_no_current_outcar(self, tmp_path):
        _write(tmp_path / "restart_1" / "OUTCAR", "x")
        assert outcar_legs(tmp_path) == [tmp_path / "restart_1" / "OUTCAR"]

    def test_empty_or_missing_dir(self, tmp_path):
        assert outcar_legs(tmp_path) == []
        assert outcar_legs(tmp_path / "does_not_exist") == []


# ── calculation_cost / cost_of_dir ────────────────────────────────────────────

class TestCalculationCost:
    def test_single_leg(self, tmp_path):
        path = _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=1300.25))
        cost = calculation_cost([path])
        assert cost == CalcCost(cores=48, wall_s=pytest.approx(1300.25),
                                cpu_s=pytest.approx(1300.25 * 48))

    def test_legs_summed_cores_of_last_leg(self, tmp_path):
        _write(tmp_path / "restart_1" / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=100.0))
        _write(tmp_path / "restart_2" / "OUTCAR", cost_outcar(HEADER_VASP63_MPI, elapsed=200.0))
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP63_OMP, elapsed=50.0))
        cost = cost_of_dir(tmp_path)
        assert cost.cores == 48                               # 24 ranks × 2 threads
        assert cost.wall_s == pytest.approx(350.0)
        assert cost.cpu_s == pytest.approx(100 * 48 + 200 * 96 + 50 * 48)

    def test_restart_10_counted_once_in_order(self, tmp_path):
        for n in range(1, 11):
            _write(tmp_path / f"restart_{n}" / "OUTCAR",
                   cost_outcar(HEADER_VASP5, elapsed=float(n)))
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP63_MPI, elapsed=1.0))
        cost = cost_of_dir(tmp_path)
        assert cost.cores == 96                               # last leg = OUTCAR
        assert cost.wall_s == pytest.approx(sum(range(1, 11)) + 1.0)

    def test_killed_leg_left_out_of_sums(self, tmp_path, caplog):
        _write(tmp_path / "restart_1" / "OUTCAR", cost_outcar(HEADER_VASP5))   # killed
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=100.0))
        with caplog.at_level(logging.WARNING, logger="vacancy_generator.ml_database.cost"):
            cost = cost_of_dir(tmp_path)
        assert cost == CalcCost(cores=48, wall_s=pytest.approx(100.0),
                                cpu_s=pytest.approx(4800.0))
        assert "no timing block" in caplog.text
        assert "restart_1" in caplog.text

    def test_only_leg_killed_keeps_cores(self, tmp_path):
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, "body\n"))
        assert cost_of_dir(tmp_path) == CalcCost(cores=48, wall_s=None, cpu_s=None)

    def test_last_leg_killed_cores_still_from_last_leg(self, tmp_path):
        _write(tmp_path / "restart_1" / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=10.0))
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP63_MPI))            # killed
        cost = cost_of_dir(tmp_path)
        assert cost == CalcCost(cores=96, wall_s=pytest.approx(10.0),
                                cpu_s=pytest.approx(480.0))

    def test_missing_cores_in_timed_leg_gives_no_cpu(self, tmp_path, caplog):
        _write(tmp_path / "restart_1" / "OUTCAR", cost_outcar("", elapsed=10.0))  # no header
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=20.0))
        with caplog.at_level(logging.WARNING, logger="vacancy_generator.ml_database.cost"):
            cost = cost_of_dir(tmp_path)
        assert cost.cores == 48
        assert cost.wall_s == pytest.approx(30.0)
        assert cost.cpu_s is None
        assert "no core count" in caplog.text

    def test_missing_cores_in_killed_leg_does_not_matter(self, tmp_path):
        _write(tmp_path / "restart_1" / "OUTCAR", "truncated\n")          # nothing
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=20.0))
        assert cost_of_dir(tmp_path).cpu_s == pytest.approx(960.0)

    def test_timing_without_any_header(self, tmp_path):
        _write(tmp_path / "OUTCAR", cost_outcar("", elapsed=20.0))
        assert cost_of_dir(tmp_path) == CalcCost(cores=None, wall_s=pytest.approx(20.0),
                                                 cpu_s=None)

    def test_nothing_known_returns_none(self, tmp_path):
        _write(tmp_path / "OUTCAR", "   NIONS =       7\n")
        assert cost_of_dir(tmp_path) is None

    def test_no_outcars_returns_none(self, tmp_path):
        assert cost_of_dir(tmp_path) is None
        assert calculation_cost([]) is None

    def test_unreadable_path_logged_not_raised(self, tmp_path, caplog):
        missing = tmp_path / "gone" / "OUTCAR"
        a_dir = tmp_path / "OUTCAR_is_a_dir"
        a_dir.mkdir()
        with caplog.at_level(logging.WARNING, logger="vacancy_generator.ml_database.cost"):
            assert calculation_cost([missing, a_dir]) is None
        assert "cannot read" in caplog.text
        assert str(missing) in caplog.text

    def test_cost_of_dir_never_raises_oserror(self, tmp_path, caplog, monkeypatch):
        def boom(_calc_dir):
            raise PermissionError("Permission denied")
        monkeypatch.setattr("vacancy_generator.ml_database.cost.outcar_legs", boom)
        with caplog.at_level(logging.WARNING, logger="vacancy_generator.ml_database.cost"):
            assert cost_of_dir(tmp_path) is None
        assert "could not be determined" in caplog.text

    def test_cost_of_dir_never_raises_other_errors(self, tmp_path, monkeypatch):
        _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=1.0))
        def boom(_path):
            raise ValueError("unexpected")
        monkeypatch.setattr("vacancy_generator.ml_database.cost.read_leg_cost", boom)
        assert cost_of_dir(tmp_path) is None

    def test_unreadable_leg_skipped_others_counted(self, tmp_path, caplog):
        good = _write(tmp_path / "OUTCAR", cost_outcar(HEADER_VASP5, elapsed=10.0))
        with caplog.at_level(logging.WARNING, logger="vacancy_generator.ml_database.cost"):
            cost = calculation_cost([tmp_path / "missing" / "OUTCAR", good])
        assert cost == CalcCost(cores=48, wall_s=pytest.approx(10.0),
                                cpu_s=pytest.approx(480.0))
        assert "cannot read" in caplog.text


# ══════════════════════════════════════════════════════════════════════════════
# Ported: vasp_pipeline/tests/test_max_force.py
# ══════════════════════════════════════════════════════════════════════════════

HEADER_6 = " vasp.6.4.2 20Jul23 (build Nov 09 2023 13:56:57) complex"
HEADER_5 = (" vasp.5.4.4.18Apr17-6-g9f103f2a35 (build Mar 13 2019 13:44:24) complex"
            "          parallel")
_DASH = " " + "-" * 83


# ── Fake OUTCAR pieces ────────────────────────────────────────────────────────

def force_table(forces: list[tuple[float, float, float]]) -> str:
    """A TOTAL-FORCE table as VASP 5 and 6 print it after every ionic step."""
    rows = [f"  {i:11.5f}  {i:11.5f}  {i:11.5f}    {fx:12.6f}  {fy:12.6f}  {fz:12.6f}"
            for i, (fx, fy, fz) in enumerate(forces)]
    return "\n".join(
        [" POSITION                                       TOTAL-FORCE (eV/Angst)", _DASH,
         *rows, _DASH,
         "    total drift:                                0.000000      0.000000"
         "      0.000000"]) + "\n"


def forces_line(fmax: float, rms: float) -> str:
    """VASP 6 summary line after the table."""
    return f"  FORCES: max atom, RMS  {fmax:11.6f}  {rms:11.6f}\n"


def force_outcar(steps: list[list[tuple[float, float, float]]], *, vasp6: bool) -> str:
    """One block per ionic step: SCF, energies, force table (+ FORCES: for VASP 6)."""
    text = (HEADER_6 if vasp6 else HEADER_5) + "\n"
    text += f"   number of dos      NEDOS =    301   number of ions     NIONS =  {len(steps[0])}\n"
    for i, forces in enumerate(steps, 1):
        text += f" ----------------- Iteration      {i}(   1)  --------------\n"
        text += " ------------------------ aborting loop because EDIFF is reached ---\n"
        text += force_table(forces)
        if vasp6:
            norms = [(x * x + y * y + z * z) ** 0.5 for x, y, z in forces]
            text += forces_line(max(norms), sum(norms) / len(norms))
        text += "  free  energy   TOTEN  =       -20.01000000 eV\n"
        text += ("  energy  without entropy=      -19.99000000  energy(sigma->0) ="
                 "      -20.00000000\n")
        text += "     LOOP+:  cpu time     10.0: real time     10.0\n"
    return text


STEP_1 = [(0.5, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, -0.1)]
STEP_2 = [(0.03, 0.04, 0.0), (0.0, -0.01, 0.0), (0.0, 0.0, 0.02)]   # max |F| = 0.05


def selective_poscar(path: Path, flags: list[str], *, species_line: bool = True) -> Path:
    """POSCAR of len(flags) Ni atoms with selective dynamics flags ('T T T' / 'F F F')."""
    lines = ["slab", "1.0", "4.0 0.0 0.0", "0.0 4.0 0.0", "0.0 0.0 20.0"]
    if species_line:
        lines.append("Ni")
    lines += [str(len(flags)), "Selective dynamics", "Direct"]
    lines += [f"0.0 0.0 {0.1 * i:.3f} {f}" for i, f in enumerate(flags)]
    path.write_text("\n".join(lines) + "\n")
    return path


# ── Helper ────────────────────────────────────────────────────────────────────

class TestMaxForce:
    @pytest.mark.parametrize("vasp6", [False, True])
    def test_last_table_is_used(self, vasp6):
        text = force_outcar([STEP_1, STEP_2], vasp6=vasp6)
        assert max_force_eV_per_A(text) == pytest.approx(0.05)

    def test_vasp5_has_no_forces_line(self):
        text = force_outcar([STEP_2], vasp6=False)
        assert "FORCES:" not in text
        assert max_force_eV_per_A(text) == pytest.approx(0.05)

    def test_vasp6_forces_line_fallback_without_table(self):
        text = HEADER_6 + "\n" + forces_line(0.123, 0.05)
        assert max_force_eV_per_A(text) == pytest.approx(0.123)

    def test_no_force_output(self):
        assert max_force_eV_per_A(HEADER_5 + "\n") is None
        # The synthetic format of the old regex is not VASP output
        assert max_force_eV_per_A("  RMS 0.05 max 0.10\n") is None

    def test_mask_leaves_out_fixed_atoms(self):
        text = force_outcar([STEP_1], vasp6=True)
        assert max_force_eV_per_A(text, [False, True, True]) == pytest.approx(0.2)
        assert max_force_eV_per_A(text, [False, False, False]) is None

    def test_mask_of_other_length_is_ignored(self):
        text = force_outcar([STEP_1], vasp6=False)
        assert max_force_eV_per_A(text, [False, True]) == pytest.approx(0.5)


class TestFreeAtomMask:
    def test_vasp5_poscar(self, tmp_path):
        path = selective_poscar(tmp_path / "POSCAR", ["F F F", "T T T", "F F T"])
        assert free_atom_mask(path) == [False, True, True]

    def test_vasp4_poscar_without_species_line(self, tmp_path):
        path = selective_poscar(tmp_path / "POSCAR", ["T T T", "F F F"],
                                species_line=False)
        assert free_atom_mask(path) == [True, False]

    def test_without_selective_dynamics(self, tmp_path):
        path = tmp_path / "POSCAR"
        path.write_text("bulk\n1.0\n4 0 0\n0 4 0\n0 0 4\nNi\n1\nDirect\n0 0 0\n")
        assert free_atom_mask(path) is None

    def test_missing_file(self, tmp_path):
        assert free_atom_mask(tmp_path / "POSCAR") is None


# ══════════════════════════════════════════════════════════════════════════════
# Ported: vasp_pipeline/tests/test_scf_check.py (HEADER_* as above)
# ══════════════════════════════════════════════════════════════════════════════

_EDIFF_OK = " ------------------------ aborting loop because EDIFF is reached ----------"
_EDIFF_NOT = (" ------------------------ aborting loop EDIFF was not reached "
              "(unconverged)  ----------")
_ACCURACY = " reached required accuracy - stopping structural energy minimisation"
_CLEAN_END = ["     General timing and accounting informations for this job:",
              "     ========================================================",
              "                       Total CPU time used (sec):      240.522"]


# ── Fake OUTCARs ──────────────────────────────────────────────────────────────

def outcar_text(steps: list[str], *, header: str = HEADER_6, nions: int = 14,
                energy: float = -78.0, ionic_ok: bool = False,
                killed: bool = False) -> str:
    """
    An OUTCAR with one block per ionic step. steps: per step 'ok' (EDIFF reached),
    'nelm5' (NELM hit, VASP 5: no line) or 'nelm6' (NELM hit, VASP 6 line). killed:
    the run dies during the SCF of one more step (no EDIFF line, no LOOP+, no end).
    """
    lines = [header, " running on   48 total cores",
             f"   number of dos      NEDOS =    301   number of ions     NIONS = {nions:5d}"]
    for i, step in enumerate(steps, 1):
        e = energy - 0.01 * i
        for j in (1, 2, 3):
            lines.append(f" ----------------- Iteration {i:6d}({j:4d})  --------------")
            lines.append(f"  free energy    TOTEN  =       {e + 0.1 / j:.8f} eV")
        if step == "ok":
            lines.append(_EDIFF_OK)
        elif step == "nelm6":
            lines.append(_EDIFF_NOT)
        lines += ["  external pressure =       1.50 kB  Pullay stress =  0.00 kB",
                  "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
                  f"  free  energy   TOTEN  =      {e - 0.002:.8f} eV",
                  f"  energy  without entropy=     {e + 0.002:.8f}  energy(sigma->0) ="
                  f"     {e:.8f}",
                  "     LOOP+:  cpu time     10.0: real time     10.0"]
    if killed:
        i = len(steps) + 1
        for j in (1, 2):
            lines.append(f" ----------------- Iteration {i:6d}({j:4d})  --------------")
            lines.append(f"  free energy    TOTEN  =       {energy - 1.0:.8f} eV")
        return "\n".join(lines) + "\n"
    if ionic_ok:
        lines.append(_ACCURACY)
    lines += _CLEAN_END
    return "\n".join(lines) + "\n"


# (a) - (e) as OUTCAR text and the expected SCF state of the last ionic step
CASES = {
    "a_all_converged":      (outcar_text(["ok", "ok", "ok"]), True),
    "b_last_nelm_vasp5":    (outcar_text(["ok", "ok", "nelm5"], header=HEADER_5), False),
    "c_killed_mid_scf":     (outcar_text(["ok", "ok"], killed=True), False),
    "d_vasp6_not_reached":  (outcar_text(["ok", "ok", "nelm6"]), False),
    "e_static_single_step": (outcar_text(["ok"]), True),
}


# ── Helper itself ─────────────────────────────────────────────────────────────

class TestLastScfConverged:
    @pytest.mark.parametrize("name", CASES)
    def test_cases(self, name):
        text, expected = CASES[name]
        assert last_scf_converged(text) is expected

    def test_earlier_nelm_but_last_converged(self):
        """Only the last ionic step counts: an earlier NELM hit does not matter."""
        assert last_scf_converged(outcar_text(["nelm6", "nelm5", "ok"])) is True

    def test_vasp5_old_outcar_all_converged(self):
        assert last_scf_converged(outcar_text(["ok", "ok"], header=HEADER_5)) is True

    def test_vasp5_static_unconverged(self):
        assert last_scf_converged(outcar_text(["nelm5"], header=HEADER_5)) is False


# ══════════════════════════════════════════════════════════════════════════════
# Ported: vasp_pipeline/tests/test_vasp_version.py
# ══════════════════════════════════════════════════════════════════════════════

VV_HEADER_6 = " vasp.6.4.2 20Jul23 (build Nov 09 2023 13:56:57) complex                          "
VV_HEADER_5 = (" vasp.5.4.4.18Apr17-6-g9f103f2a35 (build Mar 13 2019 13:44:24) complex"
            "          parallel")
VV_HEADER_GAM = " vasp.6.3.0 20Jan22 (build Feb 02 2022 10:00:00) gamma-only"

OUTCAR_BODY = (
    " executed on             LinuxIFC date 2026.11.15  10:00:00\n"
    " running on   48 total cores\n"
    "   NIONS =       7\n"
    "      free energy    TOTEN  =      -123.300000 eV\n"
    "  energy  without entropy=     -123.613578  energy(sigma->0) =     -123.456789\n"
    "   aborting loop because EDIFF is reached\n"
)


def _outcar(tmp_path, header=VV_HEADER_6, name="OUTCAR"):
    path = tmp_path / name
    path.write_text((header + "\n" if header else "") + OUTCAR_BODY)
    return path


# ── Parsing ───────────────────────────────────────────────────────────────────

class TestParseVaspVersion:
    @pytest.mark.parametrize("header, version", [
        (VV_HEADER_6, "6.4.2"),
        (VV_HEADER_5, "5.4.4"),
        (VV_HEADER_GAM, "6.3.0"),
    ])
    def test_versions(self, header, version):
        parsed = parse_vasp_version(header + "\n" + OUTCAR_BODY)
        assert parsed.version == version
        assert parsed.header == header.strip()

    def test_variant_kept_in_header(self):
        assert "gamma-only" in parse_vasp_version(VV_HEADER_GAM).header

    def test_missing_header(self):
        assert parse_vasp_version(OUTCAR_BODY) is None

    def test_only_line_start_matches(self):
        assert parse_vasp_version(" running vasp.6.4.2 somewhere\n") is None

    def test_read_only_file_start(self, tmp_path):
        path = tmp_path / "OUTCAR"
        path.write_text(VV_HEADER_6 + "\n" + "x" * 100_000 + "\n" + VV_HEADER_5 + "\n")
        assert read_vasp_version(path).version == "6.4.2"

    def test_header_far_down_not_found(self, tmp_path):
        path = tmp_path / "OUTCAR"
        path.write_text("x" * 100_000 + "\n" + VV_HEADER_6 + "\n")
        assert read_vasp_version(path) is None


# ══════════════════════════════════════════════════════════════════════════════
# Ported: vasp_pipeline/tests/test_slurm.py
# ══════════════════════════════════════════════════════════════════════════════

# ── Helpers ───────────────────────────────────────────────────────────────────

def _proc(stdout="", stderr="", returncode=0):
    m = MagicMock()
    m.stdout = stdout
    m.stderr = stderr
    m.returncode = returncode
    return m


def _squeue_empty():
    """Simulates a job no longer visible in squeue."""
    return _proc(stdout="", returncode=0)


def _sacct(state: str):
    """Simulates sacct returning a given State value."""
    return _proc(stdout=f"{state}\n", returncode=0)


def _both(squeue_proc, sacct_proc):
    """Return side_effect list: first call is squeue, second is sacct."""
    return [squeue_proc, sacct_proc]


# ── Submit ────────────────────────────────────────────────────────────────────

class TestSubmitJob:
    def test_returns_job_id(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("12345\n")) as mock:
            jid = submit_job(script)

        assert jid == 12345
        cmd = mock.call_args[0][0]
        assert "sbatch" in cmd
        assert "--parsable" in cmd
        assert str(script) in cmd

    def test_strips_cluster_name_from_parsable_output(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("99999;justus2\n")):
            jid = submit_job(script)

        assert jid == 99999

    def test_single_dependency(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("55555\n")) as mock:
            submit_job(script, dependency_job_ids=[12345])

        cmd = mock.call_args[0][0]
        assert "--dependency=afterok:12345" in cmd

    def test_multiple_dependencies(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("55555\n")) as mock:
            submit_job(script, dependency_job_ids=[111, 222, 333])

        cmd = mock.call_args[0][0]
        assert "--dependency=afterok:111:222:333" in cmd

    def test_afterany_dependency_type(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("1\n")) as mock:
            submit_job(script, dependency_job_ids=[42], dependency_type="afterany")

        cmd = mock.call_args[0][0]
        assert "--dependency=afterany:42" in cmd

    def test_no_dependency_flag_when_none(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("1\n")) as mock:
            submit_job(script, dependency_job_ids=None)

        cmd = mock.call_args[0][0]
        assert not any(arg.startswith("--dependency") for arg in cmd)
        assert "--kill-on-invalid-dep=yes" not in cmd

    def test_dependency_adds_kill_on_invalid_dep(self, tmp_path):
        """Failed parent must cancel the child, not leave it DependencyNeverSatisfied."""
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("1\n")) as mock:
            submit_job(script, dependency_job_ids=[42])

        cmd = mock.call_args[0][0]
        assert "--kill-on-invalid-dep=yes" in cmd
        assert cmd[-1] == str(script)

    def test_missing_script_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            submit_job(tmp_path / "nonexistent.job")

    def test_sbatch_nonzero_raises_slurm_error(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   return_value=_proc(stderr="error: invalid partition specified", returncode=1)):
            with pytest.raises(SlurmError, match="sbatch failed"):
                submit_job(script)

    def test_sbatch_not_installed_raises_slurm_error(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=FileNotFoundError("No such file or directory: 'sbatch'")):
            with pytest.raises(SlurmError, match="Command not found"):
                submit_job(script)

    def test_unparseable_output_raises_slurm_error(self, tmp_path):
        script = tmp_path / "vasp.job"
        script.write_text("#!/bin/bash\n")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("not_a_number\n")):
            with pytest.raises(SlurmError):
                submit_job(script)


# ── Status — active jobs (squeue) ─────────────────────────────────────────────

class TestJobStatusActive:
    def test_pending(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("PD\n")):
            assert job_status(1) == "pending"

    def test_running(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("R\n")):
            assert job_status(1) == "running"

    def test_completing(self):
        """CG (completing) counts as running — VASP is still writing output."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("CG\n")):
            assert job_status(1) == "running"


class TestJobStatusSqueueTerminalCodes:
    """Terminal codes appearing in squeue must NOT be reported as 'running'."""

    def test_completed_code_cd(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("CD\n")):
            assert job_status(1) == "completed"

    def test_cancelled_code_ca(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("CA\n")):
            assert job_status(1) == "cancelled"

    def test_failed_code_f(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("F\n")):
            assert job_status(1) == "failed"

    def test_timeout_code_to(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("TO\n")):
            assert job_status(1) == "failed"

    def test_oom_code(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("OOM\n")):
            assert job_status(1) == "failed"

    def test_node_fail_code_nf(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("NF\n")):
            assert job_status(1) == "failed"

    def test_unknown_code_returns_unknown_not_running(self):
        """Unrecognised squeue codes must not silently map to 'running'."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("XY\n")):
            assert job_status(1) == "unknown"


# ── Status — finished jobs (sacct fallback) ───────────────────────────────────

class TestJobStatusFinished:
    def test_completed(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("COMPLETED"))):
            assert job_status(1) == "completed"

    def test_failed(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("FAILED"))):
            assert job_status(1) == "failed"

    def test_timeout_maps_to_failed(self):
        """Wall-time limit exceeded is a VASP/setup problem, not a cancellation."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("TIMEOUT"))):
            assert job_status(1) == "failed"

    def test_node_failure_maps_to_failed(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("NODE_FAIL"))):
            assert job_status(1) == "failed"

    def test_out_of_memory_maps_to_failed(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("OUT_OF_MEMORY"))):
            assert job_status(1) == "failed"

    def test_preempted_maps_to_failed(self):
        """Preempted jobs lost their result and need resubmission — treated as failed."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("PREEMPTED"))):
            assert job_status(1) == "failed"

    def test_cancelled_by_user_maps_to_cancelled(self):
        """User ran scancel — distinct from VASP crash so orchestrator knows not to retry."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("CANCELLED"))):
            assert job_status(1) == "cancelled"

    def test_cancelled_by_dependency_maps_to_cancelled(self):
        """
        SLURM reports 'CANCELLED by 0' when DependencyNeverSatisfied.
        The job itself didn't fail — it was killed because a parent job failed.
        Mapping to 'cancelled' lets the orchestrator identify knock-on victims.
        """
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _sacct("CANCELLED by 0"))):
            assert job_status(1) == "cancelled"

    def test_job_not_yet_in_sacct_returns_unknown(self):
        """
        SLURM's accounting DB has a short propagation delay after job submission.
        'unknown' is transient — the orchestrator should retry after a few seconds.
        """
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(_squeue_empty(), _proc(stdout="", returncode=0))):
            assert job_status(1) == "unknown"

    def test_sacct_command_fails_returns_unknown(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(
                       _squeue_empty(),
                       _proc(stdout="", stderr="sacct: error", returncode=1),
                   )):
            assert job_status(1) == "unknown"


# ── Dependency chain scenario ─────────────────────────────────────────────────

class TestDependencyChainFailure:
    def test_parent_failed_child_cancelled(self):
        """
        Full SLURM dependency chain scenario:
          1. Parent VASP job (e.g. ENCUT=400) crashes with OOM.
          2. Child post-processing job (--dependency=afterok:parent) is
             automatically cancelled by SLURM with DependencyNeverSatisfied.

        The pipeline must record these as different statuses:
          parent → 'failed'    (root cause: OOM, debug VASP setup)
          child  → 'cancelled' (knock-on: resubmit once parent is fixed)
        """
        parent_id = 10001
        child_id = 10002

        def _sacct_router(cmd, **kwargs):
            job_id = int(cmd[cmd.index("-j") + 1])
            if job_id == parent_id:
                return _sacct("OUT_OF_MEMORY")
            if job_id == child_id:
                return _sacct("CANCELLED by 0")
            return _proc(stdout="", returncode=1)

        def _squeue_router(cmd, **kwargs):
            return _squeue_empty()

        def _side_effect(cmd, **kwargs):
            if "squeue" in cmd:
                return _squeue_router(cmd, **kwargs)
            return _sacct_router(cmd, **kwargs)

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", side_effect=_side_effect):
            assert job_status(parent_id) == "failed"
            assert job_status(child_id) == "cancelled"

    def test_all_chain_jobs_succeed(self):
        """Happy path: parent completes, child completes."""
        def _side_effect(cmd, **kwargs):
            if "squeue" in cmd:
                return _squeue_empty()
            return _sacct("COMPLETED")

        with patch("vacancy_generator.ml_database.slurm.subprocess.run", side_effect=_side_effect):
            assert job_status(1) == "completed"
            assert job_status(2) == "completed"


# ── Cancel ────────────────────────────────────────────────────────────────────

class TestCancelJob:
    def test_cancel_success(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc()) as mock:
            cancel_job(12345)

        cmd = mock.call_args[0][0]
        assert "scancel" in cmd
        assert "12345" in cmd

    def test_cancel_already_finished_is_noop(self):
        """scancel on a completed job returns 'Invalid job id' — should not raise."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   return_value=_proc(
                       stderr="scancel: error: Kill job error on job id 9999: Invalid job id",
                       returncode=1,
                   )):
            cancel_job(9999)  # must not raise

    def test_cancel_unexpected_error_raises(self):
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   return_value=_proc(
                       stderr="scancel: fatal: network connection failure",
                       returncode=1,
                   )):
            with pytest.raises(SlurmError, match="scancel failed"):
                cancel_job(12345)


# ── Live jobs seen only by sacct (squeue failed or missed them) ───────────────

class TestSacctLiveStates:
    @pytest.mark.parametrize("state, expected", [
        ("RUNNING", "running"),
        ("PENDING", "pending"),
        ("REQUEUED", "pending"),
        ("SUSPENDED", "running"),
        ("COMPLETING", "running"),
    ])
    def test_live_state_while_squeue_times_out(self, state, expected):
        squeue_down = _proc(stderr="slurm_load_jobs error: Socket timed out", returncode=1)
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(squeue_down, _sacct(state))):
            assert job_status(1) == expected

    @pytest.mark.parametrize("squeue", [
        _squeue_empty(),
        _proc(stderr="slurm_load_jobs error: Invalid job id specified", returncode=1),
    ])
    def test_stale_live_record_is_unknown(self, squeue):
        """squeue answered without the job: a RUNNING sacct record is stale."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run",
                   side_effect=_both(squeue, _sacct("RUNNING"))):
            assert job_status(1) == "unknown"

    def test_special_exit_is_pending(self):
        """SE = requeued and held: still in the queue, must not be re-submitted."""
        with patch("vacancy_generator.ml_database.slurm.subprocess.run", return_value=_proc("SE\n")):
            assert job_status(1) == "pending"


class TestVerifiedJobStatus:
    def test_known_state_returned_at_once(self):
        with patch("vacancy_generator.ml_database.slurm.job_status", return_value="running") as js, \
             patch("vacancy_generator.ml_database.slurm.time.sleep") as sleep:
            assert verified_job_status(7, calc_id=3) == "running"
        assert js.call_count == 1
        sleep.assert_not_called()

    def test_retries_while_unknown(self):
        with patch("vacancy_generator.ml_database.slurm.job_status", side_effect=["unknown", "pending"]), \
             patch("vacancy_generator.ml_database.slurm.time.sleep") as sleep:
            assert verified_job_status(7, calc_id=3) == "pending"
        sleep.assert_called_once_with(slurm._STATUS_RETRY_S)

    def test_raises_when_state_stays_unknown(self):
        with patch("vacancy_generator.ml_database.slurm.job_status", return_value="unknown") as js, \
             patch("vacancy_generator.ml_database.slurm.time.sleep"):
            with pytest.raises(SlurmError, match=r"job 7 \(calculation 3\)") as exc:
                verified_job_status(7, calc_id=3)
        assert js.call_count == slurm._STATUS_ATTEMPTS
        # tells the user how to release a job that is gone for good
        assert "DFTCalculationId = 3" in str(exc.value)


class TestMailDirectives:
    def test_empty_email_writes_nothing(self):
        assert mail_directives("", "END,FAIL") == ""

    def test_email_writes_both_lines(self):
        assert mail_directives("me@example.org", "FAIL") == (
            "#SBATCH --mail-type=FAIL\n#SBATCH --mail-user=me@example.org"
        )


# ── Wall time and soft stop ───────────────────────────────────────────────────

class TestWallTimeSeconds:
    @pytest.mark.parametrize("text, seconds", [
        ("30", 1800),
        ("30:15", 1815),
        ("24:00:00", 86400),
        ("04:30:00", 16200),
        ("1-00:00:00", 86400),
        ("2-12", 216000),
        ("1-02:30", 95400),
    ])
    def test_slurm_formats(self, text, seconds):
        assert wall_time_seconds(text) == seconds

    @pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "00:00:00", "-1:00:00"])
    def test_invalid_rejected(self, text):
        with pytest.raises(ValueError):
            wall_time_seconds(text)


class TestVaspRunLines:
    def test_no_soft_stop(self):
        lines = vasp_run_lines("vasp", "04:00:00", 0)
        assert lines == "vasp > vasp.log 2>&1\nVASP_EXIT=$?"

    def test_soft_stop_at_fraction_of_wall_time(self):
        lines = vasp_run_lines("vasp", "24:00:00", 0.9)
        assert "softstop_delay=$(( 77760 - SECONDS ))" in lines
        assert 'echo "LSTOP = .TRUE." > STOPCAR' in lines
        assert "rm -f STOPCAR" in lines
        # VASP_EXIT is taken from VASP, before the timer is killed
        assert lines.index("VASP_EXIT=$?") < lines.index("kill $softstop_pid")

    @pytest.mark.parametrize("time_limit, fraction, margin, stop_at", [
        ("24:00:00", 0.9, "04:00:00", 77760),               # 2.4 h < 4 h: the fraction
        ("10-00:00:00", 0.9, "04:00:00", 236 * 3600),       # 1 day capped to 4 h
        ("10-00:00:00", 0.9, "1-00:00:00", 216 * 3600),
        ("10-00:00:00", 0.99, "04:00:00", int(237.6 * 3600)),
        ("10-00:00:00", 0.9, None, 216 * 3600),
        ("02:00:00", 0.9, "04:00:00", 6480),                # margin longer than the job
    ])
    def test_soft_stop_margin(self, time_limit, fraction, margin, stop_at):
        assert softstop_seconds(time_limit, fraction, margin) == stop_at
        lines = vasp_run_lines("vasp", time_limit, fraction, margin)
        assert f"softstop_delay=$(( {stop_at} - SECONDS ))" in lines

    @pytest.mark.parametrize("time_limit, logged", [("10-00:00:00", True),
                                                    ("24:00:00", False)])
    def test_capped_margin_is_logged(self, caplog, time_limit, logged):
        with caplog.at_level("INFO", logger="vacancy_generator.ml_database.slurm"):
            vasp_run_lines("vasp", time_limit, 0.9, "04:00:00")
        assert ("softstop_max_margin" in caplog.text) is logged

    def test_margin_does_not_switch_the_soft_stop_on(self):
        assert "STOPCAR" not in vasp_run_lines("vasp", "10-00:00:00", 0, "04:00:00")

    def _run(self, tmp_path, fraction, time_limit, vasp_seconds):
        """Run the block with a fake VASP that stops early when STOPCAR appears."""
        fake = tmp_path / "fake_vasp"
        fake.write_text(
            "#!/bin/bash\n"
            f"for i in $(seq {vasp_seconds * 10}); do\n"
            "  [ -f STOPCAR ] && { echo stopped; exit 0; }\n"
            "  sleep 0.1\n"
            "done\necho finished\n"
        )
        fake.chmod(0o755)
        script = vasp_run_lines(str(fake), time_limit, fraction) + "\necho exit=$VASP_EXIT\n"
        result = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True,
                                text=True, timeout=30)
        return result, (tmp_path / "vasp.log").read_text()

    def test_stopcar_written_when_vasp_runs_long(self, tmp_path):
        # 0.05 × 60 s = 3 s soft stop; fake VASP would run 20 s
        result, log = self._run(tmp_path, 0.05, "01:00", vasp_seconds=20)
        assert log.strip() == "stopped"
        assert "exit=0" in result.stdout
        assert "Soft stop: STOPCAR written" in result.stdout
        assert "LSTOP = .TRUE." in (tmp_path / "STOPCAR").read_text()

    def test_no_stopcar_when_vasp_finishes_in_time(self, tmp_path):
        (tmp_path / "STOPCAR").write_text("stale\n")   # left over from an earlier run
        # soft stop at 0.5 × 60 s = 30 s; fake VASP needs 1 s
        result, log = self._run(tmp_path, 0.5, "01:00", vasp_seconds=1)
        assert log.strip() == "finished"
        assert not (tmp_path / "STOPCAR").exists()
        # The killed timer leaves no "Terminated  sleep $softstop_delay" in the job log
        assert "Terminated" not in result.stderr + result.stdout
        assert result.stderr == ""

    def test_timer_reaped_quietly(self):
        lines = vasp_run_lines("vasp", "24:00:00", 0.9)
        assert ") 2>/dev/null &" in lines
        assert lines.splitlines()[-1] == "wait $softstop_pid 2>/dev/null || true"


# ══════════════════════════════════════════════════════════════════════════════
# New tests: the real example OUTCAR (VASP 6.6.1, Ni12Se8 slab, 20 atoms, NSW = 0)
# ══════════════════════════════════════════════════════════════════════════════

EXAMPLE_OUTCAR = Path(__file__).resolve().parent.parent / "example_files" / "OUTCAR_example"

# Last "in kB" line of the example (line ~25604), VASP order XX YY ZZ XY YZ ZX
EXAMPLE_KB = (-15.97488, -16.36165, -6.35581, 4.14452, 0.80305, -2.47689)


@pytest.fixture(scope="module")
def example_text() -> str:
    if not EXAMPLE_OUTCAR.is_file():
        pytest.skip(f"{EXAMPLE_OUTCAR} not present")
    return EXAMPLE_OUTCAR.read_text()


class TestExampleOutcar:
    def test_energies(self, example_text):
        energies = parse_energies(example_text)
        assert energies == OutcarEnergies(
            free_energy_eV=pytest.approx(-95.68912895, abs=1e-8),
            energy_without_entropy_eV=pytest.approx(-95.69163413, abs=1e-8),
            energy_sigma0_eV=pytest.approx(-95.68996401, abs=1e-8),
        )

    def test_scf_converged(self, example_text):
        assert last_scf_converged(example_text) is True

    def test_forces_shape_dtype_and_rows(self, example_text):
        forces = last_forces(example_text)
        assert forces.shape == (20, 3)
        assert forces.dtype == np.float64
        np.testing.assert_array_equal(forces[0], [-0.483095, -0.474953, 0.625615])
        np.testing.assert_array_equal(forces[-1], [-0.110615, -0.064308, 1.179049])

    def test_max_force_is_max_norm_of_last_forces(self, example_text):
        forces = last_forces(example_text)
        expected = float(np.linalg.norm(forces, axis=1).max())
        assert max_force_eV_per_A(example_text) == pytest.approx(expected, rel=1e-12)
        # atom 20: sqrt(0.110615² + 0.064308² + 1.179049²)
        assert expected == pytest.approx(1.185971, abs=1e-6)

    def test_stress_kB_raw(self, example_text):
        assert last_stress_kB(example_text) == EXAMPLE_KB

    def test_stress_conversion_by_hand(self, example_text):
        voigt = stress_kB_to_voigt_eV_per_A3(last_stress_kB(example_text))
        # -kB * 0.1 / 160.21766208, Voigt xx yy zz yz xz xy
        hand = np.array([15.97488, 16.36165, 6.35581, -0.80305, 2.47689, -4.14452])
        hand = hand * 0.1 / 160.21766208
        np.testing.assert_allclose(voigt, hand, rtol=1e-12, atol=0)
        # magnitude: 15.97488 kB = 1.597488 GPa ≈ 0.00997 eV/Å³
        assert voigt[0] == pytest.approx(0.0099707, abs=1e-7)
        assert voigt.shape == (6,)
        assert voigt.dtype == np.float64

    def test_stress_and_forces_match_ase(self, example_text):
        """Cross-check against ASE's own OUTCAR reader (what MACE data loaders use)."""
        ase_io = pytest.importorskip("ase.io")
        atoms = ase_io.read(EXAMPLE_OUTCAR, format="vasp-out")
        np.testing.assert_allclose(
            stress_kB_to_voigt_eV_per_A3(last_stress_kB(example_text)),
            atoms.get_stress(voigt=True), rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(last_forces(example_text), atoms.get_forces())

    def test_cost(self, example_text):
        # header: " running   48 mpi-ranks, on    1 nodes" (no threads/rank part);
        # timing block: " Elapsed time (sec):    20321.731"
        assert read_leg_cost(EXAMPLE_OUTCAR) == LegCost(cores=48, wall_s=20321.731)
        assert calculation_cost([EXAMPLE_OUTCAR]) == CalcCost(
            cores=48, wall_s=pytest.approx(20321.731),
            cpu_s=pytest.approx(20321.731 * 48))

    def test_cost_of_dir_with_example(self, tmp_path):
        if not EXAMPLE_OUTCAR.is_file():
            pytest.skip(f"{EXAMPLE_OUTCAR} not present")
        (tmp_path / "OUTCAR").symlink_to(EXAMPLE_OUTCAR)
        assert cost_of_dir(tmp_path).cores == 48

    def test_vasp_version(self, example_text):
        version = read_vasp_version(EXAMPLE_OUTCAR)
        assert version.version == "6.6.1"
        assert version.header.startswith("vasp.6.6.1 17Jul2026")
        assert version.header.endswith("complex")
        assert parse_vasp_version(example_text) == version


# ── Missing data ──────────────────────────────────────────────────────────────

class TestMissingData:
    TEXT = (HEADER_6 + "\n running   48 mpi-ranks, on    1 nodes\n"
            "  free  energy   TOTEN  =       -20.01000000 eV\n")

    def test_no_force_table_raises(self):
        with pytest.raises(ValueError, match="TOTAL-FORCE"):
            last_forces(self.TEXT)

    def test_forces_line_alone_is_not_a_table(self):
        with pytest.raises(ValueError):
            last_forces(self.TEXT + forces_line(0.1, 0.05))

    def test_no_stress_line_is_none(self):
        assert last_stress_kB(self.TEXT) is None

    def test_energies_without_e0_line(self):
        energies = parse_energies(self.TEXT)
        assert energies.free_energy_eV == pytest.approx(-20.01)
        assert energies.energy_without_entropy_eV is None
        assert energies.energy_sigma0_eV is None

    def test_empty_text(self):
        assert parse_energies("") == OutcarEnergies(None, None, None)
        assert last_stress_kB("") is None
        assert parse_vasp_version("") is None
        with pytest.raises(ValueError):
            last_forces("")


class TestLastForcesSynthetic:
    def test_last_table_wins(self):
        forces = last_forces(force_outcar([STEP_1, STEP_2], vasp6=True))
        np.testing.assert_array_equal(forces, np.array(STEP_2))

    def test_no_mask_applied(self):
        """Unlike max_force_eV_per_A, all atoms are returned (fixed ones too)."""
        assert last_forces(force_outcar([STEP_1], vasp6=False)).shape == (3, 3)


class TestLastStressSynthetic:
    @staticmethod
    def kb_line(values: str) -> str:
        return f"  Total      -1.0 -1.0 -1.0 0.0 0.0 0.0\n  in kB  {values}\n"

    def test_last_line_wins(self):
        text = (self.kb_line("1.0 2.0 3.0 4.0 5.0 6.0")
                + self.kb_line("-1.5 -2.5 -3.5 0.1 0.2 0.3"))
        assert last_stress_kB(text) == (-1.5, -2.5, -3.5, 0.1, 0.2, 0.3)

    def test_glued_numbers(self):
        """Fixed-width output without separating blank for large values."""
        text = self.kb_line("-12345.67890-12345.67890 -6.35581 4.14452 0.80305 -2.47689")
        assert last_stress_kB(text) == (-12345.6789, -12345.6789, -6.35581, 4.14452,
                                        0.80305, -2.47689)

    def test_overflow_raises(self):
        text = (self.kb_line("1.0 2.0 3.0 4.0 5.0 6.0")
                + self.kb_line("************ 2.0 3.0 4.0 5.0 6.0"))
        with pytest.raises(ValueError, match="in kB"):
            last_stress_kB(text)

    def test_external_pressure_line_not_matched(self):
        text = "  external pressure =      -12.90 kB  Pullay stress =        0.00 kB\n"
        assert last_stress_kB(text) is None


# ── Stress conversion ─────────────────────────────────────────────────────────

class TestStressConversion:
    def test_ordering_and_sign(self):
        # One unit per component makes the reordering visible
        kb = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]          # XX YY ZZ XY YZ ZX
        voigt = stress_kB_to_voigt_eV_per_A3(kb)
        unit = 0.1 / 160.21766208
        np.testing.assert_allclose(
            voigt, -np.array([1.0, 2.0, 3.0, 5.0, 6.0, 4.0]) * unit, rtol=1e-15)

    def test_positive_pressure_is_negative_stress(self):
        voigt = stress_kB_to_voigt_eV_per_A3([10.0, 10.0, 10.0, 0.0, 0.0, 0.0])
        assert (voigt[:3] < 0).all()
        assert (voigt[3:] == 0).all()

    def test_matches_ase_units(self):
        units = pytest.importorskip("ase.units")
        assert 1.0 / units.GPa == pytest.approx(160.21766208, rel=1e-12)

    @pytest.mark.parametrize("bad", [[1.0] * 5, [[1.0] * 3] * 2, []])
    def test_wrong_length_raises(self, bad):
        with pytest.raises(ValueError):
            stress_kB_to_voigt_eV_per_A3(bad)


# ── .npy bytes ────────────────────────────────────────────────────────────────

class TestNpyBytes:
    def test_round_trip_forces(self):
        forces = np.random.default_rng(0).normal(size=(20, 3))
        back = npy_bytes_to_array(array_to_npy_bytes(forces))
        assert back.dtype == np.float64
        np.testing.assert_array_equal(back, forces)

    def test_int_and_list_input_cast_to_float64(self):
        back = npy_bytes_to_array(array_to_npy_bytes([[1, 2, 3], [4, 5, 6]]))
        assert back.dtype == np.float64
        assert back.shape == (2, 3)

    def test_float32_cast_to_float64(self):
        back = npy_bytes_to_array(array_to_npy_bytes(np.ones(6, dtype=np.float32)))
        assert back.dtype == np.float64

    def test_is_a_real_npy_file(self, tmp_path):
        blob = array_to_npy_bytes(np.arange(6.0))
        assert blob.startswith(b"\x93NUMPY")
        (tmp_path / "a.npy").write_bytes(blob)
        np.testing.assert_array_equal(np.load(tmp_path / "a.npy"), np.arange(6.0))

    def test_pickled_object_array_refused(self):
        buffer = io.BytesIO()
        np.save(buffer, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        with pytest.raises(ValueError):
            npy_bytes_to_array(buffer.getvalue())

    def test_object_array_cannot_be_written(self):
        with pytest.raises((TypeError, ValueError)):
            array_to_npy_bytes(np.array([{"a": 1}], dtype=object))


# ── HDF5 structures ───────────────────────────────────────────────────────────

def _ni_se_structure() -> Structure:
    lattice = Lattice([[5.945795683, 0.0, 0.0],
                       [-8.918693524, 3.014597281, 0.0],
                       [0.0, 0.0, 29.631476309]])
    rng = np.random.default_rng(1)
    species = ["Ni"] * 3 + ["Se"] * 2 + ["Ni"]        # not grouped: order must survive
    return Structure(lattice, species, rng.random((6, 3)))


class TestStructureHdf5:
    def test_round_trip_identical(self):
        structure = _ni_se_structure()
        back = hdf5_bytes_to_structure(structure_to_hdf5_bytes(structure))
        np.testing.assert_array_equal(back.lattice.matrix, structure.lattice.matrix)
        np.testing.assert_array_equal(back.frac_coords, structure.frac_coords)
        assert [s.symbol for s in back.species] == ["Ni", "Ni", "Ni", "Se", "Se", "Ni"]

    def test_coordinates_outside_cell_not_wrapped(self):
        structure = Structure(Lattice.cubic(4.0), ["Mg", "Se"],
                              [[-0.1, 0.0, 1.2], [0.5, 0.5, 0.5]])
        back = hdf5_bytes_to_structure(structure_to_hdf5_bytes(structure))
        np.testing.assert_array_equal(back.frac_coords, structure.frac_coords)

    def test_layout(self):
        blob = structure_to_hdf5_bytes(_ni_se_structure())
        with h5py.File(io.BytesIO(blob), "r") as fh:
            assert fh.attrs["format"] == "vacancy_generator.structure.v1"
            assert fh["lattice"].shape == (3, 3)
            assert fh["lattice"].dtype == np.float64
            assert fh["frac_coords"].shape == (6, 3)
            assert fh["frac_coords"].dtype == np.float64
            assert fh["species"].shape == (6,)
            assert list(fh["species"].asstr()[()])[:4] == ["Ni", "Ni", "Ni", "Se"]
        assert blob.startswith(b"\x89HDF\r\n\x1a\n")

    def test_oxidation_states_dropped(self):
        structure = Structure(Lattice.cubic(4.2), ["Mg", "Se"],
                              [[0, 0, 0], [0.5, 0.5, 0.5]])
        structure.add_oxidation_state_by_element({"Mg": 2, "Se": -2})
        back = hdf5_bytes_to_structure(structure_to_hdf5_bytes(structure))
        assert [str(s) for s in back.species] == ["Mg", "Se"]
        np.testing.assert_array_equal(back.frac_coords, structure.frac_coords)

    def test_partial_occupancy_rejected(self):
        structure = Structure(Lattice.cubic(4.2), [{"Mg": 0.5}, "Se"],
                              [[0, 0, 0], [0.5, 0.5, 0.5]])
        with pytest.raises(ValueError, match="ordered"):
            structure_to_hdf5_bytes(structure)

    def test_mixed_site_rejected(self):
        structure = Structure(Lattice.cubic(4.2), [{"Mg": 0.5, "Ca": 0.5}, "Se"],
                              [[0, 0, 0], [0.5, 0.5, 0.5]])
        with pytest.raises(ValueError):
            structure_to_hdf5_bytes(structure)

    def test_example_poscar_round_trip(self):
        poscar = Path(__file__).resolve().parent.parent / "vacancy_generator" / "POSCAR"
        if not poscar.is_file():
            pytest.skip("vacancy_generator/POSCAR not present")
        structure = Structure.from_file(poscar)
        back = hdf5_bytes_to_structure(structure_to_hdf5_bytes(structure))
        np.testing.assert_array_equal(back.lattice.matrix, structure.lattice.matrix)
        np.testing.assert_array_equal(back.frac_coords, structure.frac_coords)
        assert [s.symbol for s in back.species] == [s.symbol for s in structure.species]

    def test_unknown_format_rejected(self):
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as fh:
            fh.attrs["format"] = "something.else.v9"
        with pytest.raises(ValueError, match="format"):
            hdf5_bytes_to_structure(buffer.getvalue())

    def test_inconsistent_datasets_rejected(self):
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as fh:
            fh.attrs["format"] = "vacancy_generator.structure.v1"
            fh.create_dataset("lattice", data=np.eye(3))
            fh.create_dataset("species", data=["Mg", "Se"],
                              dtype=h5py.string_dtype(encoding="utf-8"))
            fh.create_dataset("frac_coords", data=np.zeros((3, 3)))
        with pytest.raises(ValueError, match="inconsistent"):
            hdf5_bytes_to_structure(buffer.getvalue())
