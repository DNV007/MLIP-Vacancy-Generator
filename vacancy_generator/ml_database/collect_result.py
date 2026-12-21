"""
Post-VASP callback of one ML single point: parse the OUTCAR and write the result.

Called by single_point.job in the structure folder right after VASP exits (the repo
root must be on PYTHONPATH):

    VASP_EXIT=$?   # directly after the VASP call
    python -m vacancy_generator.ml_database.collect_result --vasp-exit $VASP_EXIT

--calc-dir defaults to the current directory, --db-path to the db_path of
<calc-dir>/../ml_database.json (written by register). The configuration is found by
its calculation_dir.

Stored (ml_training_configuration): F (TOTEN), E0 and E(sigma->0), the forces of the
last ionic step (.npy, float64, atom order of the POSCAR), the stress (eV/Å³, Voigt,
ASE sign; arrays.stress_kB_to_voigt_eV_per_A3), whether the SCF loop of the last step
reached EDIFF (converged), the largest atomic force, the gzip-compressed OUTCAR,
cores, wall time and wall time × cores (cost.cost_of_dir), status and calculated_at.

Every collect replaces the result columns as a whole: a value this run does not
deliver is stored as NULL, also when an earlier collect had stored one. So a missing
OUTCAR clears an old result, and a run without timing block (killed by SLURM) leaves
cores / cost NULL rather than keeping the numbers of an earlier run.

Status 'completed' needs VASP exit 0, a converged SCF, all three energies, a POSCAR
that is the registered structure (same structure_hash) and one force row per atom;
otherwise 'failed' (the job then exits 2). Everything is written in one transaction
(db_interface.record_configuration_result).

If anything unexpected goes wrong once the configuration is found (e.g. the database
stays locked beyond the busy timeout), the row is set to 'failed' if that is still
possible, and the command to collect again is logged:

    python -m vacancy_generator.ml_database.collect_result --vasp-exit 0 --calc-dir <dir>

Modelled on vasp_pipeline single_point/collect_result.py (commit c595414); same exit
codes: 1 when nothing (or only 'failed') could be written for a reason outside the
calculation (missing OUTCAR, unknown folder, database error), 2 if the status is not
'completed'.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

from pymatgen.core import Structure

from ..structure_hash import structure_hash
from .arrays import (
    array_to_npy_bytes,
    hdf5_bytes_to_structure,
    stress_kB_to_voigt_eV_per_A3,
)
from .cost import cost_of_dir
from .db_interface import (
    ConfigurationNotFoundError,
    ConfigurationResult,
    MLConfiguration,
    VASPDBError,
    get_configuration_by_calc_dir,
    record_configuration_result,
)
from .logging_setup import setup_logging
from .outcar import (
    free_atom_mask,
    last_forces,
    last_scf_converged,
    last_stress_kB,
    max_force_eV_per_A,
    parse_energies,
)
from .register import ML_DATABASE_JSON
from .vasp_version import read_vasp_version

log = logging.getLogger(__name__)

_OUTCAR = "OUTCAR"
_POSCAR = "POSCAR"


class OutcarMissingError(FileNotFoundError):
    """No OUTCAR; the configuration has already been recorded as 'failed'."""


def recollect_command(calc_dir: str | Path) -> str:
    return ("python -m vacancy_generator.ml_database.collect_result --vasp-exit 0 "
            f"--calc-dir {calc_dir}")


def db_path_from_marker(calc_dir: str | Path) -> Path:
    """db_path of <calc_dir>/../ml_database.json (written by register)."""
    marker = Path(calc_dir).resolve().parent / ML_DATABASE_JSON
    if not marker.is_file():
        raise FileNotFoundError(f"{marker} not found — pass --db-path, or register the "
                                "output directory first")
    try:
        return Path(json.loads(marker.read_text(encoding="utf-8"))["db_path"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise VASPDBError(f"{marker} has no usable db_path: {exc}") from exc


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _check_structure(calc_dir: Path, config: MLConfiguration,
                     problems: list[str]) -> int:
    """
    Atom count for the force check. The POSCAR must be the registered structure;
    otherwise a problem is added (and the forces are not stored).
    """
    try:
        poscar = Structure.from_file(str(calc_dir / _POSCAR))
    except Exception as exc:  # noqa: BLE001 — any unreadable POSCAR is a failed run
        problems.append(f"POSCAR not readable ({exc})")
        return len(hdf5_bytes_to_structure(config.structure_hdf5))
    if structure_hash(poscar) != config.structure_hash:
        problems.append("POSCAR is not the registered structure (structure_hash differs)"
                        " — forces not stored")
    return len(poscar)


def _store_result(config: MLConfiguration, calc_dir: Path, vasp_exit: int,
                  db_path: str | Path) -> str:
    config_id = config.configuration_id
    outcar_path = calc_dir / _OUTCAR
    if not outcar_path.is_file():
        # Empty result: clears what an earlier collect may have stored
        record_configuration_result(db_path, config_id, status="failed",
                                    calculated_at=_now(), result=ConfigurationResult())
        log.error("Configuration %d failed: OUTCAR missing in %s (VASP exit %d)",
                  config_id, calc_dir, vasp_exit)
        raise OutcarMissingError(f"OUTCAR not found: {outcar_path}")

    raw = outcar_path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    energies = parse_energies(text)
    scf_converged = last_scf_converged(text)
    problems: list[str] = []

    n_atoms = _check_structure(calc_dir, config, problems)
    structure_ok = not problems
    forces_blob = None
    try:
        forces = last_forces(text)
    except ValueError as exc:
        problems.append(str(exc))
    else:
        if forces.shape[0] != n_atoms:
            problems.append(f"{forces.shape[0]} force rows in the OUTCAR, but "
                            f"{n_atoms} atoms in the structure — forces not stored")
        elif structure_ok:
            forces_blob = array_to_npy_bytes(forces)

    stress_blob = None
    try:
        stress_kB = last_stress_kB(text)
    except ValueError as exc:
        log.warning("Stress not stored: %s", exc)
    else:
        if stress_kB is not None:
            stress_blob = array_to_npy_bytes(stress_kB_to_voigt_eV_per_A3(stress_kB))

    energies_present = None not in (energies.free_energy_eV,
                                    energies.energy_without_entropy_eV,
                                    energies.energy_sigma0_eV)
    if not energies_present:
        problems.append("energies missing in the OUTCAR")
    if vasp_exit != 0:
        problems.append(f"VASP exit {vasp_exit}")
    if not scf_converged:
        problems.append("SCF of the last step not converged")
    status = "completed" if not problems else "failed"

    cost = cost_of_dir(calc_dir)
    result = ConfigurationResult(
        free_energy_eV=energies.free_energy_eV,
        energy_without_entropy_eV=energies.energy_without_entropy_eV,
        total_energy_eV=energies.energy_sigma0_eV,
        forces_eV_per_A=forces_blob,
        stress_eV_per_A3=stress_blob,
        converged=scf_converged,
        max_force_eV_per_A=max_force_eV_per_A(text, free_atom_mask(calc_dir / _POSCAR)),
        outcar_gz=gzip.compress(raw, mtime=0),
        cores=cost.cores if cost else None,
        computational_cost_total_seconds=cost.wall_s if cost else None,
        computational_cost_cpu_seconds=cost.cpu_s if cost else None,
    )
    record_configuration_result(db_path, config_id, status=status,
                                calculated_at=_now(), result=result)

    version = read_vasp_version(outcar_path)
    if version is not None:     # no column for it in the ML tables yet
        log.info("VASP version %s", version.version)
    if status == "failed":
        log.error("Configuration %d (%s) failed: %s", config_id, calc_dir,
                  "; ".join(problems))
    else:
        log.info("Configuration %d (%s): F = %.6f eV, %d atoms", config_id, calc_dir,
                 energies.free_energy_eV, n_atoms)
    return status


def _mark_failed(db_path: str | Path, config_id: int, calc_dir: Path) -> None:
    """Last resort after an unexpected error: status 'failed', results cleared."""
    try:
        record_configuration_result(db_path, config_id, status="failed",
                                    calculated_at=_now(), result=ConfigurationResult())
    except Exception as exc:  # noqa: BLE001 — the original error is re-raised
        log.error("Could not set configuration %d to 'failed' either (%s); it keeps "
                  "its old status", config_id, exc)
    else:
        log.error("Configuration %d set to 'failed'", config_id)
    log.error("Collect again with: %s", recollect_command(calc_dir))


def collect(
    calc_dir: str | Path,
    vasp_exit: int,
    db_path: str | Path | None = None,
) -> str:
    """Store the result of the single point in calc_dir; returns the status written."""
    calc_dir = Path(calc_dir).resolve()
    if db_path is None:
        db_path = db_path_from_marker(calc_dir)
    config = get_configuration_by_calc_dir(db_path, calc_dir)
    if config is None:
        raise ConfigurationNotFoundError(
            f"No configuration with calculation_dir {calc_dir} in {db_path}")
    try:
        return _store_result(config, calc_dir, vasp_exit, db_path)
    except OutcarMissingError:
        raise
    except Exception:
        log.exception("Collecting configuration %d (%s) failed unexpectedly",
                      config.configuration_id, calc_dir)
        _mark_failed(db_path, config.configuration_id, calc_dir)
        raise


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser(
        prog="python -m vacancy_generator.ml_database.collect_result",
        description="Store a VASP single point of the ML training set in the DB",
    )
    parser.add_argument("--vasp-exit", type=int, required=True)
    parser.add_argument("--calc-dir",  default=".")
    parser.add_argument("--db-path",   default=None)
    args = parser.parse_args(argv)

    try:
        status = collect(args.calc_dir, args.vasp_exit, args.db_path)
    except (OSError, VASPDBError, sqlite3.Error, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)
    # A failed single point must not satisfy an afterok dependency
    if status != "completed":
        sys.exit(2)


if __name__ == "__main__":
    main()
