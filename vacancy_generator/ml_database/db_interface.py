"""
Repository layer for the standalone ML tables (ml_training_sets,
ml_training_configuration) in one SQLite database.

All SQL lives here. The other modules of ml_database interact exclusively with the
typed functions and dataclasses defined in this module — never with raw SQL.

Origin: the connection part (exceptions, read_only, _transaction, _connect) and the
status guard (_update_status) are copied from vasp_pipeline core/db_interface.py
(../convergence_calcs/vasp_workflow_refactor, commit c595414, 2026-12-21), so both
modules can be merged later. Changed against the original:
  - the exceptions below VASPDBError are those of the ML tables
  - no SCHEMA_VERSION / PRAGMA user_version: the standalone schema files set none;
    check_database probes the tables and columns this code needs instead
  - create_database builds a new file from standalone_database/*_standalone.sqlite
  - _update_status works on ml_training_configuration
record_submission follows vasp_pipeline's update_calculation_status(...,
slurm_job_id=...) and, for a rerun, reset_single_point / _reset_calculation in the
same transaction (one-table layout here).
At the merge this module's functions move into core/db_interface.py.

Connection contract (as in vasp_pipeline):
  Every function opens its own connection, executes its query, and closes.
  Connections use the rollback journal (not WAL — the DB may be on Lustre) with a
  busy timeout, and enforce foreign keys; see _connect(). Writes from many SLURM jobs
  at once are therefore safe: each one is a short BEGIN IMMEDIATE transaction.
  The database must live on a file system whose locks work across nodes (on JUSTUS 2
  that is $HOME, Lustre mounted with `flock`; check with `findmnt -T <dir>`).

Binary columns are passed in and out as bytes (.npy, HDF5, gzip); the conversions
live in arrays.py, so this module needs only the standard library.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


# ── Exceptions ────────────────────────────────────────────────────────────────

class VASPDBError(Exception):
    """Base class for all database errors (same name as in vasp_pipeline)."""

class TrainingSetNotFoundError(VASPDBError):
    """Raised when a requested training set does not exist in the database."""

class ConfigurationNotFoundError(VASPDBError):
    """Raised when a requested configuration does not exist in the database."""


# ── Allowed values (mirror the CHECKs of the schema) ─────────────────────────

# Same values as dft_calculations.status in vasp_pipeline.
CONFIGURATION_STATUSES: tuple[str, ...] = (
    "pending", "running", "completed", "failed", "cancelled")

TRAINING_SET_STATUSES: tuple[str, ...] = (
    "planned", "generating", "calculating", "completed", "failed", "paused")

PATH_FAMILIES: tuple[str, ...] = ("direct", "tetrahedral", "octahedral")

# The schema files a new database is built from, applied in file-name order.
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "standalone_database"
_SCHEMA_GLOB = "*_standalone.sqlite"


def _check_status(status: str, allowed: tuple[str, ...], what: str) -> None:
    if status not in allowed:
        raise ValueError(f"Invalid {what} status {status!r}; allowed: {', '.join(allowed)}")


def _calc_dir_key(calc_dir: str | Path) -> str:
    """calculation_dir as stored and compared: the resolved absolute path."""
    return str(Path(calc_dir).resolve())


def utc_now() -> str:
    """The current time as stored in calculated_at / submitted_at (ISO 8601, UTC)."""
    return datetime.now(UTC).isoformat()


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TrainingSetSpec:
    """One ml_training_sets row to insert (MaterialId / DFTSetupId stay NULL)."""
    set_name: str
    author: str
    base_structure_hdf5: bytes
    generation_method: str
    target_n_structures: int
    defect_study: bool
    description: str | None = None
    dft_input_dir: str | None = None
    base_structure_source: str | None = None
    defect_type: str | None = None
    defect_species: str | None = None
    generation_parameters: str | None = None     # JSON text
    actual_n_structures: int = 0
    status: str = "planned"
    notes: str | None = None


@dataclass(frozen=True)
class ConfigurationSpec:
    """One ml_training_configuration row to insert. List fields are stored as JSON."""
    structure_hdf5: bytes
    structure_hash: str
    calculation_dir: str
    cell_formula: str | None = None
    defect_category: str | None = None
    defect_site: str | None = None
    symmetry_hash: str | None = None
    actual_defect_sites: tuple[int, ...] | None = None
    applied_rattling: float | None = None
    path_family: str | None = None
    path_index: int | None = None
    image_index: int | None = None
    path_fraction: float | None = None
    moving_atoms: tuple[int, ...] | None = None
    saddle_sign: int | None = None
    symmetry_multiplicity: int | None = None
    rattling_seed: tuple[int, ...] | None = None
    sampling_seed: int | None = None
    status: str = "pending"
    notes: str | None = None


@dataclass(frozen=True)
class ConfigurationResult:
    """Result of one single point as collect_result writes it (field = column)."""
    free_energy_eV: float | None = None             # F (TOTEN)
    energy_without_entropy_eV: float | None = None  # E0
    total_energy_eV: float | None = None            # E(sigma->0)
    forces_eV_per_A: bytes | None = None            # .npy, float64, (n_atoms, 3)
    stress_eV_per_A3: bytes | None = None           # .npy, float64, (6,), Voigt
    converged: bool | None = None                   # SCF of the last step
    max_force_eV_per_A: float | None = None
    outcar_gz: bytes | None = None
    cores: int | None = None
    computational_cost_total_seconds: float | None = None   # wall time
    computational_cost_cpu_seconds: float | None = None     # wall time × cores


@dataclass(frozen=True)
class MLTrainingSet:
    training_set_id: int
    set_name: str
    author: str
    status: str
    target_n_structures: int
    actual_n_structures: int | None
    dft_input_dir: str | None
    base_structure_source: str | None
    base_structure_hdf5: bytes


@dataclass(frozen=True)
class MLConfiguration:
    configuration_id: int
    training_set_id: int
    config_index: int | None
    calculation_dir: str | None
    status: str
    structure_hdf5: bytes
    structure_hash: str
    calculated_at: str | None
    slurm_job_id: int | None = None
    submitted_at: str | None = None


# Result columns of ml_training_configuration, in ConfigurationResult field order
_CONFIGURATION_RESULT_COLUMNS: tuple[str, ...] = (
    "free_energy_eV", "energy_without_entropy_eV", "total_energy_eV",
    "forces_eV_per_A", "stress_eV_per_A3", "converged", "max_force_eV_per_A",
    "outcar_gz", "cores", "computational_cost_total_seconds",
    "computational_cost_cpu_seconds",
)

# Columns of ml_training_configuration written by create_training_set_with_configurations
_CONFIGURATION_SPEC_COLUMNS: tuple[str, ...] = (
    "structure_hdf5", "structure_hash", "calculation_dir", "cell_formula",
    "defect_category", "defect_site", "symmetry_hash", "actual_defect_sites",
    "applied_rattling", "path_family", "path_index", "image_index", "path_fraction",
    "moving_atoms", "saddle_sign", "symmetry_multiplicity", "rattling_seed", "sampling_seed",
    "status", "notes",
)
_JSON_LIST_COLUMNS = frozenset({"actual_defect_sites", "moving_atoms", "rattling_seed"})

_TRAINING_SET_SPEC_COLUMNS: tuple[str, ...] = (
    "set_name", "author", "base_structure_hdf5", "generation_method",
    "target_n_structures", "defect_study", "description", "dft_input_dir",
    "base_structure_source", "defect_type", "defect_species", "generation_parameters",
    "actual_n_structures", "status", "notes",
)

# Submission columns (submit.py), added to the schema after the first databases were
# built; check_database names them when a database lacks them.
_SUBMISSION_COLUMNS: tuple[str, ...] = ("slurm_job_id", "submitted_at")

# Columns added to the schema after the first databases were built, with what the
# database predates; check_database adds the reason to its "outdated" error.
_LATER_COLUMNS: dict[str, str] = {
    **{col: "job submission" for col in _SUBMISSION_COLUMNS},
    "sampling_seed": "the sampling_seed column",
    "symmetry_multiplicity": "the symmetry_multiplicity column",
}

# What check_database requires (the union of everything this module reads/writes).
_REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "ml_training_sets": frozenset({"MLTrainingSetId", *_TRAINING_SET_SPEC_COLUMNS}),
    "ml_training_configuration": frozenset({
        "MLTrainingConfigurationId", "MLTrainingSetId", "config_index", "calculated_at",
        *_CONFIGURATION_SPEC_COLUMNS, *_CONFIGURATION_RESULT_COLUMNS,
        *_SUBMISSION_COLUMNS,
    }),
}


# ── Connection (copied from vasp_pipeline core/db_interface.py) ──────────────

# The DB may be written by post-processing jobs on different compute nodes, through
# Lustre (JUSTUS 2 $HOME, mounted with `flock`). Two settings make that safe:
#
#   journal_mode = DELETE  rollback journal: coordinates only through file locks,
#                          which `flock` makes coherent across nodes. WAL would
#                          coordinate through a memory-mapped -shm file, which every
#                          node caches on its own — commits get lost or the DB is
#                          corrupted. Setting it per connection also converts a DB
#                          that is still in WAL mode.
#   busy timeout           a job that finds the DB locked by another job's write
#                          waits for the lock instead of failing at once with
#                          "database is locked". Writes take milliseconds.
_JOURNAL_MODE = "DELETE"
_BUSY_TIMEOUT_S = 60.0

# Set by read_only(): every connection opened meanwhile is read-only (URI mode=ro, no
# journal_mode PRAGMA, which would convert a WAL database), so writes fail loudly.
_READ_ONLY: ContextVar[bool] = ContextVar("vasp_db_read_only", default=False)


@contextmanager
def read_only() -> Iterator[None]:
    """
    Open every connection inside the block read-only. The database file is never
    created, converted or written.
    """
    token = _READ_ONLY.set(True)
    try:
        yield
    finally:
        _READ_ONLY.reset(token)


@contextmanager
def _transaction(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """
    One write transaction: BEGIN IMMEDIATE (takes the write lock up front, waiting up
    to the busy timeout), COMMIT when the block ends, ROLLBACK on any exception. A
    crash or lock timeout inside the block leaves the database as it was.
    """
    conn = _connect(db_path)
    conn.isolation_level = None             # explicit BEGIN / COMMIT below
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()


def _connect(db_path: str | Path) -> sqlite3.Connection:
    if _READ_ONLY.get():
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_S)
        conn.row_factory = sqlite3.Row
        return conn
    conn = sqlite3.connect(str(db_path), timeout=_BUSY_TIMEOUT_S)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA journal_mode = {_JOURNAL_MODE}")
    conn.row_factory = sqlite3.Row
    return conn


def _fetch(db_path: str | Path, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    """All rows of one read query, on a connection of its own (closed again)."""
    conn = _connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


# ── Database creation and health check ───────────────────────────────────────

def schema_files(schema_dir: str | Path = SCHEMA_DIR) -> list[Path]:
    """The standalone schema files, in the order they are applied (file name)."""
    files = sorted(Path(schema_dir).glob(_SCHEMA_GLOB))
    if not files:
        raise VASPDBError(f"No schema files {_SCHEMA_GLOB} found in {schema_dir}")
    return files


def create_database(db_path: str | Path, schema_dir: str | Path = SCHEMA_DIR) -> None:
    """
    Build a new database file from the standalone schema files (in file-name order),
    the same as `cat standalone_database/*_standalone.sqlite | sqlite3 <db>`.

    Refuses (VASPDBError) if the file already exists. The file is created
    exclusively (O_EXCL) before the schema is applied, so of two processes creating
    the same database only one succeeds; if a schema file fails, only the file this
    call created is removed again.
    """
    db_path = Path(db_path)
    sql = "\n".join(f.read_text(encoding="utf-8") for f in schema_files(schema_dir))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(db_path, "x"):
            pass
    except FileExistsError as exc:
        raise VASPDBError(f"Database already exists: {db_path} — not overwritten") from exc
    try:
        conn = _connect(db_path)
        try:
            conn.executescript(sql)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        db_path.unlink(missing_ok=True)       # created by this call (O_EXCL above)
        raise VASPDBError(f"Could not create database {db_path}: {exc}") from exc
    log.info("Created database %s from %s", db_path, schema_dir)


def check_database(db_path: str | Path) -> None:
    """
    Verify the database file exists and has both ML tables with every column this
    code needs, and that the status CHECK of ml_training_configuration allows
    'cancelled'. Raises VASPDBError with what is missing otherwise.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise VASPDBError(
            f"Database not found: {db_path} — create it with create_database() or "
            f"cat standalone_database/*_standalone.sqlite | sqlite3 {db_path}"
        )
    conn = _connect(db_path)
    try:
        for table, needed in _REQUIRED_COLUMNS.items():
            present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if not present:
                raise VASPDBError(f"Database {db_path} has no table {table}")
            missing = sorted(needed - present)
            if missing:
                hint = ""
                added = sorted({_LATER_COLUMNS[c] for c in missing if c in _LATER_COLUMNS})
                if added:
                    verb = "was" if len(added) == 1 else "were"
                    hint = (f" (the database was created before {' and '.join(added)} "
                            f"{verb} added; there is no migration)")
                raise VASPDBError(
                    f"Database {db_path} is outdated: table {table} is missing columns: "
                    f"{', '.join(missing)}{hint} — build a new database from "
                    "standalone_database/ (a new db_path) and generate the run again"
                )
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'ml_training_configuration'"
        ).fetchone()["sql"]
        if "'cancelled'" not in sql:
            raise VASPDBError(
                f"ml_training_configuration in {db_path} does not allow status "
                "'cancelled' (old schema) — rebuild it from standalone_database/"
            )
    except sqlite3.DatabaseError as exc:
        raise VASPDBError(f"Database {db_path} not readable: {exc}") from exc
    finally:
        conn.close()


# ── Training sets ─────────────────────────────────────────────────────────────

def set_name_exists(db_path: str | Path, set_name: str) -> bool:
    """Whether a training set with this name exists (set_name is UNIQUE)."""
    return bool(_fetch(db_path, "SELECT 1 FROM ml_training_sets WHERE set_name = ?",
                       (set_name,)))


_TRAINING_SET_COLUMNS = (
    "MLTrainingSetId, set_name, author, status, target_n_structures, "
    "actual_n_structures, dft_input_dir, base_structure_source, base_structure_hdf5"
)


def get_training_set(db_path: str | Path, training_set_id: int) -> MLTrainingSet:
    rows = _fetch(db_path, f"SELECT {_TRAINING_SET_COLUMNS} FROM ml_training_sets "
                           "WHERE MLTrainingSetId = ?", (training_set_id,))
    if not rows:
        raise TrainingSetNotFoundError(f"Training set {training_set_id} not found")
    return _training_set_from_row(rows[0])


def get_training_set_by_name(db_path: str | Path, set_name: str) -> MLTrainingSet:
    """The training set called set_name (UNIQUE); TrainingSetNotFoundError if none."""
    rows = _fetch(db_path, f"SELECT {_TRAINING_SET_COLUMNS} FROM ml_training_sets "
                           "WHERE set_name = ?", (set_name,))
    if not rows:
        raise TrainingSetNotFoundError(f"No training set named {set_name!r} in {db_path}")
    return _training_set_from_row(rows[0])


def _training_set_from_row(row: sqlite3.Row) -> MLTrainingSet:
    return MLTrainingSet(
        training_set_id=row["MLTrainingSetId"], set_name=row["set_name"],
        author=row["author"], status=row["status"],
        target_n_structures=row["target_n_structures"],
        actual_n_structures=row["actual_n_structures"],
        dft_input_dir=row["dft_input_dir"],
        base_structure_source=row["base_structure_source"],
        base_structure_hdf5=row["base_structure_hdf5"],
    )


def _training_set_values(spec: TrainingSetSpec) -> list[Any]:
    values = [getattr(spec, col) for col in _TRAINING_SET_SPEC_COLUMNS]
    values[_TRAINING_SET_SPEC_COLUMNS.index("defect_study")] = int(spec.defect_study)
    return values


def _configuration_values(spec: ConfigurationSpec) -> list[Any]:
    values: list[Any] = []
    for col in _CONFIGURATION_SPEC_COLUMNS:
        value = getattr(spec, col)
        if col in _JSON_LIST_COLUMNS and value is not None:
            value = json.dumps([int(v) for v in value])
        elif col == "calculation_dir":
            value = _calc_dir_key(value)
        values.append(value)
    return values


def _validate_configuration(spec: ConfigurationSpec) -> None:
    _check_status(spec.status, CONFIGURATION_STATUSES, "configuration")
    if not spec.calculation_dir:
        raise ValueError("calculation_dir is required (it identifies the calculation)")
    if spec.path_family is not None and spec.path_family not in PATH_FAMILIES:
        raise ValueError(f"Invalid path_family {spec.path_family!r}; "
                         f"allowed: {', '.join(PATH_FAMILIES)}")
    if spec.saddle_sign not in (None, -1, 1):
        raise ValueError(f"Invalid saddle_sign {spec.saddle_sign!r}; allowed: -1, 1")
    if spec.symmetry_multiplicity is not None and spec.symmetry_multiplicity < 1:
        raise ValueError(f"Invalid symmetry_multiplicity {spec.symmetry_multiplicity!r}; "
                         "must be >= 1")


def create_training_set_with_configurations(
    db_path: str | Path,
    training_set: TrainingSetSpec,
    configurations: Sequence[ConfigurationSpec],
) -> int:
    """
    Insert one ml_training_sets row and all its ml_training_configuration rows in ONE
    transaction (all or nothing); returns the new MLTrainingSetId. config_index is
    assigned by the schema's trigger in the order of `configurations`.

    A set_name that is taken or a calculation_dir that is already entered (in the
    database or twice in `configurations`) raises VASPDBError; nothing is written.
    """
    _check_status(training_set.status, TRAINING_SET_STATUSES, "training set")
    for spec in configurations:
        _validate_configuration(spec)
    rows = [_configuration_values(spec) for spec in configurations]
    dirs = [row[_CONFIGURATION_SPEC_COLUMNS.index("calculation_dir")] for row in rows]
    duplicates = sorted({d for d in dirs if dirs.count(d) > 1})
    if duplicates:
        raise VASPDBError(f"calculation_dir given more than once: {', '.join(duplicates)}"
                          " — nothing written")

    set_cols = ", ".join(_TRAINING_SET_SPEC_COLUMNS)
    set_marks = ", ".join("?" for _ in _TRAINING_SET_SPEC_COLUMNS)
    conf_cols = ", ".join(("MLTrainingSetId", *_CONFIGURATION_SPEC_COLUMNS))
    conf_marks = ", ".join("?" for _ in range(len(_CONFIGURATION_SPEC_COLUMNS) + 1))
    with _transaction(db_path) as conn:
        if conn.execute("SELECT 1 FROM ml_training_sets WHERE set_name = ?",
                        (training_set.set_name,)).fetchone() is not None:
            raise VASPDBError(f"Training set name {training_set.set_name!r} is already "
                              "taken — nothing written")
        taken = [d for d in dirs if conn.execute(
            "SELECT 1 FROM ml_training_configuration WHERE calculation_dir = ?",
            (d,)).fetchone() is not None]
        if taken:
            raise VASPDBError(
                f"{len(taken)} calculation_dir(s) already entered, e.g. {taken[0]} — "
                "nothing written")
        try:
            set_id = conn.execute(
                f"INSERT INTO ml_training_sets ({set_cols}) VALUES ({set_marks})",
                _training_set_values(training_set),
            ).lastrowid
            conn.executemany(
                f"INSERT INTO ml_training_configuration ({conf_cols}) "
                f"VALUES ({conf_marks})",
                [(set_id, *row) for row in rows],
            )
        except sqlite3.IntegrityError as exc:
            raise VASPDBError(f"Training set {training_set.set_name!r} not written: "
                              f"{exc}") from exc
    assert set_id is not None
    log.info("Training set %d (%r) with %d configurations written to %s",
             set_id, training_set.set_name, len(rows), db_path)
    return set_id


# ── Configurations ────────────────────────────────────────────────────────────

_CONFIGURATION_COLUMNS = (
    "MLTrainingConfigurationId, MLTrainingSetId, config_index, calculation_dir, "
    "status, structure_hdf5, structure_hash, calculated_at, slurm_job_id, submitted_at"
)


def _configuration_from_row(row: sqlite3.Row) -> MLConfiguration:
    return MLConfiguration(
        configuration_id=row["MLTrainingConfigurationId"],
        training_set_id=row["MLTrainingSetId"],
        config_index=row["config_index"],
        calculation_dir=row["calculation_dir"],
        status=row["status"],
        structure_hdf5=row["structure_hdf5"],
        structure_hash=row["structure_hash"],
        calculated_at=row["calculated_at"],
        slurm_job_id=row["slurm_job_id"],
        submitted_at=row["submitted_at"],
    )


def get_configuration(db_path: str | Path, config_id: int) -> MLConfiguration:
    """One configuration by id; ConfigurationNotFoundError if there is none."""
    rows = _fetch(db_path, f"SELECT {_CONFIGURATION_COLUMNS} FROM ml_training_configuration "
                           "WHERE MLTrainingConfigurationId = ?", (config_id,))
    if not rows:
        raise ConfigurationNotFoundError(f"Configuration {config_id} not found")
    return _configuration_from_row(rows[0])


def get_configuration_by_calc_dir(
    db_path: str | Path, calc_dir: str | Path,
) -> MLConfiguration | None:
    """The configuration whose calculation_dir is calc_dir (resolved), or None."""
    rows = _fetch(db_path, f"SELECT {_CONFIGURATION_COLUMNS} FROM ml_training_configuration "
                           "WHERE calculation_dir = ?", (_calc_dir_key(calc_dir),))
    return _configuration_from_row(rows[0]) if rows else None


def get_configurations(db_path: str | Path, training_set_id: int) -> list[MLConfiguration]:
    """All configurations of a training set, by config_index."""
    rows = _fetch(db_path, f"SELECT {_CONFIGURATION_COLUMNS} FROM ml_training_configuration "
                           "WHERE MLTrainingSetId = ? ORDER BY config_index",
                  (training_set_id,))
    return [_configuration_from_row(row) for row in rows]


def _update_status(
    conn: sqlite3.Connection, config_id: int, fields: dict[str, Any], *, force: bool,
) -> None:
    """UPDATE ml_training_configuration with `fields` (must include 'status'); no commit."""
    status = fields["status"]
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    if force:
        # Explicit override (e.g. re-running a cancelled calculation): skip the
        # terminal-state guard entirely.
        values = list(fields.values()) + [config_id]
        conn.execute(
            f"UPDATE ml_training_configuration SET {set_clause} "
            "WHERE MLTrainingConfigurationId = ?",
            values,
        )
    else:
        # Guard against terminal-state regression: a late/stale update must not
        # overwrite a completed/failed/cancelled result with a non-terminal status.
        # Terminal → terminal transitions remain allowed (e.g. for corrections), so
        # the new status is also bound in the WHERE clause.
        values = list(fields.values()) + [config_id, status]
        conn.execute(
            f"""
            UPDATE ml_training_configuration SET {set_clause}
             WHERE MLTrainingConfigurationId = ?
               AND (status NOT IN ('completed', 'failed', 'cancelled')
                    OR ? IN ('completed', 'failed', 'cancelled'))
            """,
            values,
        )


def _status_fields(status: str, calculated_at: str | None) -> dict[str, Any]:
    """The checked status, plus calculated_at if given, as columns for _update_status."""
    _check_status(status, CONFIGURATION_STATUSES, "configuration")
    fields: dict[str, Any] = {"status": status}
    if calculated_at is not None:
        fields["calculated_at"] = calculated_at
    return fields


def _require_configuration(conn: sqlite3.Connection, config_id: int) -> None:
    if conn.execute("SELECT 1 FROM ml_training_configuration "
                    "WHERE MLTrainingConfigurationId = ?", (config_id,)).fetchone() is None:
        raise ConfigurationNotFoundError(f"Configuration {config_id} not found")


def update_configuration_status(
    db_path: str | Path,
    config_id: int,
    status: str,
    calculated_at: str | None = None,
    *,
    force: bool = False,
) -> None:
    """
    Set the status (and calculated_at if given) of one configuration. Without
    force a non-terminal status does not overwrite a terminal one.
    """
    fields = _status_fields(status, calculated_at)
    with _transaction(db_path) as conn:
        _require_configuration(conn, config_id)
        _update_status(conn, config_id, fields, force=force)


def _update_result(
    conn: sqlite3.Connection, config_id: int, r: ConfigurationResult,
) -> None:
    """UPDATE the result columns of one configuration (no commit); rowcount checked."""
    assignments = ", ".join(f"{col} = ?" for col in _CONFIGURATION_RESULT_COLUMNS)
    values = [getattr(r, col) for col in _CONFIGURATION_RESULT_COLUMNS]
    converged = _CONFIGURATION_RESULT_COLUMNS.index("converged")
    if values[converged] is not None:
        values[converged] = int(values[converged])
    cur = conn.execute(
        f"UPDATE ml_training_configuration SET {assignments} "
        "WHERE MLTrainingConfigurationId = ?",
        (*values, config_id),
    )
    if cur.rowcount != 1:
        raise VASPDBError(f"ml_training_configuration row {config_id} not found — "
                          "nothing written")


def record_configuration_result(
    db_path: str | Path,
    config_id: int,
    *,
    status: str,
    calculated_at: str | None,
    result: ConfigurationResult | None = None,
) -> None:
    """
    Write the result of one single point in ONE transaction: status, calculated_at
    and the result columns (energies, forces, stress, convergence, largest force,
    OUTCAR, cores and cost). result None: the result columns stay as they are.
    """
    fields = _status_fields(status, calculated_at)
    with _transaction(db_path) as conn:
        _require_configuration(conn, config_id)
        if result is not None:
            _update_result(conn, config_id, result)
        _update_status(conn, config_id, fields, force=False)


# ── Submission (submit.py) ────────────────────────────────────────────────────

def record_submission(
    db_path: str | Path, config_id: int, slurm_job_id: int, submitted_at: str,
    *, reset: bool = False,
) -> None:
    """
    Store the SLURM job of a submission in ONE transaction: slurm_job_id,
    submitted_at and status 'pending' (vasp_pipeline: update_calculation_status(...,
    'pending', slurm_job_id=...)).

    reset = True (a rerun): first clear the result of the earlier run, as
    vasp_pipeline's reset_single_point + _reset_calculation: result columns and
    calculated_at NULL, status 'pending' (forced). Done in the same transaction as the
    record, so a submission that fails never wipes the old result, and a recorded job
    never sits next to an old result.

    reset = False: the status goes through the terminal-state guard (not forced as in
    vasp_pipeline): a terminal status stays, the job id is still stored.
    """
    with _transaction(db_path) as conn:
        _require_configuration(conn, config_id)
        if reset:
            _update_result(conn, config_id, ConfigurationResult())   # all NULL
            _update_status(conn, config_id, {"status": "pending", "calculated_at": None},
                           force=True)
        conn.execute(
            "UPDATE ml_training_configuration SET slurm_job_id = ?, submitted_at = ? "
            "WHERE MLTrainingConfigurationId = ?",
            (slurm_job_id, submitted_at, config_id),
        )
        _update_status(conn, config_id, {"status": "pending"}, force=False)
