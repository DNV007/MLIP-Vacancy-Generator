"""Tests for vacancy_generator.ml_database: db_interface, register, collect_result,
and the [database] section of the migration runner."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import shutil
import sqlite3
import textwrap
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from vacancy_generator.config import DatabaseSetup, MigrationRunConfig, load_inp_file
from vacancy_generator.migration_runner import run_migration_from_config
from vacancy_generator.ml_database import collect_result as cr
from vacancy_generator.ml_database import register as register_module
from vacancy_generator.ml_database.arrays import (
    hdf5_bytes_to_structure,
    npy_bytes_to_array,
    structure_to_hdf5_bytes,
)
from vacancy_generator.ml_database.db_interface import (
    SCHEMA_DIR,
    ConfigurationNotFoundError,
    ConfigurationResult,
    ConfigurationSpec,
    TrainingSetSpec,
    VASPDBError,
    _connect,
    check_database,
    create_database,
    create_training_set_with_configurations,
    get_configuration_by_calc_dir,
    get_configurations,
    get_training_set,
    record_configuration_result,
    set_name_exists,
    update_configuration_status,
)
from vacancy_generator.ml_database.register import (
    ML_DATABASE_JSON,
    find_structure_dirs,
    register_output_dir,
)
from vacancy_generator.structure_hash import structure_hash

REPO = Path(__file__).resolve().parent.parent
POSCAR_PATH = REPO / "vacancy_generator" / "POSCAR"
INPUT_DIR = REPO / "input_files"
# input_files/POTCAR is a dummy without headers, which the DFT input check rejects:
# the runner tests use a copy of input_files/ with this POTCAR (Mg Sc Se, as POSCAR).
FAKE_POTCAR = "".join(
    f"  PAW_PBE {el} 01Jan2000\n   VRHFIN ={el}: s p\n   TITEL  = PAW_PBE {el} 01Jan2000\n"
    for el in ("Mg_pv", "Sc_sv", "Se"))
OUTCAR_EXAMPLE = REPO / "example_files" / "OUTCAR_example"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rows(db: Path, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    conn = _connect(db)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _count(db: Path, table: str) -> int:
    return _rows(db, f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]


def _small_structure() -> Structure:
    return Structure(Lattice.cubic(4.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def _set_spec(name: str = "set_a", **kw) -> TrainingSetSpec:
    values = {
        "set_name": name, "author": "tester",
        "base_structure_hdf5": structure_to_hdf5_bytes(_small_structure()),
        "generation_method": "migration", "target_n_structures": 1,
        "defect_study": True, "defect_type": "vacancy",
    }
    values.update(kw)
    return TrainingSetSpec(**values)


def _conf_spec(calc_dir: Path, **kw) -> ConfigurationSpec:
    structure = kw.pop("structure", _small_structure())
    values = {
        "structure_hdf5": structure_to_hdf5_bytes(structure),
        "structure_hash": structure_hash(structure),
        "calculation_dir": str(calc_dir),
    }
    values.update(kw)
    return ConfigurationSpec(**values)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "ml.db"
    create_database(path)
    return path


# ---------------------------------------------------------------------------
# db_interface: creation and checks
# ---------------------------------------------------------------------------

class TestCreateAndCheck:
    def test_create_builds_both_tables(self, db: Path):
        check_database(db)
        tables = {r["name"] for r in _rows(db, "SELECT name FROM sqlite_master "
                                               "WHERE type = 'table'")}
        assert {"ml_training_sets", "ml_training_configuration"} <= tables

    def test_connection_settings(self, db: Path):
        conn = _connect(db)
        try:
            assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        finally:
            conn.close()

    def test_create_refuses_existing_file(self, db: Path):
        with pytest.raises(VASPDBError, match="already exists"):
            create_database(db)

    def test_check_missing_file(self, tmp_path: Path):
        with pytest.raises(VASPDBError, match="not found"):
            check_database(tmp_path / "nope.db")

    def test_check_missing_table(self, tmp_path: Path):
        path = tmp_path / "empty.db"
        sqlite3.connect(path).close()
        with pytest.raises(VASPDBError, match="no table ml_training_sets"):
            check_database(path)

    def test_check_old_status_check(self, tmp_path: Path):
        schema = tmp_path / "schema"
        schema.mkdir()
        for f in sorted(SCHEMA_DIR.glob("*_standalone.sqlite")):
            text = f.read_text(encoding="utf-8").replace(", 'cancelled')", ")")
            (schema / f.name).write_text(text, encoding="utf-8")
        path = tmp_path / "old.db"
        create_database(path, schema_dir=schema)
        with pytest.raises(VASPDBError, match="cancelled"):
            check_database(path)

    def test_create_keeps_existing_file(self, tmp_path: Path):
        path = tmp_path / "other.db"
        path.write_bytes(b"keep")
        with pytest.raises(VASPDBError, match="already exists"):
            create_database(path)
        assert path.read_bytes() == b"keep"

    def test_create_failure_removes_own_file(self, tmp_path: Path):
        schema = tmp_path / "schema"
        schema.mkdir()
        (schema / "01_broken_standalone.sqlite").write_text("CREATE TABL broken;")
        path = tmp_path / "broken.db"
        with pytest.raises(VASPDBError, match="Could not create"):
            create_database(path, schema_dir=schema)
        assert not path.exists()

    def test_check_missing_column(self, tmp_path: Path):
        path = tmp_path / "partial.db"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE ml_training_sets (MLTrainingSetId INTEGER PRIMARY KEY)")
        conn.execute("CREATE TABLE ml_training_configuration (x INTEGER)")
        conn.close()
        with pytest.raises(VASPDBError, match="missing columns"):
            check_database(path)


# ---------------------------------------------------------------------------
# db_interface: writing
# ---------------------------------------------------------------------------

class TestWrite:
    def test_set_with_configurations(self, db: Path, tmp_path: Path):
        specs = [
            _conf_spec(tmp_path / "c1", actual_defect_sites=(3, 7), moving_atoms=(5,),
                       rattling_seed=(42, 1, 2, 3, 4), path_family="direct",
                       path_index=2, saddle_sign=-1),
            _conf_spec(tmp_path / "c2"),
        ]
        set_id = create_training_set_with_configurations(db, _set_spec(), specs)
        assert set_name_exists(db, "set_a")
        assert not set_name_exists(db, "set_b")
        assert get_training_set(db, set_id).set_name == "set_a"
        configs = get_configurations(db, set_id)
        assert [c.config_index for c in configs] == [1, 2]
        assert all(c.status == "pending" for c in configs)
        row = _rows(db, "SELECT * FROM ml_training_configuration WHERE config_index = 1")[0]
        assert json.loads(row["actual_defect_sites"]) == [3, 7]
        assert json.loads(row["moving_atoms"]) == [5]
        assert json.loads(row["rattling_seed"]) == [42, 1, 2, 3, 4]
        assert row["calculation_dir"] == str((tmp_path / "c1").resolve())

    def test_duplicate_set_name_writes_nothing(self, db: Path, tmp_path: Path):
        create_training_set_with_configurations(db, _set_spec(), [_conf_spec(tmp_path / "a")])
        with pytest.raises(VASPDBError, match="already taken"):
            create_training_set_with_configurations(db, _set_spec(),
                                                    [_conf_spec(tmp_path / "b")])
        assert _count(db, "ml_training_sets") == 1
        assert _count(db, "ml_training_configuration") == 1

    def test_duplicate_calc_dir_writes_nothing(self, db: Path, tmp_path: Path):
        create_training_set_with_configurations(db, _set_spec(), [_conf_spec(tmp_path / "a")])
        with pytest.raises(VASPDBError, match="already entered"):
            create_training_set_with_configurations(
                db, _set_spec("set_b"),
                [_conf_spec(tmp_path / "new"), _conf_spec(tmp_path / "a")])
        assert _count(db, "ml_training_sets") == 1
        assert _count(db, "ml_training_configuration") == 1

    def test_duplicate_calc_dir_within_batch(self, db: Path, tmp_path: Path):
        with pytest.raises(VASPDBError, match="more than once"):
            create_training_set_with_configurations(
                db, _set_spec(), [_conf_spec(tmp_path / "a"), _conf_spec(tmp_path / "a")])
        assert _count(db, "ml_training_sets") == 0

    def test_sql_error_rolls_back_set_row(self, db: Path, tmp_path: Path):
        bad = _conf_spec(tmp_path / "b", structure_hash=None)   # NOT NULL column
        with pytest.raises(VASPDBError, match="not written"):
            create_training_set_with_configurations(
                db, _set_spec(), [_conf_spec(tmp_path / "a"), bad])
        assert _count(db, "ml_training_sets") == 0
        assert _count(db, "ml_training_configuration") == 0

    def test_python_validation(self, db: Path, tmp_path: Path):
        with pytest.raises(ValueError, match="path_family"):
            create_training_set_with_configurations(
                db, _set_spec(), [_conf_spec(tmp_path / "a", path_family="curved")])
        with pytest.raises(ValueError, match="status"):
            create_training_set_with_configurations(
                db, _set_spec(status="bogus"), [_conf_spec(tmp_path / "a")])
        assert _count(db, "ml_training_sets") == 0

    def test_foreign_key_enforced(self, db: Path):
        conn = _connect(db)
        try:
            with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
                conn.execute(
                    "INSERT INTO ml_training_configuration "
                    "(MLTrainingSetId, structure_hdf5, structure_hash) VALUES (999, x'00', 'h')")
        finally:
            conn.close()

    def test_status_check_and_cancelled(self, db: Path, tmp_path: Path):
        set_id = create_training_set_with_configurations(
            db, _set_spec(), [_conf_spec(tmp_path / "a")])
        config = get_configurations(db, set_id)[0]
        update_configuration_status(db, config.configuration_id, "cancelled")
        assert get_configurations(db, set_id)[0].status == "cancelled"
        with pytest.raises(ValueError):
            update_configuration_status(db, config.configuration_id, "bogus")
        conn = _connect(db)
        try:
            with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
                conn.execute("UPDATE ml_training_configuration SET status = 'bogus'")
        finally:
            conn.close()

    def test_terminal_status_guard(self, db: Path, tmp_path: Path):
        set_id = create_training_set_with_configurations(
            db, _set_spec(), [_conf_spec(tmp_path / "a")])
        cid = get_configurations(db, set_id)[0].configuration_id
        update_configuration_status(db, cid, "completed", calculated_at="t1")
        update_configuration_status(db, cid, "running")              # stale: ignored
        assert get_configurations(db, set_id)[0].status == "completed"
        update_configuration_status(db, cid, "running", force=True)
        assert get_configurations(db, set_id)[0].status == "running"

    def test_record_result(self, db: Path, tmp_path: Path):
        set_id = create_training_set_with_configurations(
            db, _set_spec(), [_conf_spec(tmp_path / "a")])
        cid = get_configurations(db, set_id)[0].configuration_id
        record_configuration_result(db, cid, status="completed", calculated_at="t",
                                    result=ConfigurationResult(free_energy_eV=-1.0,
                                                               converged=True))
        row = _rows(db, "SELECT * FROM ml_training_configuration")[0]
        assert (row["status"], row["free_energy_eV"], row["converged"]) == ("completed", -1.0, 1)
        # result None leaves the result columns as they are
        record_configuration_result(db, cid, status="failed", calculated_at="t2")
        row = _rows(db, "SELECT * FROM ml_training_configuration")[0]
        assert (row["status"], row["free_energy_eV"], row["calculated_at"]) == ("failed", -1.0, "t2")

    def test_record_result_unknown_id(self, db: Path):
        with pytest.raises(ConfigurationNotFoundError):
            record_configuration_result(db, 12345, status="failed", calculated_at="t")

    def test_lookup_by_calc_dir_resolves(self, db: Path, tmp_path: Path, monkeypatch):
        (tmp_path / "a").mkdir()
        create_training_set_with_configurations(db, _set_spec(), [_conf_spec(tmp_path / "a")])
        monkeypatch.chdir(tmp_path)
        assert get_configuration_by_calc_dir(db, "a/../a") is not None
        assert get_configuration_by_calc_dir(db, tmp_path / "b") is None


# ---------------------------------------------------------------------------
# [database] in the .inp
# ---------------------------------------------------------------------------

def _write_inp(path: Path, extra: str = "") -> Path:
    path.write_text("[defect]\nrecipe = Mg:1\n" + textwrap.dedent(extra), encoding="utf-8")
    return path


class TestConfig:
    def test_absent(self, tmp_path: Path):
        assert MigrationRunConfig.from_inp_file(str(_write_inp(tmp_path / "a.inp"))).database is None

    def test_disabled_by_default(self, tmp_path: Path):
        inp = _write_inp(tmp_path / "a.inp", "[database]\ndb_path = x.db\n")
        assert MigrationRunConfig.from_inp_file(str(inp)).database is None

    def test_enabled_without_author(self, tmp_path: Path):
        inp = _write_inp(tmp_path / "a.inp",
                         "[database]\nenabled = true\ndb_path = x.db\nset_name = s\n")
        with pytest.raises(ValueError, match="author"):
            MigrationRunConfig.from_inp_file(str(inp))

    def test_enabled(self, tmp_path: Path):
        inp = _write_inp(tmp_path / "a.inp",
                         "[database]\nenabled = true\ndb_path = x.db  # comment\n"
                         "set_name = s\nauthor = A B\n")
        assert DatabaseSetup.from_config(load_inp_file(str(inp))) == DatabaseSetup(
            db_path="x.db", set_name="s", author="A B", description=None)


# ---------------------------------------------------------------------------
# register: a real (small) generated tree
# ---------------------------------------------------------------------------

def _input_copy(dest: Path) -> Path:
    """input_files/ copied to dest, with a POTCAR that passes the DFT input check."""
    shutil.copytree(INPUT_DIR, dest)
    (dest / "POTCAR").write_text(FAKE_POTCAR, encoding="utf-8")
    return dest


def _runner_inp(path: Path, output_dir: Path, db_path: Path, set_name: str,
                input_dir: Path) -> Path:
    path.write_text(textwrap.dedent(f"""\
        [structure]
        poscar_file = {POSCAR_PATH}
        [defect]
        recipe = Mg:1
        [migration]
        target_family = direct
        max_assignments = 1
        path_images = 3
        seeds_per_image = 1
        sampling_seed = 7
        [output]
        output_dir = {output_dir}
        [dft_setup]
        enabled = true
        input_dir = {input_dir}
        [database]
        enabled = true
        db_path = {db_path}
        set_name = {set_name}
        author = tester
        description = test run
        """), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> dict:
    """One small runner run with [database] enabled (creates the database)."""
    base = tmp_path_factory.mktemp("gen")
    out, db_path = base / "out", base / "ml.db"
    inputs = _input_copy(base / "inputs")
    inp = _runner_inp(base / "run.inp", out, db_path, "gen_set", inputs)
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        run_migration_from_config(str(inp))
    return {"base": base, "out": out, "db": db_path, "inputs": inputs,
            "stdout": stdout.getvalue()}


def _unregistered_copy(generated: dict, dest: Path) -> Path:
    """A copy of the generated tree without ml_database.json."""
    shutil.copytree(generated["out"], dest, symlinks=True)
    (dest / ML_DATABASE_JSON).unlink()
    return dest


class TestRegister:
    def test_marker_and_set_row(self, generated):
        out, db_path = generated["out"], generated["db"]
        marker = json.loads((out / ML_DATABASE_JSON).read_text())
        assert marker["db_path"] == str(db_path.resolve())
        ts = get_training_set(db_path, marker["MLTrainingSetId"])
        n = len(find_structure_dirs(out))
        assert n > 1
        assert (ts.set_name, ts.author, ts.status) == ("gen_set", "tester", "calculating")
        assert ts.target_n_structures == ts.actual_n_structures == n
        assert ts.dft_input_dir == str(generated["inputs"])
        assert ts.base_structure_source == str(POSCAR_PATH)
        base = Structure.from_file(str(out / "base_structure.vasp"))
        assert hdf5_bytes_to_structure(ts.base_structure_hdf5) == base
        row = _rows(db_path, "SELECT * FROM ml_training_sets")[0]
        assert (row["defect_study"], row["defect_type"], row["defect_species"],
                row["generation_method"], row["description"]) == (
                    1, "vacancy", "Mg", "migration", "test run")
        params = json.loads(row["generation_parameters"])
        assert params["poscar_file_abs"] == str(POSCAR_PATH)
        assert _count(db_path, "ml_training_configuration") == n

    def test_configuration_rows(self, generated):
        out, db_path = generated["out"], generated["db"]
        rows = _rows(db_path, "SELECT * FROM ml_training_configuration ORDER BY config_index")
        dirs = [str(d.resolve()) for d, _ in find_structure_dirs(out)]
        assert [r["calculation_dir"] for r in rows] == dirs
        for row in rows:
            d = Path(row["calculation_dir"])
            meta = json.loads((d / f"{d.name}.json").read_text())
            poscar = Structure.from_file(str(d / "POSCAR"))
            stored = hdf5_bytes_to_structure(row["structure_hdf5"])
            assert np.allclose(stored.frac_coords, poscar.frac_coords)
            assert [s.symbol for s in stored.species] == [s.symbol for s in poscar.species]
            assert row["structure_hash"] == structure_hash(poscar)
            assert row["status"] == "pending"
            assert row["cell_formula"] == poscar.composition.formula.replace(" ", "")
            assert row["defect_category"] == "vacancy_" + meta["vacancy_topology"]
            assert row["defect_site"] == meta["defect_class"]
            assert row["symmetry_hash"] == meta["canonical_hash"]
            assert json.loads(row["actual_defect_sites"]) == meta["removed_indices"]
            assert row["applied_rattling"] is None
            assert row["rattling_seed"] is None    # sampling_seed not in summary.json yet
            if meta["record_type"] == "base":
                assert row["path_family"] is None and row["moving_atoms"] is None
            else:
                assert row["path_family"] == meta["migration_target_family"]
                assert row["path_index"] == meta["path_index"]
                assert row["image_index"] == meta["image_index"]
                assert row["path_fraction"] == meta["path_fraction"]
                assert json.loads(row["moving_atoms"]) == meta["migration_source_indices"]
                assert row["saddle_sign"] == meta["saddle_sign"]

    def test_second_registration_fails_cleanly(self, generated):
        db_path = generated["db"]
        before = _count(db_path, "ml_training_configuration")
        with pytest.raises(VASPDBError, match="already registered"):
            register_output_dir(generated["out"], db_path=db_path, set_name="other",
                                author="x")
        assert _count(db_path, "ml_training_configuration") == before
        assert _count(db_path, "ml_training_sets") == 1

    def test_unique_calc_dir_without_marker(self, generated, tmp_path: Path):
        copy = tmp_path / "copy"
        shutil.copytree(generated["out"], copy, symlinks=True)
        (copy / ML_DATABASE_JSON).unlink()
        db_path = tmp_path / "new.db"
        register_output_dir(copy, db_path=db_path, set_name="one", author="x")
        n = _count(db_path, "ml_training_configuration")
        (copy / ML_DATABASE_JSON).unlink()
        with pytest.raises(VASPDBError, match="already entered"):
            register_output_dir(copy, db_path=db_path, set_name="two", author="x")
        assert _count(db_path, "ml_training_configuration") == n
        assert _count(db_path, "ml_training_sets") == 1
        assert not (copy / ML_DATABASE_JSON).exists()

    def test_rattling_seed_when_sampling_seed_known(self, generated, tmp_path: Path):
        copy = tmp_path / "copy"
        shutil.copytree(generated["out"], copy, symlinks=True)
        (copy / ML_DATABASE_JSON).unlink()
        summary = json.loads((copy / "summary.json").read_text())
        summary["sampling_seed"] = 7
        (copy / "summary.json").write_text(json.dumps(summary))
        db_path = tmp_path / "new.db"
        register_output_dir(copy, db_path=db_path, set_name="s", author="x")
        rows = _rows(db_path, "SELECT rattling_seed, calculation_dir FROM "
                              "ml_training_configuration WHERE rattling_seed IS NOT NULL")
        assert rows
        for row in rows:
            d = Path(row["calculation_dir"])
            meta = json.loads((d / f"{d.name}.json").read_text())
            assert json.loads(row["rattling_seed"]) == [
                7, meta["combo_index"], meta["path_index"], meta["image_index"],
                meta["seed_index"]]

    def test_runner_aborts_on_taken_set_name(self, generated):
        out2 = generated["base"] / "out2"
        inp = _runner_inp(generated["base"] / "run2.inp", out2, generated["db"], "gen_set",
                          generated["inputs"])
        with pytest.raises(VASPDBError, match="already taken"):
            run_migration_from_config(str(inp))
        assert not out2.exists()

    def test_job_script_in_input_dir_ignored(self, generated):
        # input_files/ still holds a single_point.job: ignored, neither staged nor linked
        # (the job script is generated at submission, ml_database.submit)
        assert "single_point.job" in generated["stdout"]
        assert "ignored" in generated["stdout"]
        assert not (generated["out"] / "single_point.job").exists()
        for sub, _ in find_structure_dirs(generated["out"]):
            assert not (sub / "single_point.job").exists()

    def test_stale_folder_rejected(self, generated, tmp_path: Path):
        copy = _unregistered_copy(generated, tmp_path / "copy")
        src = find_structure_dirs(copy)[0][0]
        stale = copy / "Mg1_base0099"
        shutil.copytree(src, stale, symlinks=True)
        (stale / f"{src.name}.json").rename(stale / f"{stale.name}.json")
        db_path = tmp_path / "new.db"
        with pytest.raises(VASPDBError, match="Mg1_base0099"):
            register_output_dir(copy, db_path=db_path, set_name="s", author="x")
        assert not db_path.exists()
        assert not (copy / ML_DATABASE_JSON).exists()
        (copy / "metadata.json").unlink()           # then the counts must catch it
        with pytest.raises(VASPDBError, match="summary.json counts"):
            register_output_dir(copy, db_path=db_path, set_name="s", author="x")
        assert not db_path.exists()

    def test_atom_count_mismatch_rejected(self, generated, tmp_path: Path):
        copy = _unregistered_copy(generated, tmp_path / "copy")
        sub = find_structure_dirs(copy)[-1][0]
        structure = Structure.from_file(str(sub / "POSCAR"))
        structure.remove_sites([0])
        structure.to(fmt="poscar", filename=str(sub / "POSCAR"))
        db_path = tmp_path / "new.db"
        with pytest.raises(VASPDBError, match=f"do not fit.*{sub.name}"):
            register_output_dir(copy, db_path=db_path, set_name="s", author="x")
        assert not db_path.exists()

    def test_end_to_end_collect_in_generated_folder(self, generated, tmp_path, caplog):
        copy = _unregistered_copy(generated, tmp_path / "copy")
        db_path = tmp_path / "new.db"
        register_output_dir(copy, db_path=db_path, set_name="s", author="x")
        calc = find_structure_dirs(copy)[1][0]
        shutil.copy(OUTCAR_EXAMPLE, calc / "OUTCAR")
        # db found through ../ml_database.json; the example OUTCAR has 20 atoms
        assert cr.collect(calc, 0) == "failed"
        assert "20 force rows" in caplog.text
        row = _rows(db_path, "SELECT * FROM ml_training_configuration "
                             "WHERE calculation_dir = ?", (str(calc.resolve()),))[0]
        assert row["status"] == "failed" and row["calculated_at"]
        assert row["forces_eV_per_A"] is None
        assert row["free_energy_eV"] == pytest.approx(-95.68912895)
        others = _rows(db_path, "SELECT status FROM ml_training_configuration "
                                "WHERE calculation_dir != ?", (str(calc.resolve()),))
        assert {r["status"] for r in others} == {"pending"}

    def test_cli_missing_summary(self, tmp_path: Path):
        (tmp_path / "out").mkdir()
        with pytest.raises(SystemExit) as exc:
            register_module.main([str(tmp_path / "out"), "--db-path", str(tmp_path / "x.db"),
                                  "--set-name", "s", "--author", "a"])
        assert exc.value.code == 1
        assert not (tmp_path / "x.db").exists()


# ---------------------------------------------------------------------------
# collect_result: the example OUTCAR (VASP 6.6.1, Ni12Se8, 20 atoms, converged)
# ---------------------------------------------------------------------------

_NISE_LATTICE = [[5.945795683, 0.0, 0.0],
                 [-8.918693524, 3.014597281, 0.0],
                 [0.0, 0.0, 29.631476309]]
_NISE_CART = [
    [-0.87189, 1.02547, 6.87386], [1.42782, 0.25099, 10.05841],
    [-2.30226, 1.02547, 9.00990], [-0.78790, 1.02547, 11.10693],
    [1.51180, 0.25099, 14.29148], [-2.21828, 1.02547, 13.24296],
    [-0.70392, 1.02547, 15.34000], [1.59579, 0.25099, 18.52455],
    [-2.13429, 1.02547, 17.47603], [-0.61993, 1.02547, 19.57306],
    [1.67977, 0.25099, 22.75762], [-2.05031, 1.02547, 21.70910],
    [-3.14489, 1.77217, 6.91999], [-0.02925, 1.77217, 8.96377],
    [-3.06091, 1.77217, 11.15306], [0.05473, 1.77217, 13.19684],
    [-2.97692, 1.77217, 15.38612], [0.13871, 1.77217, 17.42990],
    [-2.89294, 1.77217, 19.61919], [0.22270, 1.77217, 21.66297],
]
_FIRST_FORCE = [-0.483095, -0.474953, 0.625615]
_IN_KB = [-15.97488, -16.36165, -6.35581, 4.14452, 0.80305, -2.47689]  # XX YY ZZ XY YZ ZX


def _nise() -> Structure:
    return Structure(Lattice(_NISE_LATTICE), ["Ni"] * 12 + ["Se"] * 8, _NISE_CART,
                     coords_are_cartesian=True)


@pytest.fixture
def nise_calc(tmp_path: Path) -> dict:
    """A registered calc dir with the example OUTCAR and a matching 20-atom POSCAR."""
    out = tmp_path / "out"
    calc = out / "calc"
    calc.mkdir(parents=True)
    structure = _nise()
    structure.to(fmt="poscar", filename=str(calc / "POSCAR"))
    shutil.copy(OUTCAR_EXAMPLE, calc / "OUTCAR")
    db_path = tmp_path / "ml.db"
    create_database(db_path)
    set_id = create_training_set_with_configurations(
        db_path, _set_spec("nise"), [_conf_spec(calc, structure=structure)])
    (out / ML_DATABASE_JSON).write_text(json.dumps({"db_path": str(db_path),
                                                    "MLTrainingSetId": set_id}))
    return {"calc": calc, "db": db_path}


def _config_row(db_path: Path) -> sqlite3.Row:
    return _rows(db_path, "SELECT * FROM ml_training_configuration")[0]


class TestCollect:
    def test_completed(self, nise_calc):
        assert cr.collect(nise_calc["calc"], 0) == "completed"   # db from ml_database.json
        row = _config_row(nise_calc["db"])
        assert row["status"] == "completed"
        assert row["converged"] == 1
        assert row["calculated_at"]
        assert row["free_energy_eV"] == pytest.approx(-95.68912895)
        assert row["energy_without_entropy_eV"] == pytest.approx(-95.69163413)
        assert row["total_energy_eV"] == pytest.approx(-95.68996401)
        forces = npy_bytes_to_array(row["forces_eV_per_A"])
        assert forces.shape == (20, 3) and forces.dtype == np.float64
        assert forces[0] == pytest.approx(_FIRST_FORCE)
        assert row["max_force_eV_per_A"] == pytest.approx(
            float(np.linalg.norm(forces, axis=1).max()))
        xx, yy, zz, xy, yz, zx = _IN_KB
        expected = -np.array([xx, yy, zz, yz, zx, xy]) * 0.1 / 160.21766208
        stress = npy_bytes_to_array(row["stress_eV_per_A3"])
        assert stress.shape == (6,) and stress == pytest.approx(expected)
        assert row["cores"] == 48
        assert row["computational_cost_total_seconds"] == pytest.approx(20321.731)
        assert row["computational_cost_cpu_seconds"] == pytest.approx(48 * 20321.731)
        assert gzip.decompress(row["outcar_gz"]) == OUTCAR_EXAMPLE.read_bytes()

    def test_cli_default_calc_dir(self, nise_calc, monkeypatch):
        monkeypatch.chdir(nise_calc["calc"])
        cr.main(["--vasp-exit", "0"])          # completed: no SystemExit
        assert _config_row(nise_calc["db"])["status"] == "completed"

    def test_vasp_exit_nonzero(self, nise_calc):
        assert cr.collect(nise_calc["calc"], 137, db_path=nise_calc["db"]) == "failed"
        row = _config_row(nise_calc["db"])
        assert row["status"] == "failed"
        assert row["free_energy_eV"] == pytest.approx(-95.68912895)   # still stored
        assert row["converged"] == 1

    def test_cli_exit_2_on_failed(self, nise_calc):
        with pytest.raises(SystemExit) as exc:
            cr.main(["--vasp-exit", "1", "--calc-dir", str(nise_calc["calc"])])
        assert exc.value.code == 2

    def test_missing_outcar(self, nise_calc):
        (nise_calc["calc"] / "OUTCAR").unlink()
        with pytest.raises(FileNotFoundError):
            cr.collect(nise_calc["calc"], 0)
        row = _config_row(nise_calc["db"])
        assert row["status"] == "failed" and row["calculated_at"]
        assert row["free_energy_eV"] is None

    def test_cli_exit_1_on_missing_outcar(self, nise_calc):
        (nise_calc["calc"] / "OUTCAR").unlink()
        with pytest.raises(SystemExit) as exc:
            cr.main(["--vasp-exit", "0", "--calc-dir", str(nise_calc["calc"])])
        assert exc.value.code == 1

    def test_atom_count_mismatch(self, nise_calc):
        structure = _nise()
        structure.remove_sites([19])
        structure.to(fmt="poscar", filename=str(nise_calc["calc"] / "POSCAR"))
        assert cr.collect(nise_calc["calc"], 0) == "failed"
        row = _config_row(nise_calc["db"])
        assert row["status"] == "failed"
        assert row["forces_eV_per_A"] is None
        assert row["free_energy_eV"] == pytest.approx(-95.68912895)

    def test_failed_then_completed(self, nise_calc):
        assert cr.collect(nise_calc["calc"], 1) == "failed"
        first = _config_row(nise_calc["db"])
        assert cr.collect(nise_calc["calc"], 0) == "completed"
        second = _config_row(nise_calc["db"])
        assert second["status"] == "completed"
        assert second["calculated_at"] != first["calculated_at"]

    def test_completed_twice(self, nise_calc):
        cr.collect(nise_calc["calc"], 0)
        first = _config_row(nise_calc["db"])
        assert cr.collect(nise_calc["calc"], 0) == "completed"
        second = _config_row(nise_calc["db"])
        assert second["calculated_at"] != first["calculated_at"]
        for col in ("free_energy_eV", "forces_eV_per_A", "stress_eV_per_A3", "cores"):
            assert second[col] == first[col]

    def test_completed_then_missing_outcar_clears(self, nise_calc):
        cr.collect(nise_calc["calc"], 0)
        (nise_calc["calc"] / "OUTCAR").unlink()
        with pytest.raises(FileNotFoundError):
            cr.collect(nise_calc["calc"], 0)
        row = _config_row(nise_calc["db"])
        assert row["status"] == "failed"
        for col in ("free_energy_eV", "total_energy_eV", "forces_eV_per_A",
                    "stress_eV_per_A3", "converged", "outcar_gz", "cores",
                    "computational_cost_total_seconds"):
            assert row[col] is None, col

    def test_poscar_hash_mismatch(self, nise_calc, caplog):
        structure = _nise()
        structure.translate_sites([0], [0.1, 0.0, 0.0], frac_coords=False)
        structure.to(fmt="poscar", filename=str(nise_calc["calc"] / "POSCAR"))
        assert cr.collect(nise_calc["calc"], 0) == "failed"
        assert "structure_hash differs" in caplog.text
        row = _config_row(nise_calc["db"])
        assert row["forces_eV_per_A"] is None
        assert row["free_energy_eV"] == pytest.approx(-95.68912895)

    def test_guard_marks_failed(self, nise_calc, monkeypatch, caplog):
        real = cr.record_configuration_result
        calls = []

        def locked_once(*args, **kwargs):
            calls.append(kwargs.get("status"))
            if len(calls) == 1:
                raise sqlite3.OperationalError("database is locked")
            return real(*args, **kwargs)

        monkeypatch.setattr(cr, "record_configuration_result", locked_once)
        with pytest.raises(sqlite3.OperationalError):
            cr.collect(nise_calc["calc"], 0)
        assert calls == ["completed", "failed"]
        row = _config_row(nise_calc["db"])
        assert row["status"] == "failed" and row["calculated_at"]
        assert "--calc-dir" in caplog.text

    def test_guard_cli_exit_1(self, nise_calc, monkeypatch, caplog):
        def always_locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(cr, "record_configuration_result", always_locked)
        with pytest.raises(SystemExit) as exc:
            cr.main(["--vasp-exit", "0", "--calc-dir", str(nise_calc["calc"])])
        assert exc.value.code == 1
        assert _config_row(nise_calc["db"])["status"] == "pending"
        assert "Could not set configuration" in caplog.text

    def test_unknown_calc_dir(self, nise_calc, tmp_path: Path):
        other = tmp_path / "out" / "other"
        other.mkdir()
        with pytest.raises(ConfigurationNotFoundError):
            cr.collect(other, 0)
        with pytest.raises(SystemExit) as exc:
            cr.main(["--vasp-exit", "0", "--calc-dir", str(other)])
        assert exc.value.code == 1

    def test_no_marker_no_db_path(self, tmp_path: Path):
        with pytest.raises(SystemExit) as exc:
            cr.main(["--vasp-exit", "0", "--calc-dir", str(tmp_path)])
        assert exc.value.code == 1
