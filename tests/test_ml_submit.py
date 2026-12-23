"""Tests for vacancy_generator.ml_database.submit (and precheck, the [slurm] config,
the submission columns of db_interface).

No real sbatch / squeue / sacct / scontrol / scancel / module is ever called: the
environment checks get a fake runner, and SLURM is replaced by small fake executables
on PATH that keep their jobs in a JSON file (FAKE_SLURM_STATE), as the sandbox of
vasp_pipeline does.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from vacancy_generator.config import MigrationRunConfig, SlurmSetup, load_inp_file
from vacancy_generator.migration_runner import run_migration_from_config
from vacancy_generator.ml_database import slurm as slurm_module
from vacancy_generator.ml_database import submit as submit_module
from vacancy_generator.ml_database.arrays import structure_to_hdf5_bytes
from vacancy_generator.ml_database.db_interface import (
    SCHEMA_DIR,
    ConfigurationSpec,
    MLConfiguration,
    TrainingSetSpec,
    VASPDBError,
    check_database,
    create_database,
    create_training_set_with_configurations,
    get_configurations,
    get_training_set_by_name,
    record_submission,
)
from vacancy_generator.ml_database.precheck import environment_report
from vacancy_generator.ml_database.register import (
    ML_DATABASE_JSON,
    find_structure_dirs,
    register_output_dir,
)
from vacancy_generator.ml_database.slurm import SlurmError
from vacancy_generator.ml_database.submit import (
    JOB_SCRIPT,
    LOCK_SUFFIX,
    Decision,
    Queue,
    _action,
    _submit_held,
    folder_problems,
    render_job_script,
    run,
)
from vacancy_generator.structure_hash import structure_hash

REPO = Path(__file__).resolve().parent.parent
POSCAR_PATH = REPO / "vacancy_generator" / "POSCAR"
OUTCAR_EXAMPLE = REPO / "example_files" / "OUTCAR_example"
FAKE_POTCAR = "".join(
    f"  PAW_PBE {el} 01Jan2000\n   VRHFIN ={el}: s p\n   TITEL  = PAW_PBE {el} 01Jan2000\n"
    for el in ("Mg_pv", "Sc_sv", "Se"))
SET_NAME = "submit_set"
EMPTY_QUEUE = Queue([])


# ---------------------------------------------------------------------------
# Fakes: environment runner and SLURM executables
# ---------------------------------------------------------------------------

class FakeRunner:
    """Stands in for subprocess.run in the environment checks; records the calls."""

    def __init__(self, *, sbatch_ok: bool = True, modules: tuple[str, ...] = ("vasp/6",),
                 module_command: bool = True, python_ok: bool = True):
        self.sbatch_ok = sbatch_ok
        self.modules = modules
        self.module_command = module_command
        self.python_ok = python_ok
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        if cmd[:2] == ["sbatch", "--version"]:
            if not self.sbatch_ok:
                raise FileNotFoundError("sbatch")
            return subprocess.CompletedProcess(cmd, 0, "slurm 24.05.0\n", "")
        if cmd[:2] == ["bash", "-lc"] and cmd[2].startswith("module -t avail"):
            if not self.module_command:
                return subprocess.CompletedProcess(cmd, 127, "",
                                                   "bash: module: command not found\n")
            query = cmd[2].split()[-1]
            listed = "\n".join(m for m in self.modules if m.startswith(query))
            return subprocess.CompletedProcess(cmd, 0, "", listed + "\n")
        if cmd[:2] == ["bash", "-lc"] and "python3 -c" in cmd[2]:
            if self.python_ok:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(
                cmd, 1, "", "ModuleNotFoundError: No module named 'h5py'\n")
        raise AssertionError(f"unexpected command {cmd}")

    def python_check(self) -> str:
        return next(c[2] for c in self.calls if c[:2] == ["bash", "-lc"]
                    and "python3 -c" in c[2])


_FAKE_SLURM = '''\
import json, os, re, sys
from pathlib import Path
state_file = Path(os.environ["FAKE_SLURM_STATE"])
state = json.loads(state_file.read_text()) if state_file.exists() else {"next": 1001, "jobs": {}}
def save():
    state_file.write_text(json.dumps(state))
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
if tool == "sbatch":
    if "--version" in args:
        print("slurm 24.05.0"); sys.exit(0)
    script = os.path.abspath(args[-1])
    fail = os.environ.get("FAKE_SBATCH_FAIL")
    if fail and re.search(fail, script):
        print("sbatch: error: QOSMaxSubmitJobPerUserLimit", file=sys.stderr); sys.exit(1)
    name = re.search(r"#SBATCH --job-name=(\\S+)", Path(script).read_text()).group(1)
    job_id = state["next"]; state["next"] += 1
    held = "--hold" in args
    state["jobs"][str(job_id)] = {"state": "PD", "script": script, "name": name,
                                  "reason": "JobHeldUser" if held else "Priority",
                                  "held_at_submit": held}
    save(); print(job_id); sys.exit(0)
if tool == "scontrol":
    if os.environ.get("FAKE_SCONTROL_FAIL"):
        print("scontrol: error: Access denied", file=sys.stderr); sys.exit(1)
    job = state["jobs"][args[1]]
    job["reason"] = "Priority"; job["released"] = True
    save(); sys.exit(0)
if tool == "scancel":
    state["jobs"][args[0]]["state"] = "CA"; save(); sys.exit(0)
if tool == "squeue" and "-u" in args:
    for job_id, job in state["jobs"].items():
        if job["state"] in ("PD", "R"):
            print(f"{job_id} {job['name']} {job['state']} {job['reason']}")
    sys.exit(0)
job_id = args[args.index("-j") + 1]
job = state["jobs"].get(job_id)
if tool == "squeue":
    if job is None:
        print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr); sys.exit(1)
    if job["state"] in ("PD", "R"):
        print(job["state"])
    sys.exit(0)
if tool == "sacct":
    names = {"CD": "COMPLETED", "F": "FAILED", "CA": "CANCELLED by 1", "TO": "TIMEOUT"}
    if job is not None and job["state"] in names:
        print(names[job["state"]])
    sys.exit(0)
'''


@pytest.fixture
def fake_slurm(tmp_path: Path, monkeypatch) -> Path:
    """sbatch / squeue / sacct / scontrol / scancel on PATH; returns the state file."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    for tool in ("sbatch", "squeue", "sacct", "scontrol", "scancel"):
        exe = bin_dir / tool
        exe.write_text(f"#!{sys.executable}\n{_FAKE_SLURM}")
        exe.chmod(0o755)
    state = tmp_path / "slurm_state.json"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM_STATE", str(state))
    monkeypatch.delenv("FAKE_SBATCH_FAIL", raising=False)
    monkeypatch.delenv("FAKE_SCONTROL_FAIL", raising=False)
    monkeypatch.setattr(slurm_module, "_STATUS_RETRY_S", 0.0)
    return state


def _jobs(state: Path) -> dict:
    return json.loads(state.read_text())["jobs"] if state.exists() else {}


def _set_job_state(state: Path, job_id: int, code: str) -> None:
    data = json.loads(state.read_text())
    data["jobs"][str(job_id)]["state"] = code
    state.write_text(json.dumps(data))


# ---------------------------------------------------------------------------
# A generated, registered tree (one generator run per module, a copy per test)
# ---------------------------------------------------------------------------

def _slurm_section(venv: Path | str, **overrides: str | None) -> str:
    values = {"vasp_module": "vasp/6", "venv_path": str(venv), "slurm_ntasks": "4",
              "slurm_time_single_point": "00:30:00", "email": "", **overrides}
    return "[slurm]\n" + "".join(f"{k} = {v}\n" for k, v in values.items() if v is not None)


def _write_inp(path: Path, output_dir: Path, db_path: Path, inputs: Path,
               slurm: str | None, set_name: str = SET_NAME) -> Path:
    text = textwrap.dedent(f"""\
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
        input_dir = {inputs}
        [database]
        enabled = true
        db_path = {db_path}
        set_name = {set_name}
        author = tester
        """)
    path.write_text(text + (slurm or ""), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("submit_gen")
    inputs = base / "inputs"
    inputs.mkdir()
    (inputs / "INCAR").write_text("ENCUT = 520\nISMEAR = 0\n")
    (inputs / "POTCAR").write_text(FAKE_POTCAR)
    (inputs / "KPOINTS").write_text("mesh\n")
    inp = _write_inp(base / "run.inp", base / "out", base / "ml.db", inputs, None)
    run_migration_from_config(str(inp))
    return {"base": base, "out": base / "out", "inputs": inputs}


@pytest.fixture
def tree(generated, tmp_path: Path) -> dict:
    """A fresh copy of the generated tree, registered in a new database, + run.inp."""
    out = tmp_path / "out"
    shutil.copytree(generated["out"], out, symlinks=True)
    (out / ML_DATABASE_JSON).unlink()
    db_path = tmp_path / "ml.db"
    register_output_dir(out, db_path=db_path, set_name=SET_NAME, author="tester")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text("# fake venv\n")
    inp = _write_inp(tmp_path / "run.inp", out, db_path, generated["inputs"],
                     _slurm_section(venv))
    dirs = [d for d, _ in find_structure_dirs(out)]
    return {"out": out, "db": db_path, "inp": inp, "venv": venv, "dirs": dirs,
            "tmp": tmp_path}


def _rows(db: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT * FROM ml_training_configuration ORDER BY config_index").fetchall()
    finally:
        conn.close()


def _sql(db: Path, sql: str, params: tuple = ()) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


def _configs(db: Path, set_name: str = SET_NAME) -> list[MLConfiguration]:
    return get_configurations(db, get_training_set_by_name(db, set_name).training_set_id)


def _submit(tree: dict, *args: str, runner: FakeRunner | None = None) -> int:
    return run([str(tree["inp"]), *args], runner=runner or FakeRunner())


# ---------------------------------------------------------------------------
# A hand-made 20-atom row matching example_files/OUTCAR_example (Ni12Se8)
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


@pytest.fixture
def nise(tmp_path: Path) -> dict:
    """One registered 20-atom row (set 'nise') with staged inputs, + a submit .inp."""
    structure = Structure(Lattice(_NISE_LATTICE), ["Ni"] * 12 + ["Se"] * 8, _NISE_CART,
                          coords_are_cartesian=True)
    out = tmp_path / "out"
    calc = out / "calc"
    calc.mkdir(parents=True)
    structure.to(fmt="poscar", filename=str(calc / "POSCAR"))
    for name in ("INCAR", "POTCAR"):
        (out / name).write_text(name)
        (calc / name).symlink_to(Path("..") / name)
    db = tmp_path / "ml.db"
    create_database(db)
    create_training_set_with_configurations(
        db,
        TrainingSetSpec(set_name="nise", author="t",
                        base_structure_hdf5=structure_to_hdf5_bytes(structure),
                        generation_method="migration", target_n_structures=1,
                        defect_study=False),
        [ConfigurationSpec(structure_hdf5=structure_to_hdf5_bytes(structure),
                           structure_hash=structure_hash(structure),
                           calculation_dir=str(calc))])
    inp = tmp_path / "nise.inp"
    inp.write_text("[defect]\nrecipe = Ni:1\n[database]\nenabled = true\n"
                   f"db_path = {db}\nset_name = nise\nauthor = t\n"
                   + _slurm_section("", venv_path=""))
    return {"calc": calc, "db": db, "inp": inp, "structure": structure}


# ---------------------------------------------------------------------------
# [slurm] in the .inp file
# ---------------------------------------------------------------------------

def _slurm_cfg(tmp_path: Path, body: str) -> SlurmSetup | None:
    path = tmp_path / "s.inp"
    path.write_text(body)
    return SlurmSetup.from_config(load_inp_file(str(path)))


class TestSlurmConfig:
    def test_absent(self, tmp_path: Path):
        assert _slurm_cfg(tmp_path, "[defect]\nrecipe = Mg:1\n") is None

    def test_defaults(self, tmp_path: Path):
        cfg = _slurm_cfg(tmp_path, "[slurm]\n")
        assert cfg == SlurmSetup()
        assert (cfg.slurm_nodes, cfg.slurm_ntasks, cfg.slurm_time_single_point,
                cfg.slurm_mem_per_cpu_mb, cfg.email, cfg.vasp_module, cfg.vasp_command,
                cfg.venv_path) == (1, 48, "02:00:00", 2000, "", "", "vasp", "")

    def test_values_and_tilde(self, tmp_path: Path):
        cfg = _slurm_cfg(tmp_path, textwrap.dedent("""\
            [slurm]
            slurm_nodes = 2
            slurm_ntasks = 96     # comment
            slurm_time_single_point = 1-00:00:00
            slurm_mem_per_cpu_mb = 1000
            email = a@b.c
            vasp_module = chem/vasp/6.6.1
            vasp_command = mpirun vasp_std
            venv_path = ~/env
            """))
        assert cfg.slurm_nodes == 2 and cfg.slurm_ntasks == 96
        assert cfg.vasp_command == "mpirun vasp_std"
        assert cfg.venv_path == os.path.expanduser("~/env")
        assert not cfg.venv_path.startswith("~")

    @pytest.mark.parametrize("line, match", [
        ("slurm_time_single_point = 2h", "slurm_time_single_point"),
        ("slurm_time_single_point = 00:00:00", "slurm_time_single_point"),
        ("slurm_ntasks = 0", "slurm_ntasks"),
        ("slurm_nodes = one", r"\[slurm\]"),
        ("vasp_command =", "vasp_command"),
        ("slurm_ntask = 96", r"unknown key\(s\): slurm_ntask"),
        ("vasp_module = a\n  b", "vasp_module spans several lines"),
        ("email = 50%", r"\[slurm\]"),
    ])
    def test_bad_values(self, tmp_path: Path, line: str, match: str):
        with pytest.raises(ValueError, match=match):
            _slurm_cfg(tmp_path, f"[slurm]\n{line}\n")

    def test_duplicate_key_is_value_error(self, tmp_path: Path):
        path = tmp_path / "d.inp"
        path.write_text("[slurm]\nvasp_module = a\nvasp_module = b\n")
        with pytest.raises(ValueError, match="vasp_module"):
            load_inp_file(str(path))

    def test_part_of_run_config(self, tmp_path: Path):
        path = tmp_path / "r.inp"
        path.write_text("[defect]\nrecipe = Mg:1\n[slurm]\nvasp_module = v\n")
        assert MigrationRunConfig.from_inp_file(str(path)).slurm.vasp_module == "v"

    def test_generator_does_not_need_it(self, tmp_path: Path):
        path = tmp_path / "r.inp"
        path.write_text("[defect]\nrecipe = Mg:1\n")
        assert MigrationRunConfig.from_inp_file(str(path)).slurm is None


class TestSubmitNeedsSections:
    def test_without_slurm(self, tree, caplog):
        _write_inp(tree["inp"], tree["out"], tree["db"], tree["tmp"], None)
        assert _submit(tree) == 1
        assert "[slurm]" in caplog.text

    def test_without_database(self, tree, caplog):
        tree["inp"].write_text(tree["inp"].read_text().replace("enabled = true",
                                                               "enabled = false"))
        assert _submit(tree) == 1
        assert "[database]" in caplog.text

    def test_vasp_module_required(self, tree, fake_slurm, caplog):
        _write_inp(tree["inp"], tree["out"], tree["db"], tree["tmp"],
                   _slurm_section(tree["venv"], vasp_module=None))
        assert "vasp_module =" not in tree["inp"].read_text()
        assert _submit(tree) == 1
        assert "vasp_module is empty" in caplog.text
        assert _jobs(fake_slurm) == {}

    def test_unknown_slurm_key_one_line(self, tree, fake_slurm, caplog):
        tree["inp"].write_text(tree["inp"].read_text() + "slurm_tasks = 4\n")
        assert _submit(tree) == 1
        assert "unknown key(s): slurm_tasks" in caplog.text
        assert "Traceback" not in caplog.text
        assert _jobs(fake_slurm) == {}

    def test_unknown_set_name(self, tree, fake_slurm, caplog):
        tree["inp"].write_text(tree["inp"].read_text().replace(
            f"set_name = {SET_NAME}", "set_name = other"))
        assert _submit(tree) == 1
        assert "No training set named 'other'" in caplog.text
        assert _jobs(fake_slurm) == {}


# ---------------------------------------------------------------------------
# Environment checks
# ---------------------------------------------------------------------------

def _env(**kw: str) -> dict:
    values = {"vasp_module": "vasp/6", "vasp_command": "vasp", "venv_path": ""}
    values.update(kw)
    return values


def _report(config: dict, runner: FakeRunner, repo: str = "/repo"):
    return environment_report(config, repo, runner=runner)


class TestEnvironment:
    def test_all_ok(self, tmp_path: Path):
        venv = tmp_path / "my venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "activate").write_text("")
        runner = FakeRunner()
        report = _report(_env(venv_path=str(venv)), runner, repo="/the repo")
        assert report.ok and not report.warnings
        check = runner.python_check()
        assert check.startswith("module purge && module load vasp/6 && ")
        assert f"source {shlex.quote(str(venv) + '/bin/activate')}" in check
        assert "cd / && PYTHONPATH='/the repo' python3 -c" in check
        assert "import vacancy_generator.ml_database.collect_result" in check

    def test_empty_venv_tests_module_python(self):
        runner = FakeRunner()
        report = _report(_env(), runner)
        assert report.ok and not report.warnings
        assert "source" not in runner.python_check()

    def test_no_sbatch_is_error(self):
        report = _report(_env(), FakeRunner(sbatch_ok=False))
        assert any("sbatch" in i.message for i in report.errors)

    def test_unknown_module_is_error(self):
        report = _report(_env(vasp_module="chem/vasp/9"), FakeRunner())
        assert [i.key for i in report.errors] == ["vasp_module"]

    def test_module_version_listed(self):
        runner = FakeRunner(modules=("chem/vasp/6.6.1(default)",))
        assert _report(_env(vasp_module="chem/vasp"), runner).ok

    def test_no_module_command_is_warning(self):
        runner = FakeRunner(module_command=False)
        report = _report(_env(), runner)
        assert report.ok
        assert [i.key for i in report.warnings] == ["vasp_module"]
        assert "module" not in runner.python_check()     # preamble without modules

    def test_placeholder(self):
        report = _report(_env(vasp_module="<vasp_module>"), FakeRunner())
        assert any("placeholder" in i.message for i in report.errors)

    def test_venv_without_activate(self, tmp_path: Path):
        report = _report(_env(venv_path=str(tmp_path)), FakeRunner())
        assert any("bin/activate" in i.message for i in report.errors)

    def test_job_python_cannot_import(self, tmp_path: Path):
        report = _report(_env(), FakeRunner(python_ok=False))
        error = next(i for i in report.errors if i.key == "venv_path")
        assert "No module named 'h5py'" in error.message

    def test_real_preamble_without_module(self, tmp_path: Path):
        """The python check for real (no module command here: run through bash)."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "python3").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
        (bin_dir / "python3").chmod(0o755)
        calls = []

        def runner(cmd, **kw):
            calls.append(cmd)
            if cmd[:2] == ["sbatch", "--version"]:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "module -t avail" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 127, "", "module: not found")
            env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
            kw.pop("check", None)
            return subprocess.run(["bash", "-c", cmd[2]], env=env, check=False, **kw)

        assert _report(_env(), runner, repo=str(REPO)).ok
        assert not _report(_env(), runner, repo=str(tmp_path)).ok   # package not found

    def test_failure_stops_before_any_submission(self, tree, fake_slurm, caplog):
        assert _submit(tree, runner=FakeRunner(modules=())) == 1
        assert "Nothing was submitted" in caplog.text
        assert _jobs(fake_slurm) == {}
        assert all(row["slurm_job_id"] is None for row in _rows(tree["db"]))
        assert not any((d / JOB_SCRIPT).exists() for d in tree["dirs"])


# ---------------------------------------------------------------------------
# Job script
# ---------------------------------------------------------------------------

def _config(calc_dir: Path, **kw) -> MLConfiguration:
    values = {"configuration_id": 7, "training_set_id": 2, "config_index": 3,
              "calculation_dir": str(calc_dir), "status": "pending",
              "structure_hdf5": b"", "structure_hash": "h", "calculated_at": None}
    values.update(kw)
    return MLConfiguration(**values)


def _script(calc_dir: Path, db_path: str = "/data/ml.db", venv: str = "",
            **slurm_kw) -> str:
    slurm = SlurmSetup(vasp_module="chem/vasp/6.6.1", slurm_ntasks=96,
                       slurm_time_single_point="03:00:00", venv_path=venv, **slurm_kw)
    return render_job_script(slurm, config=_config(calc_dir), db_path=Path(db_path))


def _run_script(tmp_path: Path, script: str, bin_dir: Path) -> subprocess.CompletedProcess:
    path = tmp_path / "job.sh"
    path.write_text(script)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    env.pop("PYTHONPATH", None)
    return subprocess.run(["bash", str(path)], env=env, capture_output=True, text=True,
                          timeout=120, check=False)


def _fake_bin(tmp_path: Path, **fakes: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in {"module": "exit 0", **fakes}.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    return bin_dir


def _calc_dir(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    calc = root / "calc"
    calc.mkdir(parents=True)
    for name in ("INCAR", "POTCAR", "KPOINTS"):
        (root / name).write_text(name)
        (calc / name).symlink_to(Path("..") / name)
    (calc / "POSCAR").write_text("poscar")
    return calc


class TestJobScript:
    def test_placeholders_filled(self, tmp_path: Path):
        script = _script(tmp_path)
        assert not re.search(r"\{[a-z_]+\}", script)
        assert script.startswith("#!/bin/bash\n")
        for line in ("#SBATCH --job-name=vasp_sp_s2_c7", "#SBATCH --nodes=1",
                     "#SBATCH --ntasks-per-node=96", "#SBATCH --time=03:00:00",
                     "#SBATCH --mem-per-cpu=2000M", "#SBATCH --no-requeue",
                     f"#SBATCH --output={tmp_path}/single_point.%j.out",
                     f"#SBATCH --error={tmp_path}/single_point.%j.err",
                     "module load chem/vasp/6.6.1",
                     f"export PYTHONPATH={shlex.quote(str(REPO))}",
                     f"cd {shlex.quote(str(tmp_path))} || exit 1",
                     "vasp > vasp.log 2>&1", "VASP_EXIT=$?"):
            assert line in script.splitlines(), line
        assert "#SBATCH --mail" not in script
        assert "#SBATCH --hold" not in script            # held by sbatch --hold only
        assert "STOPCAR after" not in script            # no soft stop

    def test_collect_line(self, tmp_path: Path):
        script = _script(tmp_path)
        collect = script[script.index("python3 -m vacancy_generator.ml_database"
                                      ".collect_result"):]
        assert f"--calc-dir {shlex.quote(str(tmp_path))}" in collect
        assert "--db-path /data/ml.db" in collect
        assert "--vasp-exit $VASP_EXIT" in collect

    def test_mail(self, tmp_path: Path):
        script = _script(tmp_path, email="a@b.c")
        assert "#SBATCH --mail-type=END,FAIL" in script
        assert "#SBATCH --mail-user=a@b.c" in script

    def test_staged_inputs_not_removed(self, tmp_path: Path):
        rm_line = next(ln for ln in _script(tmp_path).splitlines()
                       if ln.startswith("rm -f"))
        removed = set(rm_line.split()[2:])
        assert {"OUTCAR", "WAVECAR", "vasprun.xml", "STOPCAR"} <= removed
        assert not removed & {"INCAR", "POTCAR", "KPOINTS", "POSCAR"}

    @pytest.mark.parametrize("vasp_exit, expected", [(0, 0), (3, 3)])
    def test_script_runs(self, tmp_path: Path, vasp_exit: int, expected: int):
        """Run the generated script with fake module / vasp / python3."""
        calc = _calc_dir(tmp_path)
        for stale in ("OUTCAR", "WAVECAR", "CHGCAR"):
            (calc / stale).write_text("old")
        bin_dir = _fake_bin(
            tmp_path,
            vasp=f"ls > vasp_saw.txt\necho new > OUTCAR\nexit {vasp_exit}",
            python3=f'printf "%s\\n" "$@" > "{tmp_path}/collect_args.txt"\nexit 0')
        proc = _run_script(tmp_path, _script(calc), bin_dir)
        assert proc.returncode == expected, proc.stderr
        saw = (calc / "vasp_saw.txt").read_text().split()
        assert "WAVECAR" not in saw and "CHGCAR" not in saw     # stale outputs gone
        assert {"INCAR", "POTCAR", "KPOINTS", "POSCAR"} <= set(saw)
        for name in ("INCAR", "POTCAR", "KPOINTS"):
            assert (calc / name).is_symlink() and (calc / name).read_text() == name
        args = (tmp_path / "collect_args.txt").read_text().splitlines()
        assert args[:2] == ["-m", "vacancy_generator.ml_database.collect_result"]
        assert args[args.index("--vasp-exit") + 1] == str(vasp_exit)
        assert args[args.index("--calc-dir") + 1] == str(calc)

    def test_quoting_with_spaces(self, tmp_path: Path):
        """db path, venv and repo root with a space survive the script."""
        calc = _calc_dir(tmp_path)
        db_dir = tmp_path / "my db's dir"
        venv = tmp_path / "my venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "activate").write_text(f'touch "{tmp_path}/activated"\n')
        bin_dir = _fake_bin(
            tmp_path, vasp="exit 0",
            python3=('printf "%s\\n" "$@" > "' + str(tmp_path) + '/collect_args.txt"\n'
                     'echo "$PYTHONPATH" > "' + str(tmp_path) + '/pythonpath.txt"'))
        script = _script(calc, db_path=str(db_dir / "ml.db"), venv=str(venv))
        spaced_repo = "/opt/my repo"
        script = script.replace(f"export PYTHONPATH={shlex.quote(str(REPO))}",
                                f"export PYTHONPATH={shlex.quote(spaced_repo)}")
        proc = _run_script(tmp_path, script, bin_dir)
        assert proc.returncode == 0, proc.stderr
        assert (tmp_path / "activated").exists()
        args = (tmp_path / "collect_args.txt").read_text().splitlines()
        assert args[args.index("--db-path") + 1] == str(db_dir / "ml.db")
        assert (tmp_path / "pythonpath.txt").read_text().strip() == spaced_repo

    def test_real_python_collects_into_db(self, nise, tmp_path: Path):
        """The generated script with the real python interpreter: the row ends
        completed (fake vasp only puts the example OUTCAR in place)."""
        config = _configs(nise["db"], "nise")[0]
        slurm = SlurmSetup(vasp_module="vasp/6", slurm_time_single_point="00:10:00")
        script = render_job_script(slurm, config=config, db_path=nise["db"])
        bin_dir = _fake_bin(
            tmp_path, vasp=f'cp "{OUTCAR_EXAMPLE}" OUTCAR\nexit 0',
            python3=f'exec "{sys.executable}" "$@"')
        (nise["calc"] / "OUTCAR").write_text("stale")
        proc = _run_script(tmp_path, script, bin_dir)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        row = _rows(nise["db"])[0]
        assert row["status"] == "completed"
        assert row["free_energy_eV"] is not None and row["forces_eV_per_A"] is not None


# ---------------------------------------------------------------------------
# The action table
# ---------------------------------------------------------------------------

class TestAction:
    @pytest.fixture
    def first(self, tree) -> tuple[Path, int]:
        return tree["db"], _configs(tree["db"])[0].configuration_id

    def _set(self, db: Path, cid: int, status: str, job_id: int | None = None) -> None:
        _sql(db, "UPDATE ml_training_configuration SET status = ?, slurm_job_id = ? "
                 "WHERE MLTrainingConfigurationId = ?", (status, job_id, cid))

    def _decide(self, db: Path, cid: int, monkeypatch, slurm_state: str | None = None,
                rerun_failed: bool = False) -> Decision:
        def fake_status(job_id, calc_id):
            if slurm_state is None:
                raise AssertionError("SLURM must not be asked")
            return slurm_state

        monkeypatch.setattr(submit_module, "verified_job_status", fake_status)
        config = next(c for c in _configs(db) if c.configuration_id == cid)
        return _action(config, rerun_failed, db, EMPTY_QUEUE)

    def test_completed(self, first, monkeypatch):
        self._set(*first, "completed", 5)
        assert self._decide(*first, monkeypatch).action == "skip"

    def test_pending_without_job(self, first, monkeypatch):
        assert self._decide(*first, monkeypatch).action == "submit"

    @pytest.mark.parametrize("status", ["pending", "running"])
    @pytest.mark.parametrize("state", ["pending", "running"])
    def test_active_job(self, first, monkeypatch, status, state):
        self._set(*first, status, 5)
        decision = self._decide(*first, monkeypatch, slurm_state=state)
        assert (decision.action, decision.slurm_state) == ("wait", state)

    @pytest.mark.parametrize("state", ["failed", "cancelled", "completed"])
    def test_job_ended_without_result(self, first, monkeypatch, state):
        self._set(*first, "pending", 5)
        assert self._decide(*first, monkeypatch, slurm_state=state).action == "rerun"

    def test_job_ended_with_finished_outcar(self, first, tree, monkeypatch):
        self._set(*first, "running", 5)
        shutil.copy(OUTCAR_EXAMPLE, tree["dirs"][0] / "OUTCAR")
        assert self._decide(*first, monkeypatch, slurm_state="failed").action == "collect"

    def test_unfinished_outcar_is_rerun(self, first, tree, monkeypatch):
        self._set(*first, "running", 5)
        (tree["dirs"][0] / "OUTCAR").write_text("vasp.6.6.1 started, killed\n")
        assert self._decide(*first, monkeypatch, slurm_state="failed").action == "rerun"

    def test_result_collected_meanwhile(self, first, monkeypatch):
        db, cid = first
        self._set(db, cid, "running", 5)
        config = _configs(db)[0]
        self._set(db, cid, "completed", 5)          # collect wrote after the read
        monkeypatch.setattr(submit_module, "verified_job_status", lambda j, c: "completed")
        assert _action(config, False, db, EMPTY_QUEUE).action == "skip"

    def test_state_from_queue_snapshot(self, first, monkeypatch):
        self._set(*first, "pending", 5)
        config = _configs(first[0])[0]
        queue = Queue([submit_module.QueuedJob(5, "x", "R", "None")])
        monkeypatch.setattr(submit_module, "verified_job_status",
                            lambda j, c: pytest.fail("snapshot must be used"))
        decision = _action(config, False, first[0], queue)
        assert (decision.action, decision.slurm_state) == ("wait", "running")

    def test_running_without_job(self, first, monkeypatch):
        self._set(*first, "running")
        assert self._decide(*first, monkeypatch).action == "rerun"

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    def test_failed_without_rerun_flag(self, first, monkeypatch, status):
        self._set(*first, status, 5)
        decision = self._decide(*first, monkeypatch)
        assert (decision.action, decision.status) == ("leave_failed", status)

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    def test_failed_with_rerun_flag(self, first, monkeypatch, status):
        self._set(*first, status, 5)
        decision = self._decide(*first, monkeypatch, slurm_state=status,
                                rerun_failed=True)
        assert decision.action == "rerun"

    def test_failed_with_active_job_waits(self, first, monkeypatch):
        self._set(*first, "failed", 5)
        decision = self._decide(*first, monkeypatch, slurm_state="running",
                                rerun_failed=True)
        assert (decision.action, decision.slurm_state) == ("wait", "running")


# ---------------------------------------------------------------------------
# db_interface: submission columns; folder checks
# ---------------------------------------------------------------------------

class TestSubmissionColumns:
    def test_record_with_reset(self, tree):
        db = tree["db"]
        cid = _configs(db)[0].configuration_id
        _sql(db, "UPDATE ml_training_configuration SET free_energy_eV = 1.5, "
                 "converged = 1, cores = 4, calculated_at = 'x', status = 'failed', "
                 "slurm_job_id = 3 WHERE MLTrainingConfigurationId = ?", (cid,))
        record_submission(db, cid, 4242, "2026-12-22T10:00:00+00:00", reset=True)
        row = _rows(db)[0]
        assert (row["status"], row["slurm_job_id"], row["submitted_at"]) == (
            "pending", 4242, "2026-12-22T10:00:00+00:00")
        assert row["free_energy_eV"] is None and row["converged"] is None
        assert row["cores"] is None and row["calculated_at"] is None

    def test_record_without_reset_keeps_terminal_status(self, tree):
        db = tree["db"]
        cid = _configs(db)[0].configuration_id
        _sql(db, "UPDATE ml_training_configuration SET status = 'completed', "
                 "free_energy_eV = 2.0 WHERE MLTrainingConfigurationId = ?", (cid,))
        record_submission(db, cid, 7, "t")
        row = _rows(db)[0]
        assert (row["status"], row["slurm_job_id"], row["free_energy_eV"]) == (
            "completed", 7, 2.0)

    def test_old_database_is_outdated(self, tmp_path: Path, tree, fake_slurm, caplog):
        schema = tmp_path / "old_schema"
        schema.mkdir()
        for f in sorted(SCHEMA_DIR.glob("*_standalone.sqlite")):
            text = f.read_text(encoding="utf-8")
            text = re.sub(r"\n\s*(slurm_job_id|submitted_at) [^\n]*", "", text)
            text = re.sub(r"\n[^\n]*\nCREATE INDEX idx_ml_training_configuration_slurm"
                          r"\nON [^\n]*\n", "\n", text)
            (schema / f.name).write_text(text, encoding="utf-8")
        old = tmp_path / "old.db"
        create_database(old, schema_dir=schema)
        with pytest.raises(VASPDBError, match="outdated.*slurm_job_id, submitted_at.*"
                                              "before job submission"):
            check_database(old)
        tree["inp"].write_text(tree["inp"].read_text().replace(str(tree["db"]), str(old)))
        assert _submit(tree) == 1
        assert "outdated" in caplog.text
        assert _jobs(fake_slurm) == {}


class TestFolderProblems:
    def test_ok(self, tree):
        assert folder_problems(_configs(tree["db"]), False) == []

    def test_broken_kpoints_link(self, tree, fake_slurm, caplog):
        (tree["out"] / "KPOINTS").unlink()             # every folder links to it
        problems = folder_problems(_configs(tree["db"]), False)
        assert problems and all("KPOINTS links to the missing file" in p
                                for p in problems)
        assert _submit(tree) == 1
        assert "KSPACING default" in caplog.text
        assert _jobs(fake_slurm) == {}

    def test_space_in_calc_dir(self, tree):
        configs = [dataclass_replace(c, calculation_dir=c.calculation_dir + " x")
                   for c in _configs(tree["db"])[:1]]
        assert "whitespace" in folder_problems(configs, False)[0]

    def test_missing_folder_stops_before_submission(self, tree, fake_slurm, caplog):
        shutil.rmtree(tree["dirs"][1])
        assert _submit(tree) == 1
        assert "not found" in caplog.text
        assert _jobs(fake_slurm) == {}

    def test_missing_staged_input(self, tree, fake_slurm, caplog):
        (tree["dirs"][0] / "INCAR").unlink()
        assert _submit(tree) == 1
        assert "missing INCAR" in caplog.text
        assert _jobs(fake_slurm) == {}


def dataclass_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


# ---------------------------------------------------------------------------
# Submitting (fake SLURM on PATH)
# ---------------------------------------------------------------------------

class TestSubmit:
    def test_end_to_end(self, tree, fake_slurm, capsys):
        n = len(tree["dirs"])
        assert n >= 4
        assert _submit(tree) == 0
        rows = _rows(tree["db"])
        jobs = _jobs(fake_slurm)
        assert len(jobs) == n
        assert [r["slurm_job_id"] for r in rows] == list(range(1001, 1001 + n))
        set_id = rows[0]["MLTrainingSetId"]
        for row in rows:
            assert row["status"] == "pending" and row["submitted_at"]
            job = jobs[str(row["slurm_job_id"])]
            assert job["held_at_submit"] and job["released"]   # hold -> record -> release
            assert job["name"] == f"vasp_sp_s{set_id}_c{row['MLTrainingConfigurationId']}"
            script = Path(row["calculation_dir"]) / JOB_SCRIPT
            assert job["script"] == str(script)
            text = script.read_text()
            assert f"--calc-dir {shlex.quote(row['calculation_dir'])}" in text
            assert f"--db-path {shlex.quote(str(tree['db'].resolve()))}" in text
            assert "module load vasp/6" in text
            assert f"source {shlex.quote(str(tree['venv']) + '/bin/activate')}" in text
        out = capsys.readouterr().out
        assert re.search(rf"submitted now\s+{n}\b", out)

        # A second call submits nothing: every job is still queued
        assert _submit(tree) == 0
        assert len(_jobs(fake_slurm)) == n
        assert re.search(rf"pending in SLURM \(queued\)\s+{n}\b", capsys.readouterr().out)

    def test_lock_blocks_second_call(self, tree, fake_slurm, caplog):
        lock = tree["db"].resolve().with_name(tree["db"].name + LOCK_SUFFIX)
        with open(lock, "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)     # an overlapping call
            assert _submit(tree) == 1
            assert "another submit is running" in caplog.text
            assert _jobs(fake_slurm) == {}
            assert _submit(tree, "--dry-run") == 0               # read-only: no lock
        assert _submit(tree) == 0                               # lock released
        assert len(_jobs(fake_slurm)) == len(tree["dirs"])

    def test_max_jobs_cap_with_none_active(self, tree, fake_slurm, capsys):
        n = len(tree["dirs"])
        assert n >= 6
        assert _submit(tree, "--max-jobs", "2") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:2] == [1001, 1002] and ids[2:] == [None] * (n - 2)
        out = capsys.readouterr().out
        assert re.search(rf"left to submit\s+{n - 2}\s+\(.*top the queue up to 2\)", out)
        assert "queue cap (--max-jobs) 2: 0 active, 2 free, 2 submitted now" in out

    def test_max_jobs_tops_up_with_some_active(self, tree, fake_slurm, capsys):
        n = len(tree["dirs"])
        assert _submit(tree, "--max-jobs", "2") == 0
        # 1001 finished and was collected by its job: one slot is free again
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'completed' "
                         "WHERE slurm_job_id = 1001")
        _set_job_state(fake_slurm, 1001, "CD")
        capsys.readouterr()
        assert _submit(tree, "--max-jobs", "2") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:3] == [1001, 1002, 1003] and ids[3:] == [None] * (n - 3)
        out = capsys.readouterr().out
        assert "queue cap (--max-jobs) 2: 1 active, 1 free, 1 submitted now" in out
        assert re.search(rf"left to submit\s+{n - 3}\b", out)
        # A larger cap tops the queue up to it
        assert _submit(tree, "--max-jobs", "4") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:5] == [1001, 1002, 1003, 1004, 1005]
        assert ids[5:] == [None] * (n - 5)
        assert "4: 2 active, 2 free, 2 submitted now" in capsys.readouterr().out

    def test_max_jobs_reached_submits_nothing(self, tree, fake_slurm, capsys):
        n = len(tree["dirs"])
        assert _submit(tree, "--max-jobs", "3") == 0
        _set_job_state(fake_slurm, 1002, "R")            # running counts as well
        capsys.readouterr()
        for cap in ("3", "2"):                           # active == N and active > N
            assert _submit(tree, "--max-jobs", cap) == 0
            assert len(_jobs(fake_slurm)) == 3
            out = capsys.readouterr().out
            assert f"queue cap (--max-jobs) {cap}: 3 active, 0 free, 0 submitted now" in out
            assert re.search(rf"left to submit\s+{n - 3}\b", out)

    def test_max_jobs_counts_queued_unrecorded_job(self, tree, fake_slurm, capsys):
        """A held job of an interrupted call, recorded now from the queue, takes a slot."""
        config = _configs(tree["db"])[0]
        script = Path(config.calculation_dir) / JOB_SCRIPT
        script.write_text(render_job_script(SlurmSetup(vasp_module="vasp/6"),
                                            config=config, db_path=tree["db"].resolve()))
        orphan = _submit_held(script)                    # 1001, never recorded
        assert _submit(tree, "--max-jobs", "2") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:2] == [orphan, 1002] and set(ids[2:]) == {None}
        assert _jobs(fake_slurm)[str(orphan)]["released"]
        out = capsys.readouterr().out
        assert "2: 1 active, 1 free, 1 submitted now" in out
        assert re.search(r"queued job recorded now\s+1\b", out)

    def test_max_jobs_counts_released_held_job(self, tree, fake_slurm, monkeypatch,
                                               capsys):
        monkeypatch.setenv("FAKE_SCONTROL_FAIL", "1")
        assert _submit(tree, "--max-jobs", "1") == 1     # 1001 recorded, still held
        monkeypatch.delenv("FAKE_SCONTROL_FAIL")
        capsys.readouterr()
        assert _submit(tree, "--max-jobs", "2") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:2] == [1001, 1002] and set(ids[2:]) == {None}
        assert _jobs(fake_slurm)["1001"]["released"]
        out = capsys.readouterr().out
        assert re.search(r"pending in SLURM \(queued\)\s+1\s+\(1 released now\)", out)
        assert "2: 1 active, 1 free, 1 submitted now" in out

    def test_max_jobs_counts_reruns(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "2") == 0
        _set_job_state(fake_slurm, 1001, "TO")           # ended without result: rerun
        capsys.readouterr()
        assert _submit(tree, "--max-jobs", "2") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:2] == [1003, 1002] and set(ids[2:]) == {None}
        out = capsys.readouterr().out
        assert re.search(r"submitted now\s+1\s+\(1 of them reruns\)", out)
        assert "2: 1 active, 1 free, 1 submitted now" in out

    def test_max_jobs_counts_failed_reruns(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "1") == 0
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'failed' "
                         "WHERE slurm_job_id = 1001")
        _set_job_state(fake_slurm, 1001, "F")
        assert _submit(tree, "--rerun-failed", "--max-jobs", "1") == 0
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[0] == 1002 and set(ids[1:]) == {None}

    def test_no_cap_without_max_jobs(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "2") == 0
        capsys.readouterr()
        assert _submit(tree) == 0
        assert None not in [r["slurm_job_id"] for r in _rows(tree["db"])]
        out = capsys.readouterr().out
        assert "queue cap" not in out
        assert re.search(r"left to submit\s+0\b", out)

    def test_max_jobs_dry_run(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "3") == 0
        before = [dict(r) for r in _rows(tree["db"])]
        jobs_before = _jobs(fake_slurm)
        capsys.readouterr()
        assert _submit(tree, "--dry-run", "--max-jobs", "5") == 0
        assert [dict(r) for r in _rows(tree["db"])] == before
        assert _jobs(fake_slurm) == jobs_before
        out = capsys.readouterr().out
        assert "queue cap (--max-jobs) 5: 3 active, 2 free, 2 would be submitted" in out
        assert re.search(r"would be submitted now \(dry run\)\s+2\b", out)
        assert re.search(rf"left to submit\s+{len(before) - 5}\b", out)

    def test_max_jobs_must_be_positive(self, tree):
        with pytest.raises(SystemExit):
            _submit(tree, "--max-jobs", "0")

    def test_dry_run(self, tree, fake_slurm, capsys, caplog):
        caplog.set_level(logging.INFO)
        n = len(tree["dirs"])
        before = [dict(r) for r in _rows(tree["db"])]
        assert _submit(tree, "--dry-run") == 0
        assert not fake_slurm.exists()                   # sbatch never ran
        assert [dict(r) for r in _rows(tree["db"])] == before
        assert not any((d / JOB_SCRIPT).exists() for d in tree["dirs"])
        assert re.search(rf"would be submitted now \(dry run\)\s+{n}\b",
                         capsys.readouterr().out)
        assert "#SBATCH --job-name" in caplog.text       # the first script is shown

    def test_dry_run_with_ended_jobs_changes_nothing(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "2") == 0
        _set_job_state(fake_slurm, 1001, "TO")                       # rerun
        _set_job_state(fake_slurm, 1002, "CD")                       # collect
        shutil.copy(OUTCAR_EXAMPLE, Path(_rows(tree["db"])[1]["calculation_dir"])
                    / "OUTCAR")
        before = [dict(r) for r in _rows(tree["db"])]
        jobs_before = _jobs(fake_slurm)
        capsys.readouterr()
        assert _submit(tree, "--dry-run") == 0
        assert [dict(r) for r in _rows(tree["db"])] == before
        assert _jobs(fake_slurm) == jobs_before
        out = capsys.readouterr().out
        assert re.search(r"collected now \(dry run\)\s+1\b", out)
        assert re.search(rf"would be submitted now \(dry run\)\s+{len(before) - 1}\s+"
                         r"\(1 of them reruns\)", out)

    def test_sbatch_error_mid_run(self, tree, fake_slurm, monkeypatch, capsys):
        rows = _rows(tree["db"])
        failing = Path(rows[2]["calculation_dir"]).name
        monkeypatch.setenv("FAKE_SBATCH_FAIL", re.escape(failing) + "/")
        assert _submit(tree) == 1
        ids = [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert ids[:2] == [1001, 1002]
        assert ids[2:] == [None] * (len(ids) - 2)
        out = capsys.readouterr().out
        assert "Stopped: submitting" in out and "2 job(s) were submitted" in out
        assert "QOSMaxSubmitJobPerUserLimit" in out
        monkeypatch.delenv("FAKE_SBATCH_FAIL")
        assert _submit(tree) == 0
        assert None not in [r["slurm_job_id"] for r in _rows(tree["db"])]
        assert len(_jobs(fake_slurm)) == len(ids)

    def test_sbatch_failure_on_rerun_keeps_old_result(self, tree, fake_slurm,
                                                      monkeypatch):
        assert _submit(tree, "--max-jobs", "1") == 0
        first = _rows(tree["db"])[0]
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'failed', "
                         "free_energy_eV = -1.0, calculated_at = 't' "
                         "WHERE MLTrainingConfigurationId = ?",
             (first["MLTrainingConfigurationId"],))
        _set_job_state(fake_slurm, 1001, "F")
        monkeypatch.setenv("FAKE_SBATCH_FAIL", ".")              # e.g. job limit
        assert _submit(tree, "--rerun-failed") == 1
        row = _rows(tree["db"])[0]
        assert (row["status"], row["free_energy_eV"], row["slurm_job_id"],
                row["calculated_at"]) == ("failed", -1.0, 1001, "t")

    def test_record_failure_cancels_job(self, tree, fake_slurm, monkeypatch, capsys):
        def locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(submit_module, "record_submission", locked)
        assert _submit(tree) == 1
        jobs = _jobs(fake_slurm)
        assert list(jobs) == ["1001"] and jobs["1001"]["state"] == "CA"
        out = capsys.readouterr().out
        assert "database is locked" in out and "job 1001 was cancelled again" in out
        assert _rows(tree["db"])[0]["slurm_job_id"] is None

    def test_crash_after_sbatch_is_recorded_next_call(self, tree, fake_slurm, capsys):
        """An earlier call got as far as sbatch --hold, then died: the next call
        records the queued job by its name and releases it, no second submission."""
        config = _configs(tree["db"])[0]
        slurm = SlurmSetup(vasp_module="vasp/6")
        script = Path(config.calculation_dir) / JOB_SCRIPT
        script.write_text(render_job_script(slurm, config=config,
                                            db_path=tree["db"].resolve()))
        orphan = _submit_held(script)                    # never recorded
        assert _rows(tree["db"])[0]["slurm_job_id"] is None
        assert _submit(tree) == 0
        rows = _rows(tree["db"])
        assert rows[0]["slurm_job_id"] == orphan and rows[0]["submitted_at"]
        jobs = _jobs(fake_slurm)
        assert len(jobs) == len(rows)                    # nothing submitted twice
        assert jobs[str(orphan)]["released"]
        assert re.search(r"queued job recorded now\s+1\b", capsys.readouterr().out)

    def test_release_failure_then_next_call_releases(self, tree, fake_slurm,
                                                     monkeypatch, capsys):
        monkeypatch.setenv("FAKE_SCONTROL_FAIL", "1")
        assert _submit(tree, "--max-jobs", "1") == 1
        out = capsys.readouterr().out
        assert "scontrol release 1001" in out
        assert _rows(tree["db"])[0]["slurm_job_id"] == 1001       # recorded
        monkeypatch.delenv("FAKE_SCONTROL_FAIL")
        assert _submit(tree, "--max-jobs", "1") == 0
        assert _jobs(fake_slurm)["1001"]["released"]
        assert re.search(r"pending in SLURM \(queued\)\s+1\s+\(1 released now\)",
                         capsys.readouterr().out)

    def test_pending_to_running(self, tree, fake_slurm, capsys):
        assert _submit(tree, "--max-jobs", "1") == 0
        _set_job_state(fake_slurm, 1001, "R")
        capsys.readouterr()
        assert _submit(tree, "--max-jobs", "2") == 0
        rows = _rows(tree["db"])
        assert rows[0]["status"] == "running" and rows[0]["slurm_job_id"] == 1001
        assert rows[1]["slurm_job_id"] == 1002
        out = capsys.readouterr().out
        assert re.search(r"running in SLURM\s+1\s+\(1 set to 'running' now\)", out)

    def test_job_ended_without_result_is_resubmitted(self, tree, fake_slurm):
        assert _submit(tree, "--max-jobs", "1") == 0
        _set_job_state(fake_slurm, 1001, "TO")          # timeout, no OUTCAR
        assert _submit(tree, "--max-jobs", "1") == 0
        rows = _rows(tree["db"])
        assert rows[0]["slurm_job_id"] == 1002 and rows[0]["status"] == "pending"
        assert rows[1]["slurm_job_id"] is None           # the cap counted the rerun

    def test_ended_job_with_finished_outcar_is_collected(self, nise, fake_slurm,
                                                         monkeypatch, capsys):
        """The job ended before its collect wrote: collected, not resubmitted."""
        args = [str(nise["inp"])]
        assert run(args, runner=FakeRunner()) == 0
        assert _rows(nise["db"])[0]["slurm_job_id"] == 1001
        _set_job_state(fake_slurm, 1001, "CD")
        shutil.copy(OUTCAR_EXAMPLE, nise["calc"] / "OUTCAR")
        capsys.readouterr()
        assert run(args, runner=FakeRunner()) == 0
        row = _rows(nise["db"])[0]
        assert row["status"] == "completed" and row["free_energy_eV"] is not None
        assert list(_jobs(fake_slurm)) == ["1001"]       # no new job
        assert (nise["calc"] / "OUTCAR").exists()
        assert re.search(r"collected now\s+1\s+\(1 completed, 0 failed\)",
                         capsys.readouterr().out)

    def test_failed_rerun_only_with_flag(self, tree, fake_slurm, capsys):
        assert _submit(tree) == 0
        n = len(tree["dirs"])
        first = _rows(tree["db"])[0]
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'failed', "
                         "free_energy_eV = -1.0 WHERE MLTrainingConfigurationId = ?",
             (first["MLTrainingConfigurationId"],))
        _set_job_state(fake_slurm, first["slurm_job_id"], "F")
        capsys.readouterr()
        assert _submit(tree) == 0
        assert _rows(tree["db"])[0]["slurm_job_id"] == first["slurm_job_id"]
        assert re.search(r"failed\s+1\s+\(not resubmitted", capsys.readouterr().out)
        assert _submit(tree, "--rerun-failed") == 0
        row = _rows(tree["db"])[0]
        assert row["slurm_job_id"] == 1001 + n and row["status"] == "pending"
        assert row["free_energy_eV"] is None

    def test_failed_with_queued_job_waits(self, tree, fake_slurm):
        assert _submit(tree, "--max-jobs", "1") == 0
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'failed' "
                         "WHERE slurm_job_id = 1001")
        _set_job_state(fake_slurm, 1001, "R")            # still completing
        assert _submit(tree, "--rerun-failed", "--max-jobs", "2") == 0
        assert _rows(tree["db"])[0]["slurm_job_id"] == 1001
        assert _rows(tree["db"])[1]["slurm_job_id"] == 1002

    def test_completed_skipped(self, tree, fake_slurm):
        cid = _configs(tree["db"])[0].configuration_id
        _sql(tree["db"], "UPDATE ml_training_configuration SET status = 'completed' "
                         "WHERE MLTrainingConfigurationId = ?", (cid,))
        assert _submit(tree) == 0
        rows = _rows(tree["db"])
        assert rows[0]["slurm_job_id"] is None and rows[0]["status"] == "completed"
        assert not (Path(rows[0]["calculation_dir"]) / JOB_SCRIPT).exists()

    def test_unknown_job_state_stops(self, tree, fake_slurm, caplog, capsys):
        cid = _configs(tree["db"])[0].configuration_id
        _sql(tree["db"], "UPDATE ml_training_configuration SET slurm_job_id = 999 "
                         "WHERE MLTrainingConfigurationId = ?", (cid,))
        assert _submit(tree) == 1
        assert _jobs(fake_slurm) == {}
        assert "UPDATE ml_training_configuration SET status = 'cancelled'" in caplog.text
        assert "dft_calculations" not in caplog.text
        assert "not checked (stopped)" in capsys.readouterr().out

    def test_db_error_in_loop_prints_summary(self, tree, fake_slurm, monkeypatch,
                                             capsys):
        def broken(*args, **kwargs):
            raise VASPDBError("disk I/O error")

        monkeypatch.setattr(submit_module, "get_configuration", broken)
        assert _submit(tree) == 1
        out = capsys.readouterr().out
        assert "Stopped: disk I/O error" in out and "not checked (stopped)" in out

    def test_submit_error_type(self, tree, fake_slurm, monkeypatch, capsys):
        def boom(script_path):
            raise SlurmError("sbatch failed (exit 1): down")

        monkeypatch.setattr(submit_module, "_submit_held", boom)
        assert _submit(tree) == 1
        assert all(r["slurm_job_id"] is None for r in _rows(tree["db"]))
        assert "down" in capsys.readouterr().out
