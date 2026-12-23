# Copied/adapted from vasp_pipeline/core/precheck.py (convergence_calcs, commit c595414,
# 2026-12-22): Issue, PrecheckReport, ReportBuilder, check_venv_path, check_venv,
# _run, _module_listed, _no_module_command, check_vasp_module, check_sbatch,
# check_venv_packages (here: check_job_python); _PLACEHOLDER_RE / _ENV_KEYS of
# check_placeholders.
# Changes:
#   - config is the [slurm] section as a dict (dataclasses.asdict(SlurmSetup)), same
#     key names; no pipeline stages, so the `_stages(b)` guards are gone
#   - check_sbatch: an error instead of a warning (submit needs sbatch); messages say
#     "nothing was submitted" in the submit's words
#   - check_vasp_module: an empty vasp_module is an error here (submit needs it)
#   - check_venv_packages -> check_job_python: instead of find_spec of a package list
#     in the venv python, the job's own preamble is run (module purge / load, venv
#     activation, PYTHONPATH = repo root) and its python3 must import
#     vacancy_generator.ml_database.collect_result; any failure is an error. With an
#     empty venv_path this tests the module's python3.
#   - check_vasp_module records in facts whether there is a `module` command
#   - check_placeholders reduced to the environment keys
#   - environment_report(): the checks submit runs, in this order
"""
Environment checks before the single-point jobs are submitted (login node).

    environment_report(slurm)   -> PrecheckReport (errors block every submission)

Checked: no <...> placeholder left in vasp_module / vasp_command / venv_path; sbatch
runs; every module of vasp_module is known to `module avail` (a warning only when
there is no `module` command, e.g. on a workstation); a non-empty venv_path has
bin/activate; and the job's preamble (module purge / load, venv activation,
PYTHONPATH) gives a python3 that imports collect_result with numpy, pymatgen and h5py.
Every check collects issues instead of raising.
"""

from __future__ import annotations

import logging
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger(__name__)

Level = Literal["error", "warning"]
Runner = Callable[..., subprocess.CompletedProcess]

# An unfilled <...> placeholder from the example input file.
_PLACEHOLDER_RE = re.compile(r"<[^<>]*>")
# Keys written into the job scripts that must not stay <...> placeholders
_ENV_KEYS: tuple[str, ...] = ("vasp_module", "vasp_command", "venv_path")

# What the job's python3 runs after VASP (imports numpy, pymatgen, h5py)
_JOB_MODULE = "vacancy_generator.ml_database.collect_result"

_ENV_TIMEOUT_S = 30
_IMPORT_TIMEOUT_S = 120     # importing pymatgen on a busy login node takes a while


# ── Report ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Issue:
    """One problem of the input: what is wrong and how to fix it."""
    level: Level
    key: str | None          # input keyword concerned (None = general)
    message: str

    def format(self) -> str:
        where = f"[{self.key}] " if self.key else ""
        return f"{self.level.upper():<7} {where}{self.message}"


@dataclass(frozen=True)
class PrecheckReport:
    """All issues found by the checks, errors first in the order they were found."""
    issues: tuple[Issue, ...] = ()

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.level == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.level == "warning")

    @property
    def ok(self) -> bool:
        """True when there is no error (warnings allowed)."""
        return not self.errors

    def format(self) -> str:
        """Human-readable report: a summary line, then one line per issue."""
        n_err, n_warn = len(self.errors), len(self.warnings)
        if self.ok:
            head = f"Environment check passed ({n_warn} warning{'s' * (n_warn != 1)})."
        else:
            head = (f"Environment check failed: {n_err} error{'s' * (n_err != 1)}, "
                    f"{n_warn} warning{'s' * (n_warn != 1)} — nothing was submitted.")
        lines = [head] + [f"  {i.format()}" for i in (*self.errors, *self.warnings)]
        return "\n".join(lines)


@dataclass
class ReportBuilder:
    """Collects issues; facts: repo_dir, module_command (False: none here)."""
    issues: list[Issue] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def error(self, key: str | None, message: str) -> None:
        self.issues.append(Issue("error", key, message))

    def warning(self, key: str | None, message: str) -> None:
        self.issues.append(Issue("warning", key, message))

    def has_error(self, *keys: str) -> bool:
        """True when one of `keys` already has an error."""
        return any(i.level == "error" and i.key in keys for i in self.issues)

    def build(self) -> PrecheckReport:
        return PrecheckReport(tuple(self.issues))


# ── Static ────────────────────────────────────────────────────────────────────

def check_placeholders(config: dict[str, Any], b: ReportBuilder) -> None:
    """No <...> placeholder of the example input left in the environment keys."""
    for key in _ENV_KEYS:
        if _PLACEHOLDER_RE.search(str(config.get(key) or "")):
            b.error(key, f"{key} = {config[key]!r} is still a placeholder — set it "
                         "under [slurm].")


def check_venv_path(venv_path: str | Path) -> None:
    """Raise ValueError when a non-empty venv_path has no bin/activate."""
    if not str(venv_path):
        return
    activate = Path(venv_path) / "bin" / "activate"
    if not activate.is_file():
        raise ValueError(
            f"venv_path '{venv_path}' does not contain bin/activate — "
            "check the path under [slurm] (create it with python_dependencies/)."
        )


def check_venv(config: dict[str, Any], b: ReportBuilder) -> None:
    """A non-empty venv_path must contain bin/activate."""
    if b.has_error("venv_path"):
        return
    try:
        check_venv_path(config["venv_path"])
    except ValueError as exc:
        b.error("venv_path", str(exc))


# ── Environment ───────────────────────────────────────────────────────────────

def _run(runner: Runner, cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    return runner(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _module_listed(module: str, output: str) -> bool:
    """`module -t avail` output lists `module` (or a version of it)."""
    for line in output.splitlines():
        # strip markers such as (default), (D), (L), (D:L)
        name = re.sub(r"\s*\([^)]*\)$", "", line.strip()).rstrip("/")
        if name == module or name.startswith(module + "/"):
            return True
    return False


def _no_module_command(proc: subprocess.CompletedProcess, output: str) -> bool:
    return proc.returncode == 127 or bool(
        re.search(r"\bmodule: (command )?not found", output))


def check_vasp_module(config: dict[str, Any], b: ReportBuilder, runner: Runner) -> None:
    """
    Every module of vasp_module (the job scripts run `module load <vasp_module>`, so
    several space-separated modules are allowed) is known to `module avail` (Lmod
    prints to stderr).
    """
    if b.has_error("vasp_module"):
        return
    try:
        modules = shlex.split(str(config["vasp_module"]))
    except ValueError as exc:
        b.error("vasp_module", f"vasp_module = {config['vasp_module']!r}: {exc}.")
        return
    if not modules:
        b.error("vasp_module", "vasp_module is empty — set it under [slurm], e.g. "
                               "vasp_module = chem/vasp/6.6.1.")
        return
    for module in modules:
        cmd = ["bash", "-lc", f"module -t avail {shlex.quote(module)}"]
        try:
            proc = _run(runner, cmd, _ENV_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            b.warning("vasp_module", f"could not check vasp_module "
                                     f"({type(exc).__name__}: {exc}).")
            return
        output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if _no_module_command(proc, output):
            b.facts["module_command"] = False
            b.warning("vasp_module", "could not check vasp_module: no `module` command "
                                     "here (run the check on the cluster login node).")
            return
        if not _module_listed(module, output):
            b.error("vasp_module", f"module {module!r} of vasp_module is not found by "
                                   "`module avail` — check the name with `module avail "
                                   "vasp`.")


def check_sbatch(config: dict[str, Any], b: ReportBuilder, runner: Runner) -> None:
    """sbatch is available (otherwise jobs cannot be submitted from here)."""
    try:
        proc = _run(runner, ["sbatch", "--version"], _ENV_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        b.error(None, f"could not run sbatch ({type(exc).__name__}) — jobs cannot be "
                      "submitted from this machine (submit on the cluster login node).")
        return
    if proc.returncode != 0:
        b.error(None, f"`sbatch --version` failed (exit {proc.returncode}) — jobs "
                      "cannot be submitted from this machine.")


def job_preamble(config: dict[str, Any], *, module_command: bool = True) -> list[str]:
    """
    The shell steps of the job script before VASP, as one list: module purge / load
    (left out without a `module` command), venv activation (left out with an empty
    venv_path).
    """
    steps: list[str] = []
    if module_command:
        modules = shlex.split(str(config["vasp_module"]))
        steps += ["module purge", "module load " + " ".join(map(shlex.quote, modules))]
    if str(config["venv_path"]):
        steps.append("source " + shlex.quote(f"{config['venv_path']}/bin/activate"))
    return steps


def check_job_python(config: dict[str, Any], b: ReportBuilder, runner: Runner) -> None:
    """
    The job's python3 imports collect_result: the job's preamble is run for real in a
    login shell, then `PYTHONPATH=<repo root> python3 -c "import ..."`.
    """
    if b.has_error("vasp_module", "venv_path"):
        return
    repo_dir = str(b.facts["repo_dir"])
    steps = job_preamble(config, module_command=b.facts.get("module_command", True))
    # cd /: the job runs in the structure folder, so a package found only through
    # the current directory (python -c puts it on sys.path) must not count
    steps.append(f"cd / && PYTHONPATH={shlex.quote(repo_dir)} python3 -c "
                 + shlex.quote(f"import {_JOB_MODULE}"))
    cmd = ["bash", "-lc", " && ".join(steps)]
    where = ("the venv " + str(config["venv_path"]) if str(config["venv_path"])
             else "the python3 after `module load` (venv_path is empty)")
    try:
        proc = _run(runner, cmd, _IMPORT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        b.error("venv_path", f"could not run the job's python check in {where} "
                             f"({type(exc).__name__}: {exc}).")
        return
    if proc.returncode != 0:
        last = ((proc.stderr or proc.stdout or "").strip().splitlines()
                or ["no error output"])[-1]
        b.error("venv_path", f"the job's python3 ({where}) cannot import {_JOB_MODULE} "
                             f"(needs numpy, pymatgen, h5py): {last.strip()} — install "
                             "the packages, e.g. with python_dependencies/create_venv.sh, "
                             "and set venv_path.")


# ── Public entry point ────────────────────────────────────────────────────────

def environment_report(
    config: dict[str, Any], repo_dir: str | Path, runner: Runner = subprocess.run,
) -> PrecheckReport:
    """All environment checks of the [slurm] values (a dict with its keys); repo_dir
    is the PYTHONPATH of the job."""
    b = ReportBuilder()
    b.facts["repo_dir"] = str(repo_dir)
    check_placeholders(config, b)
    check_venv(config, b)
    for check in (check_sbatch, check_vasp_module, check_job_python):
        try:
            check(config, b, runner)
        except Exception as exc:  # no check may abort the others
            log.debug("Check %s raised", check.__name__, exc_info=True)
            b.error(None, f"internal error in check {check.__name__}: "
                          f"{type(exc).__name__}: {exc} (please report)")
    return b.build()
