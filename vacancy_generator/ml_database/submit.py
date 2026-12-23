# Adapted from vasp_pipeline/single_point/run_single_point.py (convergence_calcs, commit
# c595414, 2026-12-22): _CALC_JOB, _action, the submit part of run_single_point; the
# stale-output list from single_point/prepare_calc.py (_STALE_OUTPUTS); _submit_held
# from core/slurm.py submit_job (+ --hold, no dependencies).
# Changes:
#   - one training set with many configurations instead of one single point: the
#     configurations are gone through in config_index order; --max-jobs N keeps at
#     most N jobs of the set queued / running (a call tops the queue up to N); one
#     call at a time (lock file next to the database)
#   - _CALC_JOB: no prepare_calc step (the inputs are staged by the generator); the job
#     removes the outputs of an earlier run itself, but not the staged/linked inputs
#     (INCAR, POTCAR, KPOINTS, POSCAR; KPOINTS is a staged link here, in vasp_pipeline
#     it is written by prepare_calc); collect_result takes --calc-dir / --db-path only;
#     paths are shell-quoted (shlex.quote); job name with set and configuration id
#   - submission order: sbatch --hold, then ONE transaction (reset for a rerun +
#     job id), then scontrol release; a failed record cancels the job. vasp_pipeline
#     resets first and records after an unheld sbatch
#   - queued jobs of an interrupted earlier call are found by job name (one squeue per
#     call) and recorded instead of submitted again; held jobs are released
#   - _action: failed / cancelled rows are re-run only with --rerun-failed (see below);
#     'completed' needs no extra result check (collect_result sets it only with all
#     results); a job that ended while its row is still pending / running is
#     collected when the folder holds a finished OUTCAR, and re-run only otherwise
#   - pending -> running: written here when SLURM reports the job running (vasp_pipeline
#     sets it in prepare_calc, at job start)
#   - submitted_at is written at submission (vasp_pipeline: by prepare_calc)
#   - no dependencies between jobs
"""
Submit the VASP single points of one training set (login node, then exits).

    python -m vacancy_generator.ml_database.submit <run.inp> [--max-jobs N]
                                                             [--rerun-failed] [--dry-run]

Reads the same .inp file as the generator: [database] (db_path, set_name) finds the
training set, [slurm] gives the job settings (vasp_module required). Only one call per
database runs at a time (lock <db_path>.submit.lock; a second call stops at once).
Before anything is submitted it checks the environment (ml_database/precheck.py:
sbatch, vasp_module in `module avail`, the venv, and that the job's python3 imports
collect_result), the database and every structure folder that may be submitted; any
error stops it with exit code 1 and nothing submitted. --dry-run runs the same
checks and lists what would be done, without sbatch / scontrol and without changing
the database or the folders (and without the lock).

Once per call `squeue -u $USER` lists the queued jobs. A queued job named after a
configuration (vasp_sp_s<set id>_c<configuration id>) that the row does not know was
submitted by an interrupted earlier call: it is recorded (released if held) instead
of submitting the folder again. A recorded job that is still held is released.

Per configuration (config_index order; each row is read again right before), as
_action in vasp_pipeline:

  completed                                  skip
  pending / running, job pending/running     skip; pending -> running when SLURM
                                             reports the job running
  pending / running, job ended, finished     collect the result now (the job ended
  OUTCAR (timing block) in the folder        before its collect could write it)
  pending / running, job ended, no finished  reset and submit again
  OUTCAR
  pending without job id                     submit
  running without job id                     reset and submit (should not happen)
  failed / cancelled                         skip and count; --rerun-failed: wait if
                                             its job is still in SLURM, otherwise
                                             reset and submit again

Deviation from vasp_pipeline: it re-runs failed / cancelled calculations every time.
Here they stay until --rerun-failed is given, because a failed single point here
mostly means an SCF that did not converge, which fails again with the same INCAR;
look at the cause first.

A submission writes single_point.job into the structure folder (generated from
_CALC_JOB, overwriting an earlier one) and runs `sbatch --hold`. Then ONE transaction
clears the old result (reruns only) and stores slurm_job_id, submitted_at and status
'pending'; then `scontrol release` lets the job start. So a failed sbatch leaves the
row (and an old result) untouched, a failed database write cancels the job, and a
crash in between leaves a held job that the next call finds by its name. A SLURM
or database error stops the loop: rows already handled keep what was written, the
summary is printed, exit code 1.

--max-jobs N is a cap on the jobs of THIS training set in SLURM, not on the
submissions of one call: before the loop the call counts the set's configurations
whose job is pending or running in its squeue snapshot (by recorded job id or by the
job name, so a queued job recorded now and a held job released now count too) and
submits at most N minus that number (none if it is <= 0); reruns count like new
submissions. The remaining rows are only counted ("left to submit"); running the
command again later (by hand or from cron) tops the queue up to N again, like the %N
throttle of a job array. Without --max-jobs there is no cap. --dry-run reports the
same numbers without submitting. Individual jobs, no job arrays: one job per
configuration keeps its job id in its row and lets it be resubmitted on its own.

Exit codes: 0 ok, 1 on configuration, environment, database or SLURM errors.
"""

from __future__ import annotations

import argparse
import configparser
import dataclasses
import fcntl
import getpass
import logging
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import DatabaseSetup, MigrationRunConfig, SlurmSetup
from .cost import read_leg_cost
from .db_interface import (
    MLConfiguration,
    MLTrainingSet,
    TrainingSetNotFoundError,
    VASPDBError,
    check_database,
    get_configuration,
    get_configurations,
    get_training_set_by_name,
    read_only,
    record_submission,
    update_configuration_status,
)
from .logging_setup import setup_logging
from .precheck import Runner, environment_report
from .slurm import (
    _SQUEUE_MAP,
    SlurmError,
    cancel_job,
    mail_directives,
    vasp_run_lines,
    verified_job_status,
)

log = logging.getLogger(__name__)

# Root of this repository: PYTHONPATH of the job, so `python3 -m vacancy_generator...`
# finds the package.
_REPO_DIR = str(Path(__file__).resolve().parents[2])
JOB_SCRIPT = "single_point.job"
LOCK_SUFFIX = ".submit.lock"
_ACTIVE = ("pending", "running")
_HELD_REASON = "JobHeldUser"          # squeue %r of a job submitted with --hold

# Outputs of an earlier run in the same folder, removed by the job before VASP
# (vasp_pipeline single_point/prepare_calc.py _STALE_OUTPUTS without KPOINTS: here it
# is a staged link to ../KPOINTS and must stay). INCAR, POTCAR and POSCAR stay too.
_STALE_OUTPUTS: tuple[str, ...] = (
    "OUTCAR", "OSZICAR", "CONTCAR", "XDATCAR", "vasprun.xml", "WAVECAR", "CHGCAR",
    "CHG", "STOPCAR", "EIGENVAL", "DOSCAR", "PROCAR", "IBZKPT", "PCDAT", "REPORT",
    "vaspout.h5",
)
# The staged inputs a folder needs before it is submitted (KPOINTS is optional:
# the INCAR may set KSPACING; the generator checked that).
_REQUIRED_INPUTS: tuple[str, ...] = ("POSCAR", "INCAR", "POTCAR")


# ── SLURM job template ────────────────────────────────────────────────────────

# Values marked _q are shell-quoted (shlex.quote) by render_job_script. calc_dir is
# also written unquoted into #SBATCH --output / --error: folder_problems() rejects
# paths that cannot stand there.
_CALC_JOB = textwrap.dedent("""\
    #!/bin/bash
    #SBATCH --job-name={job_name}
    #SBATCH --nodes={nodes}
    #SBATCH --ntasks-per-node={ntasks}
    #SBATCH --time={time_limit}
    #SBATCH --mem-per-cpu={mem_per_cpu_mb}M
    #SBATCH --output={calc_dir}/single_point.%j.out
    #SBATCH --error={calc_dir}/single_point.%j.err
    #SBATCH --no-requeue
    {mail_directives}

    module purge
    module load {vasp_module}

    if [ -n {venv_path_q} ]; then
        source {venv_activate_q} \\
            || {{ echo "ERROR: failed to activate venv at "{venv_path_q}; exit 1; }}
    fi

    export PYTHONUNBUFFERED=1
    export PYTHONPATH={repo_dir_q}

    cd {calc_dir_q} || exit 1
    # Outputs of an earlier run; the staged inputs (INCAR, POTCAR, KPOINTS, POSCAR) stay
    rm -f {stale_outputs}
    ulimit -s unlimited
    unset SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU
    {vasp_run}

    python3 -m vacancy_generator.ml_database.collect_result \\
        --calc-dir {calc_dir_q} \\
        --db-path {db_path_q} \\
        --vasp-exit $VASP_EXIT
    COLLECT_EXIT=$?

    if [ $VASP_EXIT -ne 0 ]; then
        exit $VASP_EXIT
    fi
    exit $COLLECT_EXIT
""")


def job_name(training_set_id: int, config_id: int) -> str:
    """vasp_sp_s<set id>_c<configuration id>: unique per database, found again in squeue."""
    return f"vasp_sp_s{training_set_id}_c{config_id}"


def render_job_script(slurm: SlurmSetup, *, config: MLConfiguration, db_path: Path) -> str:
    """The single_point.job of one configuration (calc dir and db path absolute)."""
    venv = slurm.venv_path
    return _CALC_JOB.format_map({
        "job_name":        job_name(config.training_set_id, config.configuration_id),
        "nodes":           slurm.slurm_nodes,
        "ntasks":          slurm.slurm_ntasks,
        "time_limit":      slurm.slurm_time_single_point,
        "mem_per_cpu_mb":  slurm.slurm_mem_per_cpu_mb,
        "mail_directives": mail_directives(slurm.email, "END,FAIL"),
        "vasp_module":     slurm.vasp_module,
        "venv_path_q":     shlex.quote(venv),
        "venv_activate_q": shlex.quote(f"{venv}/bin/activate"),
        "repo_dir_q":      shlex.quote(_REPO_DIR),
        "calc_dir":        config.calculation_dir,
        "calc_dir_q":      shlex.quote(str(config.calculation_dir)),
        "stale_outputs":   " ".join(_STALE_OUTPUTS),
        "db_path_q":       shlex.quote(str(db_path)),
        "vasp_run":        vasp_run_lines(slurm.vasp_command,
                                          slurm.slurm_time_single_point,
                                          softstop_fraction=0.0),
    })


# ── SLURM calls of this module (slurm.py stays a verbatim copy) ──────────────

def _run_slurm(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise SlurmError(f"Command not found or failed to execute: {exc}") from exc


def _submit_held(script_path: Path) -> int:
    """slurm.submit_job with --hold: the job waits until release_job()."""
    if not script_path.exists():
        raise FileNotFoundError(f"Job script not found: {script_path}")
    result = _run_slurm(["sbatch", "--parsable", "--hold", str(script_path)])
    if result.returncode != 0:
        raise SlurmError(f"sbatch failed (exit {result.returncode}): "
                         f"{result.stderr.strip()}")
    raw = result.stdout.strip().split(";")[0]  # strip optional ';cluster_name'
    try:
        job_id = int(raw)
    except ValueError:
        raise SlurmError(f"sbatch returned unexpected output: {result.stdout.strip()!r}")
    log.debug("Submitted held job %d (%s)", job_id, script_path)
    return job_id


def release_job(job_id: int) -> None:
    """scontrol release: a held job may start."""
    result = _run_slurm(["scontrol", "release", str(job_id)])
    if result.returncode != 0:
        raise SlurmError(f"scontrol release {job_id} failed (exit {result.returncode}): "
                         f"{result.stderr.strip()}")


@dataclass(frozen=True)
class QueuedJob:
    """One job of the user in squeue."""
    job_id: int
    name: str
    code: str          # squeue %t
    reason: str        # squeue %r, e.g. JobHeldUser

    @property
    def held(self) -> bool:
        return self.reason == _HELD_REASON

    @property
    def state(self) -> str:
        return _SQUEUE_MAP.get(self.code, "unknown")


def queued_jobs() -> list[QueuedJob]:
    """All queued jobs of the user, from ONE squeue call (SlurmError if it fails)."""
    user = os.environ.get("USER") or getpass.getuser()
    result = _run_slurm(["squeue", "-h", "-u", user, "-o", "%i %j %t %r"])
    if result.returncode != 0:
        raise SlurmError(f"squeue -u {user} failed (exit {result.returncode}): "
                         f"{result.stderr.strip()}")
    jobs = []
    for line in result.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3 or not parts[0].isdigit():     # array tasks etc.: not ours
            continue
        jobs.append(QueuedJob(int(parts[0]), parts[1], parts[2],
                              parts[3].strip() if len(parts) > 3 else ""))
    return jobs


class Queue:
    """The squeue snapshot of this call, by job id and by job name."""

    def __init__(self, jobs: list[QueuedJob]):
        self.by_id = {job.job_id: job for job in jobs}
        self.by_name: dict[str, list[QueuedJob]] = {}
        for job in jobs:
            self.by_name.setdefault(job.name, []).append(job)

    def has_active_job(self, config: MLConfiguration) -> bool:
        """A job of this configuration (its recorded job id, or its job name) is
        pending or running in the snapshot; held jobs are pending."""
        recorded = self.by_id.get(config.slurm_job_id) if config.slurm_job_id else None
        if recorded is not None and recorded.state in _ACTIVE:
            return True
        name = job_name(config.training_set_id, config.configuration_id)
        return any(job.state in _ACTIVE for job in self.by_name.get(name, []))

    def active_configurations(self, configurations: list[MLConfiguration]) -> int:
        """How many of the configurations have a job pending / running in SLURM."""
        return sum(self.has_active_job(config) for config in configurations)


# ── Action per configuration ──────────────────────────────────────────────────

@dataclass(frozen=True)
class Decision:
    """What to do with one configuration.

    action: 'skip' (completed), 'wait' (job still in SLURM; slurm_state says
    pending / running), 'collect' (job ended, finished OUTCAR not yet collected),
    'submit', 'rerun' (reset + submit) or 'leave_failed' (failed / cancelled without
    --rerun-failed; status says which).
    """
    action: str
    status: str
    slurm_state: str | None = None


class UnknownJobState(Exception):
    """verified_job_status could not tell; the message has the fix for this table."""


def _label(config: MLConfiguration) -> str:
    name = Path(config.calculation_dir).name if config.calculation_dir else "?"
    return f"Configuration {config.config_index} ({name})"


def finished_outcar(calc_dir: str | Path) -> bool:
    """The folder holds an OUTCAR with VASP's end-of-run timing block."""
    outcar = Path(calc_dir) / "OUTCAR"
    if not outcar.is_file():
        return False
    try:
        return read_leg_cost(outcar).wall_s is not None
    except OSError:
        return False


def _job_state(config: MLConfiguration, queue: Queue, db_path: Path) -> str:
    """SLURM state of the row's job: from this call's squeue snapshot, else asked."""
    assert config.slurm_job_id is not None
    queued = queue.by_id.get(config.slurm_job_id)
    if queued is not None and queued.state in _ACTIVE:
        return queued.state
    try:
        return verified_job_status(config.slurm_job_id, config.configuration_id)
    except SlurmError as exc:
        raise UnknownJobState(
            f"Cannot determine the SLURM state of job {config.slurm_job_id} of "
            f"{_label(config)}: neither squeue nor sacct knows it. Nothing was done "
            "for it; run submit again in a few minutes. If the job is gone for good "
            "(no sacct record), mark the configuration cancelled and submit with "
            "--rerun-failed:\n"
            f"  sqlite3 {db_path} \"UPDATE ml_training_configuration SET status = "
            f"'cancelled' WHERE MLTrainingConfigurationId = {config.configuration_id}\""
        ) from exc


def _action(config: MLConfiguration, rerun_failed: bool, db_path: Path,
            queue: Queue) -> Decision:
    """The Decision for one configuration (see the module docstring)."""
    label = _label(config)
    if config.status == "completed":
        return Decision("skip", "completed")
    if config.status in _ACTIVE and config.slurm_job_id is not None:
        actual = _job_state(config, queue, db_path)
        if actual in _ACTIVE:
            return Decision("wait", config.status, actual)
        # The job has ended. Its collect may have written the result after the row
        # was read: read it again before deciding.
        current = get_configuration(db_path, config.configuration_id)
        if current.status not in _ACTIVE or current.slurm_job_id != config.slurm_job_id:
            log.info("%s changed meanwhile (now %s) — deciding again", label,
                     current.status)
            return _action(current, rerun_failed, db_path, queue)
        if finished_outcar(config.calculation_dir):
            log.warning("%s: job %d ended (%s), its result is not in the database, but "
                        "the folder has a finished OUTCAR — collecting it", label,
                        config.slurm_job_id, actual)
            return Decision("collect", config.status, actual)
        log.warning("%s: job %d ended (%s) without a result or finished OUTCAR — "
                    "submitting it again", label, config.slurm_job_id, actual)
        return Decision("rerun", config.status, actual)
    if config.status == "pending":
        return Decision("submit", "pending")
    if config.status == "running":
        log.warning("%s is running without a SLURM job id — submitting it again",
                    label)
        return Decision("rerun", "running")
    if not rerun_failed:
        return Decision("leave_failed", config.status)
    if config.slurm_job_id is not None:
        actual = _job_state(config, queue, db_path)
        if actual in _ACTIVE:
            log.warning("%s is %s, but its job %d is still %s in SLURM — waiting for "
                        "it", label, config.status, config.slurm_job_id, actual)
            return Decision("wait", config.status, actual)
    log.info("%s previously %s — running it again in the same folder (fresh start)",
             label, config.status)
    return Decision("rerun", config.status)


# ── Summary ───────────────────────────────────────────────────────────────────

@dataclass
class SubmitSummary:
    """Counts of one call; `submitted` holds (config_index, job id or None in a dry run)."""
    training_set: MLTrainingSet
    n_configurations: int
    dry_run: bool = False
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    running: int = 0                 # job running in SLURM
    queued: int = 0                  # job pending in SLURM
    marked_running: int = 0          # pending -> running written in this call
    released: int = 0                # held jobs released (not new submissions)
    recovered: list[tuple[int | None, int]] = field(default_factory=list)
    collected: list[str] = field(default_factory=list)   # status written per collect
    submitted: list[tuple[int | None, int | None]] = field(default_factory=list)
    reruns: int = 0                  # of submitted: reset first
    left_to_submit: int = 0          # need a submission, not submitted in this call
    max_jobs: int | None = None      # --max-jobs: cap on the set's jobs in SLURM
    active: int = 0                  # configurations with a job in SLURM (squeue)
    not_checked: int = 0             # after an error stopped the loop
    error: str | None = None

    @property
    def free_slots(self) -> int | None:
        """Submissions --max-jobs allows in this call (None: no cap)."""
        if self.max_jobs is None:
            return None
        return max(0, self.max_jobs - self.active)

    def format(self) -> str:
        ts = self.training_set
        dry = " (dry run)" if self.dry_run else ""
        n_ok = self.collected.count("completed")
        rows = [
            ("completed", self.completed, ""),
            ("failed", self.failed,
             "not resubmitted; --rerun-failed submits them again" if self.failed else ""),
            ("cancelled", self.cancelled,
             "not resubmitted; --rerun-failed submits them again"
             if self.cancelled else ""),
            ("running in SLURM", self.running,
             f"{self.marked_running} set to 'running' now" if self.marked_running else ""),
            ("pending in SLURM (queued)", self.queued,
             f"{self.released} released now" if self.released else ""),
            (f"collected now{dry}", len(self.collected),
             f"{n_ok} completed, {len(self.collected) - n_ok} failed"
             if self.collected and not self.dry_run else ""),
            (f"queued job recorded now{dry}", len(self.recovered),
             "submitted by an interrupted earlier call" if self.recovered else ""),
            ("would be submitted now (dry run)" if self.dry_run else "submitted now",
             len(self.submitted), f"{self.reruns} of them reruns" if self.reruns else ""),
            ("left to submit", self.left_to_submit,
             ("run the command again (e.g. from cron) to top the queue up to "
              f"{self.max_jobs}" if self.max_jobs is not None
              else "run the command again to submit them")
             if self.left_to_submit else ""),
        ]
        if self.not_checked:
            rows.append(("not checked (stopped)", self.not_checked, ""))
        lines = [(f"Training set {ts.set_name!r} (id {ts.training_set_id}, "
                  f"{self.n_configurations} configurations):")]
        for name, count, note in rows:
            lines.append(f"  {name:<34} {count:>6}" + (f"   ({note})" if note else ""))
        if self.max_jobs is not None:
            done = "would be submitted" if self.dry_run else "submitted now"
            lines.append(f"  queue cap (--max-jobs) {self.max_jobs}: {self.active} active, "
                         f"{self.free_slots} free, {len(self.submitted)} {done}")
        if self.error:
            lines.append(f"Stopped: {self.error}")
        return "\n".join(lines)


def _now() -> str:
    return datetime.now(UTC).isoformat()


class _Stop(Exception):
    """Ends the loop with this message (the summary is still printed)."""


# ── Submitting ────────────────────────────────────────────────────────────────

def _release(job_id: int, label: str, dry_run: bool) -> None:
    if dry_run:
        log.info("Would release held job %d of %s", job_id, label)
        return
    try:
        release_job(job_id)
    except SlurmError as exc:
        raise _Stop(f"job {job_id} of {label} is recorded but still held ({exc}) — "
                    f"release it with `scontrol release {job_id}` (or run submit "
                    "again, which releases held jobs)") from exc
    log.info("Released held job %d of %s", job_id, label)


def _adopt(config: MLConfiguration, queue: Queue, db_path: Path,
           summary: SubmitSummary) -> bool:
    """
    A queued job named after this configuration that the row does not know (an
    earlier call stopped between sbatch and the database write): record it instead
    of submitting again. True when the row was handled here.
    """
    name = job_name(config.training_set_id, config.configuration_id)
    jobs = queue.by_name.get(name, [])
    if not jobs or config.slurm_job_id in {job.job_id for job in jobs}:
        return False
    label = _label(config)
    if config.status == "completed":
        log.warning("%s is completed, but job(s) %s with its name are queued — left "
                    "alone; cancel them with scancel if they are not needed", label,
                    ", ".join(str(job.job_id) for job in jobs))
        return False
    job = max(jobs, key=lambda j: j.job_id)
    if len(jobs) > 1:
        log.warning("%s: several queued jobs with its name (%s); recording the newest, "
                    "%d — cancel the others with scancel", label,
                    ", ".join(str(j.job_id) for j in jobs), job.job_id)
    reset = config.status != "pending" or config.slurm_job_id is not None
    if summary.dry_run:
        log.info("Would record queued job %d of %s (not in the database)", job.job_id,
                 label)
    else:
        record_submission(db_path, config.configuration_id, job.job_id, _now(),
                          reset=reset)
        log.warning("%s: queued job %d was not in the database (an earlier submit "
                    "stopped before recording it) — recorded", label, job.job_id)
    summary.recovered.append((config.config_index, job.job_id))
    if job.held:
        _release(job.job_id, label, summary.dry_run)
    return True


def _submit_one(config: MLConfiguration, decision: Decision, slurm: SlurmSetup,
                db_path: Path, summary: SubmitSummary, shown_script: bool) -> None:
    """Write the script, sbatch --hold, record (with reset for a rerun), release."""
    label = _label(config)
    rerun = decision.action == "rerun"
    script = render_job_script(slurm, config=config, db_path=db_path)
    if summary.dry_run:
        log.info("Would submit %s%s", label, " (rerun)" if rerun else "")
        if not shown_script:
            log.info("Job script of %s:\n%s", label, script)
        summary.submitted.append((config.config_index, None))
        summary.reruns += rerun
        return
    script_path = Path(config.calculation_dir) / JOB_SCRIPT
    try:
        script_path.write_text(script, encoding="utf-8")
        job_id = _submit_held(script_path)
    except (SlurmError, OSError) as exc:
        summary.left_to_submit += 1
        raise _Stop(f"submitting {label} failed: {exc} — its row is unchanged; "
                    f"{len(summary.submitted)} job(s) were submitted before; run the "
                    "command again to continue") from exc
    try:
        record_submission(db_path, config.configuration_id, job_id, _now(), reset=rerun)
    except (VASPDBError, sqlite3.Error) as exc:
        try:
            cancel_job(job_id)
            undo = f"job {job_id} was cancelled again"
        except SlurmError as cancel_exc:
            undo = (f"cancelling job {job_id} failed too ({cancel_exc}) — run "
                    f"`scancel {job_id}`, or submit again: it records the held job "
                    "by its name")
        summary.left_to_submit += 1
        raise _Stop(f"{label}: the database write after sbatch failed ({exc}); "
                    f"{undo}") from exc
    summary.submitted.append((config.config_index, job_id))
    summary.reruns += rerun
    log.info("Submitted %s -> SLURM job %d", label, job_id)
    _release(job_id, label, dry_run=False)


def _collect(config: MLConfiguration, db_path: Path, summary: SubmitSummary) -> None:
    label = _label(config)
    if summary.dry_run:
        log.info("Would collect the finished OUTCAR of %s", label)
        summary.collected.append("?")
        return
    from .collect_result import collect  # pymatgen: imported only when needed

    try:
        # The VASP exit code is unknown here: 0, the OUTCAR decides (SCF, energies)
        status = collect(config.calculation_dir, 0, db_path)
    except (OSError, VASPDBError, sqlite3.Error, ValueError) as exc:
        raise _Stop(f"collecting {label} failed: {exc}") from exc
    summary.collected.append(status)
    log.info("Collected %s: %s", label, status)


def submit_training_set(
    db_path: Path,
    training_set: MLTrainingSet,
    configurations: list[MLConfiguration],
    slurm: SlurmSetup,
    *,
    max_jobs: int | None = None,
    rerun_failed: bool = False,
    dry_run: bool = False,
) -> SubmitSummary:
    """
    Go through the configurations once (module docstring); returns the counts.

    max_jobs caps the set's jobs in SLURM: the configurations with a pending / running
    job in this call's squeue snapshot are counted first, and at most max_jobs minus
    that number are submitted (reruns included).
    """
    summary = SubmitSummary(training_set, len(configurations), dry_run=dry_run,
                            max_jobs=max_jobs)
    try:
        queue = Queue(queued_jobs())
    except SlurmError as exc:
        summary.error = f"listing the queued jobs failed: {exc} — nothing was done"
        summary.not_checked = len(configurations)
        log.error("%s", summary.error)
        return summary
    summary.active = queue.active_configurations(configurations)
    if max_jobs is not None:
        log.info("Queue cap --max-jobs %d: %d configuration(s) of the set have a job in "
                 "SLURM, %d may be submitted now", max_jobs, summary.active,
                 summary.free_slots)
    for pos, listed in enumerate(configurations):
        try:
            config = get_configuration(db_path, listed.configuration_id)
            if _adopt(config, queue, db_path, summary):
                continue
            decision = _action(config, rerun_failed, db_path, queue)
            match decision.action:
                case "skip":
                    summary.completed += 1
                case "leave_failed":
                    if decision.status == "failed":
                        summary.failed += 1
                    else:
                        summary.cancelled += 1
                case "wait":
                    _wait(config, decision, queue, db_path, summary)
                case "collect":
                    _collect(config, db_path, summary)
                case _:                                    # submit / rerun
                    free = summary.free_slots
                    if free is not None and len(summary.submitted) >= free:
                        summary.left_to_submit += 1
                    else:
                        _submit_one(config, decision, slurm, db_path, summary,
                                    shown_script=bool(summary.submitted))
        except (_Stop, UnknownJobState, SlurmError, VASPDBError, sqlite3.Error) as exc:
            summary.error = str(exc)
            summary.not_checked = len(configurations) - pos - 1
            log.error("%s", summary.error)
            break
    return summary


def _wait(config: MLConfiguration, decision: Decision, queue: Queue, db_path: Path,
          summary: SubmitSummary) -> None:
    """A job still in SLURM: count it, pending -> running, release it if held."""
    if decision.slurm_state == "running":
        summary.running += 1
        if config.status == "pending" and not summary.dry_run:
            update_configuration_status(db_path, config.configuration_id, "running")
            summary.marked_running += 1
        return
    summary.queued += 1
    queued = queue.by_id.get(config.slurm_job_id) if config.slurm_job_id else None
    if queued is not None and queued.held:
        _release(queued.job_id, _label(config), summary.dry_run)
        summary.released += not summary.dry_run


# ── Checks before anything is submitted ──────────────────────────────────────

def _may_be_submitted(config: MLConfiguration, rerun_failed: bool) -> bool:
    if config.status == "completed":
        return False
    return config.status in _ACTIVE or rerun_failed


def folder_problems(configurations: list[MLConfiguration], rerun_failed: bool) -> list[str]:
    """
    Problems of the structure folders that may be submitted: the folder or a staged
    input (POSCAR, INCAR, POTCAR; a link must point to an existing file) is missing, a
    KPOINTS link is broken (VASP would fall back to its KSPACING default), or the
    path has whitespace or '%' (it is written unquoted into #SBATCH --output, where
    '%' is a pattern).
    """
    problems: list[str] = []
    missing_dirs: list[str] = []
    for config in configurations:
        if not _may_be_submitted(config, rerun_failed):
            continue
        calc_dir = config.calculation_dir
        if not calc_dir:
            problems.append(f"{_label(config)} has no calculation_dir")
            continue
        if re.search(r"[\s%]", calc_dir):
            problems.append(f"{calc_dir}: the path contains whitespace or '%', which "
                            "#SBATCH --output cannot take — use another output_dir")
            continue
        path = Path(calc_dir)
        if not path.is_dir():
            missing_dirs.append(calc_dir)
            continue
        missing = [name for name in _REQUIRED_INPUTS if not (path / name).is_file()]
        if missing:
            problems.append(f"{calc_dir}: missing {', '.join(missing)} (generated "
                            "with [dft_setup]?)")
        kpoints = path / "KPOINTS"
        if kpoints.is_symlink() and not kpoints.exists():
            problems.append(f"{calc_dir}: KPOINTS links to the missing file "
                            f"{os.readlink(kpoints)} — VASP would ignore it and use "
                            "its KSPACING default")
    if missing_dirs:
        more = f" and {len(missing_dirs) - 3} more" if len(missing_dirs) > 3 else ""
        problems.append(f"{len(missing_dirs)} structure folder(s) not found, e.g. "
                        f"{', '.join(missing_dirs[:3])}{more} — the output tree must "
                        "not be moved after registration")
    return problems


def _load_config(inp_path: str) -> tuple[DatabaseSetup, SlurmSetup]:
    """[database] and [slurm] of the .inp file; ValueError when one is missing."""
    try:
        run_config = MigrationRunConfig.from_inp_file(inp_path)
    except configparser.Error as exc:
        raise ValueError(f"{inp_path}: {' '.join(str(exc).split())}") from exc
    missing = []
    if run_config.database is None:
        missing.append("[database] with enabled = true, db_path and set_name")
    if run_config.slurm is None:
        missing.append("[slurm] with at least vasp_module")
    if missing:
        raise ValueError(f"{inp_path}: submitting needs {' and '.join(missing)}.")
    assert run_config.database is not None and run_config.slurm is not None
    return run_config.database, run_config.slurm


class SubmitLocked(Exception):
    """Another submit call holds the lock of this database (or it cannot be made)."""


@contextmanager
def submit_lock(db_path: Path) -> Iterator[None]:
    """
    Exclusive, non-blocking flock on <db_path>.submit.lock for the whole call, so two
    calls never submit the same rows. The database lives on a file system with
    working locks (see db_interface). SubmitLocked when it is taken.
    """
    lock_path = db_path.with_name(db_path.name + LOCK_SUFFIX)
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:      # e.g. the database folder does not exist
        raise SubmitLocked(f"cannot create the submit lock {lock_path}: {exc}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SubmitLocked(f"another submit is running for {db_path} (lock "
                               f"{lock_path}) — wait for it to finish") from exc
        yield
    finally:
        os.close(fd)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    def positive(text: str) -> int:
        value = int(text)
        if value < 1:
            raise argparse.ArgumentTypeError("must be >= 1")
        return value

    parser = argparse.ArgumentParser(
        prog="python -m vacancy_generator.ml_database.submit",
        description="Submit the VASP single points of a training set to SLURM",
    )
    parser.add_argument("inp", help="the .inp file of the generator run ([database], "
                                    "[slurm])")
    parser.add_argument("--max-jobs", type=positive, default=None,
                        help="keep at most this many jobs of the training set queued "
                             "or running in SLURM: submit only N minus the set's "
                             "active jobs (default: no cap); run again (e.g. from "
                             "cron) to top the queue up")
    parser.add_argument("--rerun-failed", action="store_true",
                        help="also submit failed / cancelled configurations again")
    parser.add_argument("--dry-run", action="store_true",
                        help="run the checks and list what would be done; no sbatch, "
                             "nothing written")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None, runner: Runner = subprocess.run) -> int:
    """The command; returns the exit code (runner: for the environment checks)."""
    args = _parse_args(argv)
    try:
        database, slurm = _load_config(args.inp)
    except (OSError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    db_path = Path(database.db_path).resolve()
    if args.dry_run:
        return _checked_run(args, db_path, database, slurm, runner)
    try:
        with submit_lock(db_path):
            return _checked_run(args, db_path, database, slurm, runner)
    except SubmitLocked as exc:
        log.error("%s", exc)
        return 1


def _checked_run(args: argparse.Namespace, db_path: Path, database: DatabaseSetup,
                 slurm: SlurmSetup, runner: Runner) -> int:
    report = environment_report(dataclasses.asdict(slurm), _REPO_DIR, runner=runner)
    problems = [issue.format() for issue in report.errors]
    for issue in report.warnings:
        log.warning("%s", issue.format())

    training_set = None
    configurations: list[MLConfiguration] = []
    try:
        with read_only():
            check_database(db_path)
            training_set = get_training_set_by_name(db_path, database.set_name)
            configurations = get_configurations(db_path, training_set.training_set_id)
    except TrainingSetNotFoundError as exc:
        problems.append(f"ERROR   [set_name] {exc} — generate the run with [database] "
                        "first")
    except (VASPDBError, sqlite3.Error) as exc:
        problems.append(f"ERROR   [db_path] {exc}")
    problems += [f"ERROR   {p}" for p in folder_problems(configurations,
                                                          args.rerun_failed)]
    if problems:
        log.error("Nothing was submitted:\n  %s", "\n  ".join(problems))
        return 1
    assert training_set is not None
    log.info("%s", report.format())

    summary = submit_training_set(db_path, training_set, configurations, slurm,
                                  max_jobs=args.max_jobs,
                                  rerun_failed=args.rerun_failed, dry_run=args.dry_run)
    print(summary.format())
    return 1 if summary.error else 0


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
