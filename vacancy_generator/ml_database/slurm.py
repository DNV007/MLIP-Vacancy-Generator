# coding: utf-8
# Copied from vasp_pipeline/core/slurm.py (convergence_calcs, commit c595414, 2026-12-21).
# Source file had no uncommitted changes at copy time.
# Changes: none. (Used by submit.py: job status, scancel, mail and VASP run lines.)
"""
SLURM interface for the VASP pipeline.

submit_job()  — submit a job script, return integer job ID
job_status()  — query the current lifecycle state of a job
cancel_job()  — cancel a running or pending job

Status vocabulary (maps to the status column in dft_calculations):
  'pending'   — in SLURM queue, not yet running
  'running'   — actively running or completing
  'completed' — finished with exit code 0
  'failed'    — VASP crash, OOM, node failure, timeout, preemption
  'cancelled' — scancel by user OR DependencyNeverSatisfied; distinct from
                'failed' so the orchestrator can tell root-cause from knock-on.
  'unknown'   — job not visible in squeue or sacct (transient; retry)

job_status() may return 'unknown'. The stage runners use verified_job_status(),
which retries and then raises instead: an unknown job may still be running, and
re-submitting it would start a second VASP run in the same directory.

All functions raise SlurmError on unexpected subprocess failures.
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)


# ── Exceptions ────────────────────────────────────────────────────────────────

class SlurmError(Exception):
    """Raised when a SLURM command fails or returns unexpected output."""


# ── Internal state maps ───────────────────────────────────────────────────────

# squeue --format=%t short codes → internal status
_SQUEUE_MAP: dict[str, str] = {
    "PD": "pending",
    "CF": "pending",   # configuring (allocated, not yet started)
    "RH": "pending",   # held after requeue
    "R":  "running",
    "CG": "running",   # completing
    "S":  "running",   # suspended
    "ST": "running",   # stopped
    "CD": "completed", # completed
    "CA": "cancelled", # cancelled
    "F":  "failed",    # failed
    "TO": "failed",    # timeout
    "NF": "failed",    # node failure
    "OOM": "failed",   # out of memory
    "BF": "failed",    # boot failure
    "DL": "failed",    # deadline
    "PR": "failed",    # preempted
    "SE": "pending",   # special exit: requeued and held, still in the queue
    "RV": "failed",    # revoked
    "RQ": "pending",   # requeued
    "RF": "pending",   # requeue federation
    "RD": "pending",   # held (reservation deleted)
    "RS": "running",   # resizing
    "SI": "running",   # signaling
    "SO": "running",   # staging out
}

# sacct State values of jobs that are still alive. They are believed only when
# squeue itself failed (e.g. a slurmctld timeout): then a live job must still read
# as live. When squeue answered and does not list the job, a live sacct state is
# stale (accounting lag right after the end, or a runaway record after a controller
# crash) and reads as 'unknown', which verified_job_status() retries and reports.
_SACCT_ACTIVE: dict[str, str] = {
    "PENDING":       "pending",
    "REQUEUED":      "pending",
    "REQUEUE_HOLD":  "pending",
    "REQUEUE_FED":   "pending",
    "RUNNING":       "running",
    "COMPLETING":    "running",
    "CONFIGURING":   "running",
    "RESIZING":      "running",
    "SIGNALING":     "running",
    "STAGE_OUT":     "running",
    "SUSPENDED":     "running",
    "STOPPED":       "running",
}

# verified_job_status(): attempts and pause while the state is 'unknown'
_STATUS_ATTEMPTS = 3
_STATUS_RETRY_S = 5.0

# sacct State values that map to 'failed'
_SACCT_FAILED: frozenset[str] = frozenset({
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
})


# ── Job script helpers ────────────────────────────────────────────────────────

def mail_directives(email: str, mail_type: str) -> str:
    """
    #SBATCH mail lines for a job script, or "" when no email is configured (an
    empty --mail-user= would be passed to sbatch as is).
    """
    if not email:
        return ""
    return f"#SBATCH --mail-type={mail_type}\n#SBATCH --mail-user={email}"


def wall_time_seconds(time_limit: str) -> int:
    """
    Seconds of a SLURM --time value: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM or
    D-HH:MM:SS. Raises ValueError for anything else (and for a zero limit).
    """
    text = time_limit.strip()
    if not re.fullmatch(r"(\d+-)?\d+(:\d+){0,2}", text):
        raise ValueError(f"invalid SLURM time {time_limit!r}")
    days = 0
    if "-" in text:
        day_part, _, text = text.partition("-")
        days = int(day_part)
        fields = [int(f) for f in text.split(":")]
        if not 1 <= len(fields) <= 3:
            raise ValueError(f"invalid SLURM time {time_limit!r}")
        hours, minutes, seconds = (fields + [0, 0])[:3]
    else:
        fields = [int(f) for f in text.split(":")]
        if len(fields) == 1:
            hours, minutes, seconds = 0, fields[0], 0
        elif len(fields) == 2:
            hours, (minutes, seconds) = 0, fields
        elif len(fields) == 3:
            hours, minutes, seconds = fields
        else:
            raise ValueError(f"invalid SLURM time {time_limit!r}")
    if min(days, hours, minutes, seconds) < 0:
        raise ValueError(f"invalid SLURM time {time_limit!r}")
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if total <= 0:
        raise ValueError(f"SLURM time {time_limit!r} must be positive")
    return total


def softstop_seconds(
    time_limit: str, softstop_fraction: float, softstop_max_margin: str | None = None,
) -> int:
    """
    Seconds after the job start at which STOPCAR is written: the wall time T minus
    min((1 - softstop_fraction) * T, softstop_max_margin). The margin is what VASP has
    to finish its current ionic step after LSTOP; the cap keeps long jobs (10 days:
    10 % = 1 day) from giving away more than that. None = no cap.
    """
    wall_time = wall_time_seconds(time_limit)
    stop_at = int(softstop_fraction * wall_time)
    if softstop_max_margin is None:
        return stop_at
    return max(stop_at, wall_time - wall_time_seconds(softstop_max_margin))


def vasp_run_lines(
    vasp_command: str, time_limit: str, softstop_fraction: float,
    softstop_max_margin: str | None = None,
) -> str:
    """
    Bash lines that run VASP in the current directory and set VASP_EXIT.

    softstop_fraction 0 runs VASP plainly. Otherwise a background timer writes
    STOPCAR (LSTOP = .TRUE.) once that fraction of the wall time has passed since
    the job started (bash $SECONDS), or softstop_max_margin before its end when that
    is later (softstop_seconds), so VASP ends after the current ionic step and writes
    CONTCAR / XDATCAR cleanly instead of being killed by SLURM.

    After VASP the timer is stopped quietly: the timer subshell's stderr goes to
    /dev/null (it would print "Terminated  sleep $softstop_delay" when its sleep is
    killed) and `wait` reaps it, so the parent shell reports nothing either.
    """
    run = f"{vasp_command} > vasp.log 2>&1\nVASP_EXIT=$?"
    if softstop_fraction <= 0:
        return run
    stop_at = softstop_seconds(time_limit, softstop_fraction, softstop_max_margin)
    if stop_at > softstop_seconds(time_limit, softstop_fraction):
        log.info("Soft stop %s before the end of the wall time %s (softstop_max_margin; "
                 "softstop_fraction = %g alone would stop earlier)", softstop_max_margin,
                 time_limit, softstop_fraction)
    percent = f"{100 * stop_at / wall_time_seconds(time_limit):.3g}"
    return (
        f"# Soft stop: STOPCAR after {percent}% of the wall time ({stop_at} s after job start)\n"
        "rm -f STOPCAR\n"
        f"softstop_delay=$(( {stop_at} - SECONDS ))\n"
        "if [ $softstop_delay -lt 1 ]; then softstop_delay=1; fi\n"
        '( sleep $softstop_delay && echo "LSTOP = .TRUE." > STOPCAR \\\n'
        f'    && echo "Soft stop: STOPCAR written after {percent}% of the wall time" ) '
        "2>/dev/null &\n"
        "softstop_pid=$!\n"
        f"{run}\n"
        "pkill -P $softstop_pid 2>/dev/null; kill $softstop_pid 2>/dev/null\n"
        "wait $softstop_pid 2>/dev/null || true"
    )


# ── Submit ────────────────────────────────────────────────────────────────────

def submit_job(
    script_path: str | Path,
    dependency_job_ids: list[int] | None = None,
    dependency_type: str = "afterok",
) -> int:
    """
    Submit a SLURM job script and return the assigned integer job ID.

    Uses --parsable so sbatch prints only the job ID (and optionally the
    cluster name separated by ';'), making parsing unambiguous.

    dependency_job_ids — when given, adds --dependency=<type>:<id>:...
    dependency_type    — 'afterok'  → only run if all parents completed successfully
                         'afterany' → run regardless of parent outcome (for cleanup jobs)
                         'afternotok' → only run if any parent failed (for error handlers)
    Jobs with dependencies are submitted with --kill-on-invalid-dep=yes so that
    an unsatisfiable dependency cancels the job instead of leaving it queued.
    """
    script_path = Path(script_path)
    if not script_path.exists():
        raise FileNotFoundError(f"Job script not found: {script_path}")

    cmd = ["sbatch", "--parsable"]

    if dependency_job_ids:
        dep_ids = ":".join(str(jid) for jid in dependency_job_ids)
        cmd.append(f"--dependency={dependency_type}:{dep_ids}")
        # Without this, a job whose parent failed sits in the queue forever as
        # DependencyNeverSatisfied; re-runs would then see it as "pending" and
        # never re-submit. With it, SLURM cancels the job → status "cancelled".
        cmd.append("--kill-on-invalid-dep=yes")

    cmd.append(str(script_path))
    log.debug("Submitting: %s", " ".join(cmd))

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except (FileNotFoundError, OSError) as exc:
        raise SlurmError(f"Command not found or failed to execute: {exc}") from exc
    if result.returncode != 0:
        raise SlurmError(
            f"sbatch failed (exit {result.returncode}): {result.stderr.strip()}"
        )

    raw = result.stdout.strip().split(";")[0]  # strip optional ';cluster_name'
    try:
        job_id = int(raw)
    except ValueError:
        raise SlurmError(f"sbatch returned unexpected output: {result.stdout.strip()!r}")

    log.info("Submitted job %d (%s)", job_id, script_path.name)
    return job_id


# ── Status ────────────────────────────────────────────────────────────────────

def job_status(job_id: int) -> str:
    """
    Return the current lifecycle state of a SLURM job.

    Strategy:
      1. squeue — fast path for active (pending/running) jobs.
      2. sacct  — covers completed, failed, cancelled, and timed-out jobs.
         sacct may take seconds to reflect a freshly-finished job; callers
         should treat 'unknown' as transient and retry.

    The distinction between 'failed' and 'cancelled' is meaningful:
      - 'failed'    → root-cause problem (bad INCAR, OOM, node failure, timeout)
      - 'cancelled' → user action or DependencyNeverSatisfied (knock-on effect)
    """
    # ── squeue (active jobs) ──────────────────────────────────────────────────
    try:
        sq = subprocess.run(
            ["squeue", "-j", str(job_id), "--noheader", "--format=%t"],
            capture_output=True, text=True,
        )
    except (FileNotFoundError, OSError) as exc:
        raise SlurmError(f"Command not found or failed to execute: {exc}") from exc
    if sq.returncode == 0 and sq.stdout.strip():
        code = sq.stdout.strip().split()[0]
        return _SQUEUE_MAP.get(code, "unknown")
    # squeue answered: the job is not in the queue (finished jobs leave it; once
    # purged, squeue reports "Invalid job id"). Otherwise squeue itself failed.
    squeue_answered = sq.returncode == 0 or "invalid job id" in sq.stderr.lower()

    # ── sacct (finished jobs) ─────────────────────────────────────────────────
    try:
        sa = subprocess.run(
            ["sacct", "-j", str(job_id), "--format=State", "--noheader", "-X",
             "--parsable2"],
            capture_output=True, text=True,
        )
    except (FileNotFoundError, OSError) as exc:
        raise SlurmError(f"Command not found or failed to execute: {exc}") from exc
    if sa.returncode != 0 or not sa.stdout.strip():
        log.warning("Could not determine status of job %d", job_id)
        return "unknown"

    # sacct can return multi-line output for array jobs; -X limits to the job
    # batch step. State may be "CANCELLED by 1234" — take only the first token.
    raw_state = sa.stdout.strip().splitlines()[0].split("|")[0].strip()
    state = raw_state.split()[0].upper()

    if state in _SACCT_ACTIVE:
        if squeue_answered:
            log.warning("sacct reports job %d as %s, but squeue does not list it",
                        job_id, raw_state)
            return "unknown"
        return _SACCT_ACTIVE[state]
    if state == "COMPLETED":
        return "completed"
    if "CANCEL" in state:
        return "cancelled"
    if state in _SACCT_FAILED:
        return "failed"

    log.warning("Unrecognised sacct state %r for job %d", raw_state, job_id)
    return "unknown"


def verified_job_status(job_id: int, calc_id: int) -> str:
    """
    job_status() for deciding whether to re-submit: retries while the state is
    'unknown' and raises SlurmError if it stays unknown, so the caller never
    re-submits a job that may still be running.
    """
    for attempt in range(1, _STATUS_ATTEMPTS + 1):
        status = job_status(job_id)
        if status != "unknown":
            return status
        if attempt < _STATUS_ATTEMPTS:
            log.info("State of job %d unknown — asking again in %.0f s",
                     job_id, _STATUS_RETRY_S)
            time.sleep(_STATUS_RETRY_S)
    raise SlurmError(
        f"Cannot determine the SLURM state of job {job_id} (calculation {calc_id}): "
        "neither squeue nor sacct knows it. Nothing was re-submitted for it. Run the "
        "pipeline again in a few minutes. If the job is gone for good (no sacct "
        "record), mark the calculation cancelled to re-submit it:\n"
        f"  sqlite3 <db_path> \"UPDATE dft_calculations SET status = 'cancelled' "
        f"WHERE DFTCalculationId = {calc_id}\""
    )


# ── Cancel ────────────────────────────────────────────────────────────────────

def cancel_job(job_id: int) -> None:
    """
    Cancel a SLURM job. No-ops silently if the job is already finished.

    Raises SlurmError only on unexpected scancel failures (not on
    "Invalid job id" which simply means the job is already gone).
    """
    try:
        result = subprocess.run(
            ["scancel", str(job_id)],
            capture_output=True, text=True,
        )
    except (FileNotFoundError, OSError) as exc:
        raise SlurmError(f"Command not found or failed to execute: {exc}") from exc
    if result.returncode != 0:
        stderr = result.stderr.strip()
        if "Invalid job id" in stderr or "has already finished" in stderr:
            log.debug("Job %d already finished; scancel is a no-op.", job_id)
            return
        raise SlurmError(
            f"scancel failed for job {job_id} (exit {result.returncode}): {stderr}"
        )
    log.info("Cancelled job %d", job_id)
