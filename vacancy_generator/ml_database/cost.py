# coding: utf-8
# Copied from vasp_pipeline/core/cost.py (convergence_calcs, commit c595414, 2026-12-21).
# Source file had no uncommitted changes at copy time.
# Changes: none.
"""
Computational cost of a calculation, from its OUTCAR(s).

Cores come from the header VASP writes at start-up:
    VASP 5 / 6.0-6.2   " running on   48 total cores"
    VASP 6.3+          " running   48 mpi-ranks, with    2 threads/rank, on    1 nodes"
                       (", with N threads/rank" only in OpenMP builds)
cores = MPI ranks × OpenMP threads per rank.

The wall time is "Elapsed time (sec):" of the timing block at the end of the OUTCAR,
which VASP writes only when it ends normally (also after a STOPCAR soft stop). A run
killed by SLURM (wall time, OOM, node failure) has none: its wall time stays unknown.

Stored in dft_calculations (schema: computational_cost_cpu_s = wall time × cores):
    cores                      cores of the last leg
    computational_cost_wall_s  sum of the legs' wall times
    computational_cost_cpu_s   sum of wall × cores over the legs
A relaxation continued with relaxation_restart is one calculation with several legs
(restart_<N>/OUTCAR, then OUTCAR); a leg without timing block is left out of the sums
(logged), so the cost is then a lower bound.

read_leg_cost()    — cores and wall time of one OUTCAR
calculation_cost() — CalcCost of one or more legs (None when nothing is known)
outcar_legs()      — restart_<N>/OUTCAR (by N) + OUTCAR of a calculation directory
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# ── OUTCAR patterns ───────────────────────────────────────────────────────────

_TOTAL_CORES_RE = re.compile(r"running\s+on\s+(\d+)\s+total\s+cores")
_MPI_RANKS_RE = re.compile(
    r"running\s+(\d+)\s+mpi-ranks(?:\s*,\s*with\s+(\d+)\s+threads/rank)?"
)
_ELAPSED_RE = re.compile(r"Elapsed\s+time\s+\(sec\):\s*(\d+(?:\.\d*)?)")

# The core count is in the first lines, the timing block in the last ones. Reading
# only both ends keeps this cheap for large MD OUTCARs.
_HEAD_BYTES = 16384
_TAIL_BYTES = 16384

_RESTART_DIR_RE = re.compile(r"^restart_(\d+)$")


# ── Data ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LegCost:
    """Cost of one VASP run (one OUTCAR); None when the OUTCAR does not say."""
    cores: int | None
    wall_s: float | None


@dataclass(frozen=True)
class CalcCost:
    """The three dft_calculations cost columns."""
    cores: int | None
    wall_s: float | None
    cpu_s: float | None


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_cores(text: str) -> int | None:
    """MPI ranks × threads per rank from the OUTCAR header text, or None."""
    match = _MPI_RANKS_RE.search(text)
    if match:
        ranks = int(match.group(1))
        threads = int(match.group(2)) if match.group(2) else 1
        return ranks * threads
    match = _TOTAL_CORES_RE.search(text)
    return int(match.group(1)) if match else None


def parse_wall_s(text: str) -> float | None:
    """Elapsed wall time in s from the OUTCAR timing block, or None."""
    matches = _ELAPSED_RE.findall(text)
    return float(matches[-1]) if matches else None


def _read_ends(path: Path) -> tuple[str, str]:
    """First _HEAD_BYTES and last _TAIL_BYTES of a file, decoded."""
    with open(path, "rb") as fh:
        head = fh.read(_HEAD_BYTES)
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(size - _TAIL_BYTES, 0))
        tail = fh.read()
    return (head.decode("utf-8", errors="replace"),
            tail.decode("utf-8", errors="replace"))


def read_leg_cost(outcar_path: str | Path) -> LegCost:
    """Cores and wall time of one OUTCAR (OSError when it cannot be read)."""
    head, tail = _read_ends(Path(outcar_path))
    return LegCost(cores=parse_cores(head), wall_s=parse_wall_s(tail))


# ── Calculation cost ──────────────────────────────────────────────────────────

def outcar_legs(calc_dir: str | Path) -> list[Path]:
    """OUTCARs of all legs of a calculation: restart_<N>/OUTCAR by N, then OUTCAR."""
    calc_dir = Path(calc_dir)
    archives: list[tuple[int, Path]] = []
    if calc_dir.is_dir():
        for p in calc_dir.iterdir():
            m = _RESTART_DIR_RE.match(p.name)
            if m and p.is_dir():
                archives.append((int(m.group(1)), p / "OUTCAR"))
    legs = [outcar for _, outcar in sorted(archives) if outcar.is_file()]
    current = calc_dir / "OUTCAR"
    if current.is_file():
        legs.append(current)
    return legs


def calculation_cost(outcars: list[Path]) -> CalcCost | None:
    """
    Cost of a calculation from the OUTCARs of its legs (in order).

    Unreadable OUTCARs and legs without timing block are logged and left out of the
    sums, which are then lower bounds. Returns None when no leg gives any information.
    """
    legs: list[tuple[Path, LegCost]] = []
    for path in outcars:
        try:
            legs.append((path, read_leg_cost(path)))
        except OSError as exc:
            log.warning("Cost: cannot read %s (%s) — left out", path, exc)
    if not legs:
        return None

    cores = legs[-1][1].cores
    wall_total = 0.0
    cpu_total = 0.0
    any_wall = False
    cpu_complete = True
    for path, leg in legs:
        if leg.wall_s is None:
            log.warning("Cost: no timing block in %s (VASP did not end normally) — "
                        "its wall time is unknown and left out", path)
            continue
        any_wall = True
        wall_total += leg.wall_s
        if leg.cores is None:
            log.warning("Cost: no core count in %s — CPU time not computed", path)
            cpu_complete = False
        else:
            cpu_total += leg.wall_s * leg.cores

    if cores is None and not any_wall:
        return None
    return CalcCost(
        cores=cores,
        wall_s=wall_total if any_wall else None,
        cpu_s=cpu_total if any_wall and cpu_complete else None,
    )


def cost_of_dir(calc_dir: str | Path) -> CalcCost | None:
    """
    calculation_cost() of all legs in a calculation directory. Never raises (the
    cost is bookkeeping; a collect job must not fail over it): any error is logged
    and gives None, which leaves the stored cost as it is.
    """
    try:
        return calculation_cost(outcar_legs(calc_dir))
    except Exception:  # noqa: BLE001 — see docstring
        log.warning("Cost of %s could not be determined — left as it is", calc_dir,
                    exc_info=True)
        return None
