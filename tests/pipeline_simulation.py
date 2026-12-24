"""End-to-end simulation of the whole standalone package on a fake cluster.

One run of the example system (MgSc2Se4, one Mg vacancy, ``generate_migration_images.inp``)
from the DFT-input check to the finished ML database, as close to a real JUSTUS 2 run
as possible without SLURM or VASP:

1. Input folder from ``example_files/4x4x4`` (real POSCAR, POTCAR, KPOINTS). The
   unmodified INCAR goes through the DFT-input check (function and generator run);
   then a copy with only the needed change(s) is used.
2. A ``.inp`` written from ``generate_migration_images.inp`` with [dft_setup],
   [database] and [slurm] filled in.
3. Generation: ``python -m vacancy_generator.migration_runner`` (subprocess).
4. A fake cluster on PATH: ``sbatch``, ``squeue``, ``sacct``, ``scontrol``,
   ``scancel`` (one JSON state file), ``module`` (an eval'd ``modulecmd`` function,
   as Lmod / environment-modules), a VASP module whose ``vasp`` writes an OUTCAR
   for the folder's own POSCAR (derived from the real example OUTCAR), a fake HOME
   with a login profile and a venv whose ``python3`` is the ASE conda python.
   Jobs do not run on ``scontrol release``: the script drives the scheduler with
   "ticks" (start: queued -> running; finish: run every running job's script with
   bash, a few in parallel). So the submit rounds see queued, running and ended jobs.
5. Submission rounds with the real ``python -m vacancy_generator.ml_database.submit``.
6. Final checks of the database (energies, forces in POSCAR order, stress, cost,
   gzipped OUTCAR), cross-checked with ASE's OUTCAR reader, then dft_extraction.
7. A short report.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 ~/.conda/envs/ASE/bin/python tests/pipeline_simulation.py [--keep]

Options: --keep (keep the temp dir), --workers N (jobs run in parallel per tick,
default 4), --full (symmetry_reduction = false: every path and image, 289 structures,
~5 min), --seeds-per-image / --path-images (explicit overrides).

By default all generation keys stay as in the example, including symmetry_reduction =
true (63 structures, ~4.5 min). Runtime is dominated by the submission rounds (fake
scheduler ticks, and every job's collect_result imports pymatgen, ~6 s CPU): ~251 of
~271 s by default (measured 2026-12-24 on a busy machine), ~4.5 of ~4.6 min with --full.

Exit code 0 when every check passed, 1 otherwise (the temp dir is then kept).
No pytest; nothing in the repository is modified (example_files/ and input_files/
are only read).

The same file also implements the fake cluster tools: the wrapper scripts it writes
call ``python pipeline_simulation.py --fake <tool> ...`` (standard library only, so
they start quickly).
"""

from __future__ import annotations

# Only what the fake tools need is imported here: they are started hundreds of times
# (sbatch, scontrol, ...), so the rest is imported where it is used.
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3
    import subprocess

sys.dont_write_bytecode = True          # __pycache__ is tracked in this repository

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "example_files" / "4x4x4"
EXAMPLE_INP = REPO_ROOT / "generate_migration_images.inp"

# Environment variable that points the fake tools at the cluster folder
CLUSTER_ENV = "FAKE_CLUSTER_DIR"
STATE_FILE = "slurm_state.json"
CALLS_LOG = "slurm_calls.log"
CLUSTER_JSON = "cluster.json"

VASP_MODULE = "chem/vasp/6.2.1"          # the module of the example run (its .out)
OTHER_MODULES = ("chem/vasp/6.4.2", "chem/vasp/6.6.1")
SET_NAME = "MgSc2Se4_Mg1_migration"
FIRST_JOB_ID = 23_000_001
FAKE_USER = "simuser"

# Template (example OUTCAR) values the fake VASP replaces
TEMPLATE_CORES = 24
TEMPLATE_WALL_S = 1641.093


# ════════════════════════════════════════════════════════════════════════════
# Shared by the fake VASP and the checks: the "physics" of the fake calculation
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class Poscar:
    comment: str
    lattice: list[list[float]]           # rows a, b, c in Å (scale applied)
    species: list[str]
    counts: list[int]
    frac: list[tuple[float, float, float]]

    @property
    def n_atoms(self) -> int:
        return len(self.frac)

    @property
    def species_index(self) -> list[int]:
        return [k for k, n in enumerate(self.counts) for _ in range(n)]

    @property
    def volume(self) -> float:
        (a1, a2, a3), (b1, b2, b3), (c1, c2, c3) = self.lattice
        return abs(a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1)
                   + a3 * (b1 * c2 - b2 * c1))

    def cart(self, wrap: bool = True) -> list[tuple[float, float, float]]:
        out = []
        for f in self.frac:
            g = [x % 1.0 for x in f] if wrap else list(f)
            out.append(tuple(sum(g[i] * self.lattice[i][j] for i in range(3))
                             for j in range(3)))
        return out


def read_poscar(path: Path) -> Poscar:
    """Minimal VASP 5 POSCAR reader (Direct or Cartesian, optional Selective)."""
    lines = path.read_text().splitlines()
    scale = float(lines[1].split()[0])
    lattice = [[float(v) * scale for v in lines[i].split()[:3]] for i in (2, 3, 4)]
    species = lines[5].split()
    counts = [int(v) for v in lines[6].split()]
    row = 7
    if lines[row].strip().lower().startswith("s"):
        row += 1
    cartesian = lines[row].strip().lower()[0] in "ck"
    row += 1
    frac = []
    inv = _inverse(lattice) if cartesian else None
    for line in lines[row:row + sum(counts)]:
        xyz = [float(v) for v in line.split()[:3]]
        if cartesian:
            xyz = [sum(xyz[i] * scale * inv[i][j] for i in range(3)) for j in range(3)]
        frac.append((xyz[0], xyz[1], xyz[2]))
    return Poscar(lines[0].strip(), lattice, species, counts, frac)


def _inverse(m: list[list[float]]) -> list[list[float]]:
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def fake_forces(poscar: Poscar) -> list[tuple[float, float, float]]:
    """
    Forces (eV/Å) the fake VASP prints: a smooth function of each atom's own fractional
    position and species, drift removed, rounded to the 6 decimals VASP prints. Any
    permutation of the atoms changes the table, so the stored forces show the order.
    """
    raw = []
    for (x, y, z), k in zip(poscar.frac, poscar.species_index):
        raw.append((0.20 * math.sin(2 * math.pi * x) + 0.03 * (k + 1) * math.cos(2 * math.pi * (y + z)),
                    0.20 * math.sin(2 * math.pi * y) - 0.02 * (k + 1) * math.cos(2 * math.pi * x),
                    0.20 * math.sin(2 * math.pi * z) + 0.01 * math.cos(2 * math.pi * (x - y))))
    n = len(raw)
    mean = [sum(f[j] for f in raw) / n for j in range(3)]
    return [tuple(round(f[j] - mean[j], 6) + 0.0 for j in range(3)) for f in raw]


def fake_energies(forces: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """F (TOTEN), E0, E(sigma->0) as printed (8 decimals); E(sigma->0) = (F + E0) / 2."""
    sq = sum(fx * fx + fy * fy + fz * fz for fx, fy, fz in forces)
    free = round(-326.47495690 + 0.5 * sq, 8)
    return free, round(free + 0.00042, 8), round(free + 0.00021, 8)


def fake_stress_kB(forces: list[tuple[float, float, float]]) -> list[float]:
    """The "in kB" line (XX YY ZZ XY YZ ZX), six different values, 5 decimals."""
    sx = sum(f[0] ** 2 for f in forces)
    sy = sum(f[1] ** 2 for f in forces)
    sz = sum(f[2] ** 2 for f in forces)
    return [round(v, 5) for v in (-5.0 + 10 * sx, -6.0 + 10 * sy, -7.0 + 10 * sz,
                                  1.1, -2.2, 3.3)]


def fake_wall_s(cores: int) -> float:
    """Elapsed time the fake VASP prints: the example's, scaled ideally to `cores`."""
    return float(f"{TEMPLATE_WALL_S * TEMPLATE_CORES / cores:.3f}")


# ════════════════════════════════════════════════════════════════════════════
# Fake VASP
# ════════════════════════════════════════════════════════════════════════════

def _potcar_blocks(potcar_text: str) -> list[tuple[str, float]]:
    """(element, ZVAL) per POTCAR block, in order."""
    titles = re.findall(r"TITEL\s*=\s*\S+\s+(\S+)", potcar_text)
    zvals = re.findall(r"ZVAL\s*=\s*([\d.]+)", potcar_text)
    return [(t.split("_")[0], float(z)) for t, z in zip(titles, zvals)]


def _incar_tags(text: str) -> dict[str, str]:
    tags = {}
    for line in text.splitlines():
        line = re.split(r"[#!]", line, maxsplit=1)[0]
        for part in line.split(";"):
            if "=" in part:
                key, value = part.split("=", 1)
                tags[key.strip().upper()] = value.strip()
    return tags


def _replace_rows(lines: list[str], header_re: str, n_template: int,
                  new_rows: list[str], *, skip: int = 0) -> list[str]:
    """Replace the rows of every block whose header matches and that has exactly
    n_template rows (blank line or dashes end a block); skip = lines after the header
    before the rows."""
    out: list[str] = []
    i = 0
    header = re.compile(header_re)
    while i < len(lines):
        out.append(lines[i])
        if header.search(lines[i]):
            start = i + 1 + skip
            j = start
            while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith("---"):
                j += 1
            if j - start == n_template:
                out.extend(lines[i + 1:start])
                out.extend(new_rows)
                i = j
                continue
        i += 1
    return out


def build_outcar(template: str, poscar: Poscar, potcar_text: str, incar_text: str,
                 cores: int, mode: str) -> str:
    """The OUTCAR of the example run, rewritten for `poscar` (see module docstring)."""
    n_template = int(re.search(r"NIONS\s*=\s*(\d+)", template).group(1))
    template_counts = [int(v) for v in
                       re.search(r"ions per type =([\d ]+)", template).group(1).split()]
    n = poscar.n_atoms
    forces = fake_forces(poscar)
    free, e0, sigma0 = fake_energies(forces)
    stress = fake_stress_kB(forces)
    blocks = _potcar_blocks(potcar_text)
    nelect = sum(z * c for (_, z), c in zip(blocks, poscar.counts))
    icharg = _incar_tags(incar_text).get("ICHARG", "2").split()[0]
    scale = TEMPLATE_CORES / cores

    text = template
    sub = re.sub
    text = sub(r"running on\s+\d+ total cores", f"running on {cores:4d} total cores", text)
    text = sub(r"each k-point on\s+\d+ cores", f"each k-point on {cores:4d} cores", text)
    text = sub(r"(one band on NCORE=\s+1 cores,)\s+\d+ groups", rf"\g<1>{cores:5d} groups", text)
    text = sub(r"NIONS =\s*\d+", f"NIONS = {n:6d}", text)
    text = sub(r"ions per type =[\d ]+", "ions per type =          "
               + "".join(f"{c:4d}" for c in poscar.counts), text)
    text = sub(r"NELECT =\s+[\d.]+", f"NELECT = {nelect:12.4f}", text)
    text = sub(r"number of electron\s+[\d.]+", f"number of electron {nelect:15.7f}", text)
    text = sub(r"(?m)^(\s*ICHARG =\s*)\d+", lambda m: m.group(1) + icharg, text)
    text = sub(r"(?m)^( POSCAR =\s+).*$", lambda m: m.group(1) + poscar.comment, text)
    text = sub(r"(Elapsed time \(sec\):)\s*[\d.]+", lambda m: f"{m.group(1)}{TEMPLATE_WALL_S * scale:13.3f}", text)
    text = sub(r"(Total CPU time used \(sec\):)\s*([\d.]+)",
               lambda m: f"{m.group(1)}{float(m.group(2)) * scale:13.3f}", text)
    text = sub(r"(User time \(sec\):)\s*([\d.]+)",
               lambda m: f"{m.group(1)}{float(m.group(2)) * scale:13.3f}", text)

    lines = text.splitlines()
    frac_rows = [f"   {x % 1:10.8f}  {y % 1:10.8f}  {z % 1:10.8f}" for x, y, z in poscar.frac]
    cart = poscar.cart()
    cart_rows = [f"  {x:11.8f} {y:11.8f} {z:11.8f}" for x, y, z in cart]
    force_rows = [f"{x:13.5f}{y:13.5f}{z:13.5f}{fx:17.6f}{fy:14.6f}{fz:14.6f}"
                  for (x, y, z), (fx, fy, fz) in zip(cart, forces)]
    lines = _replace_rows(lines, r"position of ions in fractional coordinates \(direct lattice\)",
                          n_template, frac_rows)
    lines = _replace_rows(lines, r"position of ions in cartesian coordinates", n_template, cart_rows)
    lines = _replace_rows(lines, r"POSITION\s+TOTAL-FORCE", n_template, force_rows, skip=1)

    # LORBIT "total charge" table: one row per atom, the template row of its species
    template_rows: dict[int, str] = {}
    out: list[str] = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        if lines[i].startswith("# of ion") and i + 1 < len(lines) and lines[i + 1].startswith("---"):
            rows = []
            j = i + 2
            while j < len(lines) and not lines[j].startswith("---"):
                rows.append(lines[j])
                j += 1
            if len(rows) == n_template:
                first = 0
                for k, c in enumerate(template_counts):
                    template_rows[k] = rows[first]
                    first += c
                values = [[float(v) for v in template_rows[k].split()[1:]]
                          for k in poscar.species_index]
                out.append(lines[i + 1])
                out.extend(f"{a + 1:5d}    " + "".join(f"{v:8.3f}" for v in vals)
                           for a, vals in enumerate(values))
                out.append(lines[j])
                tot = [sum(col) for col in zip(*values)]
                out.append("tot     " + "".join(f"{v:8.3f}" for v in tot))
                i = j + 2
                continue
        i += 1
    lines = out

    # Stress, drift and energies of the (only) ionic step
    total_eV = [v * poscar.volume / 1602.1766208 for v in stress]
    for k, line in enumerate(lines):
        if line.startswith("  Total ") and k + 1 < len(lines) and "in kB" in lines[k + 1]:
            lines[k] = "  Total   " + "".join(f"{v:12.5f}" for v in total_eV)
            lines[k + 1] = "  in kB   " + "".join(f"{v:12.5f}" for v in stress)
        elif line.strip().startswith("external pressure ="):
            pressure = sum(stress[:3]) / 3
            lines[k] = f"  external pressure = {pressure:11.2f} kB  Pullay stress = {0:11.2f} kB"
        elif line.strip().startswith("total drift:"):
            drift = [sum(f[j] for f in forces) for j in range(3)]
            lines[k] = "    total drift:                         " + "".join(f"{v:14.6f}" for v in drift)
    summary = max(k for k, line in enumerate(lines) if "FREE ENERGIE OF THE ION-ELECTRON" in line)
    for k in range(summary, summary + 8):
        if "free  energy   TOTEN" in lines[k]:
            lines[k] = f"  free  energy   TOTEN  = {free:18.8f} eV"
        elif "energy  without entropy" in lines[k]:
            lines[k] = f"  energy  without entropy= {e0:17.8f}  energy(sigma->0) = {sigma0:17.8f}"

    text = "\n".join(lines) + "\n"
    if mode == "unconverged":
        # NELM reached: VASP 6 says so, computes forces anyway and ends normally
        text = text.replace(
            "------------------------ aborting loop because EDIFF is reached ----------------------------------------",
            "------------------------ aborting loop EDIFF was not reached (unconverged)  ----------------------------")
    elif mode == "crash":
        cut = re.search(r"-+ Iteration\s+1\(\s*10\)\s+-+", text)
        text = text[:cut.start()]
    return text


def fake_vasp(argv: list[str]) -> int:
    """`vasp` of the fake VASP module: writes OUTCAR, OSZICAR, CONTCAR, stdout."""
    cluster = Path(os.environ[CLUSTER_ENV])
    cfg = json.loads((cluster / CLUSTER_JSON).read_text())
    here = Path.cwd()
    print(" running on fake VASP (tests/pipeline_simulation.py)")
    for name in ("POSCAR", "INCAR", "POTCAR"):
        if not (here / name).is_file():
            print(f" ERROR: file {name} not found (or a broken link) in {here}")
            return 1
    incar = (here / "INCAR").read_text()
    if not (here / "KPOINTS").is_file() and "KSPACING" not in _incar_tags(incar):
        print(" ERROR: KPOINTS missing and no KSPACING (staging problem)")
        return 1
    poscar = read_poscar(here / "POSCAR")
    potcar = (here / "POTCAR").read_text(errors="replace")
    elements = [e for e, _ in _potcar_blocks(potcar)]
    if elements != poscar.species:
        # Real VASP only checks the number of species; the fake one is stricter
        print(f" ERROR (fake VASP check): POTCAR {elements} != POSCAR species {poscar.species}")
        return 1
    if _incar_tags(incar).get("ICHARG", "2").split()[0] in {"1", "11"} and not (here / "CHGCAR").is_file():
        print(" WARNING: ICHARG = 1 but no CHGCAR: falling back to atomic charge densities")
    mode = "normal"
    for name in ("unconverged", "crash"):
        listed = cluster / "control" / f"{name}.txt"
        if listed.is_file() and here.name in listed.read_text().split():
            mode = name
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
    cores = int(os.environ.get("SLURM_NTASKS_PER_NODE", str(TEMPLATE_CORES))) * nodes
    template = (Path(cfg["template_dir"]) / "OUTCAR").read_text()
    (here / "OUTCAR").write_text(build_outcar(template, poscar, potcar, incar, cores, mode))
    forces = fake_forces(poscar)
    free, e0, _ = fake_energies(forces)
    print(f" vasp.6.2.1 (fake)  POSCAR found :  {len(poscar.species)} types and {poscar.n_atoms:6d} ions")
    if mode == "crash":
        print(" ===================================================================================\n"
              " =   BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES\n"
              " =   EXIT CODE: 139 (fake crash, tests/pipeline_simulation.py)\n"
              " ===================================================================================")
        return 139
    (here / "OSZICAR").write_text(
        f"   1 F= {free:.8E} E0= {e0:.8E}  d E ={free:.6E}\n")
    shutil.copyfile(here / "POSCAR", here / "CONTCAR")
    print(f"   1 F= {free:.8E} E0= {e0:.8E}" + ("  (NELM reached)" if mode == "unconverged" else ""))
    return 0


# ════════════════════════════════════════════════════════════════════════════
# Fake SLURM (state in one JSON file, guarded by flock)
# ════════════════════════════════════════════════════════════════════════════

_SQUEUE_CODE = {"PENDING": "PD", "RUNNING": "R"}
_ACTIVE = ("PENDING", "RUNNING")


@contextmanager
def slurm_state(cluster: Path) -> Iterator[dict[str, Any]]:
    """Read-modify-write of the scheduler state under an exclusive flock."""
    path = cluster / STATE_FILE
    with open(cluster / (STATE_FILE + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.is_file() else {
            "next_id": FIRST_JOB_ID, "jobs": {}}
        yield state
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(path)


def _log_call(cluster: Path, tool: str, argv: list[str], rc: int) -> None:
    with open(cluster / CALLS_LOG, "a") as fh:
        fh.write(json.dumps({"tool": tool, "argv": argv, "rc": rc, "t": time.time()}) + "\n")


def _sbatch_directives(script: str) -> dict[str, str]:
    out = {}
    for line in script.splitlines()[1:]:
        if line.startswith("#SBATCH"):
            opt = line.split(None, 1)[1].strip()
            key, _, value = opt.partition("=")
            out[key.lstrip("-")] = value
        elif line.strip() and not line.startswith("#"):
            break
    return out


def fake_sbatch(cluster: Path, argv: list[str]) -> int:
    if "--version" in argv:
        print("slurm 23.02.7")
        return 0
    parsable = "--parsable" in argv
    hold = "--hold" in argv or "-H" in argv
    positional = [a for a in argv if not a.startswith("-")]
    if not positional:
        print("sbatch: error: no script given (fake sbatch reads no stdin)", file=sys.stderr)
        return 1
    script_path = Path(positional[-1]).resolve()
    if not script_path.is_file():
        print(f"sbatch: error: Unable to open file {positional[-1]}", file=sys.stderr)
        return 1
    script = script_path.read_text()
    if not script.startswith("#!"):
        print("sbatch: error: This does not look like a batch script.", file=sys.stderr)
        return 1
    directives = _sbatch_directives(script)
    cfg = json.loads((cluster / CLUSTER_JSON).read_text())
    user = os.environ.get("USER", "?")
    with slurm_state(cluster) as state:
        active = sum(1 for j in state["jobs"].values()
                     if j["user"] == user and j["state"] in _ACTIVE)
        if active >= cfg["max_submit_per_user"]:
            print("sbatch: error: QOSMaxSubmitJobPerUserLimit\n"
                  "sbatch: error: Batch job submission failed: Job violates accounting/QOS "
                  "policy (job submit limit, user's size and/or time limits)", file=sys.stderr)
            return 1
        job_id = state["next_id"]
        state["next_id"] += 1
        name = directives.get("job-name", script_path.name)

        def pattern(p: str | None, default: str) -> str:
            p = p or default
            p = p.replace("%j", str(job_id)).replace("%x", name).replace("%u", user)
            return str(Path.cwd() / p) if not os.path.isabs(p) else p

        state["jobs"][str(job_id)] = {
            "id": job_id, "name": name, "user": user, "script": str(script_path),
            "workdir": str(Path.cwd()),
            "stdout": pattern(directives.get("output"), "slurm-%j.out"),
            "stderr": pattern(directives.get("error"), directives.get("output") or "slurm-%j.out"),
            "nodes": int(directives.get("nodes", "1")),
            "ntasks_per_node": int(directives.get("ntasks-per-node", "1")),
            "state": "PENDING", "held": hold,
            "reason": "JobHeldUser" if hold else "Priority",
            "exit_code": None, "submit_time": time.time(),
        }
    print(f"{job_id}" if parsable else f"Submitted batch job {job_id}")
    return 0


def _opt(argv: list[str], *names: str) -> str | None:
    for k, a in enumerate(argv):
        for n in names:
            if a == n and k + 1 < len(argv):
                return argv[k + 1]
            if n.startswith("--") and a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def fake_squeue(cluster: Path, argv: list[str]) -> int:
    noheader = "-h" in argv or "--noheader" in argv
    user = _opt(argv, "-u", "--user")
    job_ids = _opt(argv, "-j", "--jobs")
    fmt = _opt(argv, "-o", "--format") or "%.18i %.9P %.8j %.8u %.2t %.10M %.6D %R"
    with slurm_state(cluster) as state:
        jobs = state["jobs"]
    if job_ids:
        wanted = [j for j in job_ids.split(",") if j]
        if any(j not in jobs for j in wanted):
            print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
            return 1
        selected = [jobs[j] for j in wanted]
    else:
        selected = list(jobs.values())
    selected = [j for j in selected if j["state"] in _ACTIVE and (not user or j["user"] == user)]

    def field_of(job: dict[str, Any], code: str) -> str:
        return {
            "i": str(job["id"]), "j": job["name"], "u": job["user"], "P": "cpu",
            "t": _SQUEUE_CODE[job["state"]], "T": job["state"],
            "r": job["reason"] if job["state"] == "PENDING" else "None",
            "R": f"({job['reason']})" if job["state"] == "PENDING" else "n0001",
            "M": "0:00", "D": str(job["nodes"]),
        }.get(code, "?")

    def render(job: dict[str, Any]) -> str:
        def one(m: re.Match) -> str:
            value = field_of(job, m.group(3))
            width = int(m.group(2)) if m.group(2) else 0
            return value.rjust(width) if m.group(1) else value.ljust(width)
        return re.sub(r"%(\.)?(\d*)([a-zA-Z])", one, fmt)

    if not noheader:
        print("JOBID NAME ST REASON")
    for job in sorted(selected, key=lambda j: j["id"]):
        print(render(job))
    return 0


def _sacct_state(job: dict[str, Any]) -> str:
    if job["state"] == "CANCELLED":
        return "CANCELLED by 1000"
    return job["state"]


def fake_sacct(cluster: Path, argv: list[str]) -> int:
    job_ids = (_opt(argv, "-j", "--jobs") or "").split(",")
    fmt = (_opt(argv, "--format", "-o") or "JobID,JobName,State,ExitCode").split(",")
    sep = "|" if "--parsable2" in argv or "-P" in argv else " "
    with slurm_state(cluster) as state:
        jobs = state["jobs"]
    for jid in job_ids:
        job = jobs.get(jid)
        if job is None:
            continue
        values = {"jobid": str(job["id"]), "jobname": job["name"], "state": _sacct_state(job),
                  "exitcode": f"{job['exit_code'] or 0}:0"}
        print(sep.join(values.get(f.lower(), "") for f in fmt))
    return 0


def fake_scontrol(cluster: Path, argv: list[str]) -> int:
    if not argv:
        return 1
    cmd, ids = argv[0], [i for a in argv[1:] for i in a.split(",") if i]
    with slurm_state(cluster) as state:
        for jid in ids:
            job = state["jobs"].get(jid)
            if job is None:
                print(f"scontrol: error: Invalid job id specified for job {jid}", file=sys.stderr)
                return 1
            if cmd == "release":
                if job["state"] != "PENDING":
                    print(f"scontrol: error: Job is no longer pending execution for job {jid}",
                          file=sys.stderr)
                    return 1
                job["held"], job["reason"] = False, "Priority"
            elif cmd == "hold":
                job["held"], job["reason"] = True, "JobHeldUser"
            elif cmd == "show":
                print(f"JobId={job['id']} JobName={job['name']} JobState={job['state']} "
                      f"Reason={job['reason']}")
            else:
                print(f"scontrol: fake: unsupported command {cmd}", file=sys.stderr)
                return 1
    return 0


def fake_scancel(cluster: Path, argv: list[str]) -> int:
    with slurm_state(cluster) as state:
        for jid in [a for a in argv if not a.startswith("-")]:
            job = state["jobs"].get(jid)
            if job is None:
                print(f"scancel: error: Kill job error on job id {jid}: Invalid job id specified",
                      file=sys.stderr)
                return 1
            if job["state"] in _ACTIVE:
                job["state"], job["held"] = "CANCELLED", False
    return 0


def fake_main(argv: list[str]) -> int:
    tool, args = argv[0], argv[1:]
    if tool == "vasp":
        return fake_vasp(args)
    cluster = Path(os.environ[CLUSTER_ENV])
    handler = {"sbatch": fake_sbatch, "squeue": fake_squeue, "sacct": fake_sacct,
               "scontrol": fake_scontrol, "scancel": fake_scancel}[tool]
    rc = handler(cluster, args)
    _log_call(cluster, tool, args, rc)
    return rc


# ════════════════════════════════════════════════════════════════════════════
# The fake cluster on disk
# ════════════════════════════════════════════════════════════════════════════

MODULECMD = r"""#!/bin/bash
# Fake modulecmd (tests/pipeline_simulation.py): prints shell code that the `module`
# function evals, like Lmod / environment-modules. Modules: $FAKE_CLUSTER_DIR/modules/<name>/bin
shift                                    # shell name (bash)
[ "$1" = "-t" ] && shift
sub=$1; shift
root="$FAKE_CLUSTER_DIR/modules"
case "$sub" in
  avail)
    { echo "$root:"
      (cd "$root" && find . -type d -name bin | sed -e 's#^\./##' -e 's#/bin$##' | sort) |
      while read -r m; do
        if [ $# -eq 0 ] || [ "$m" = "$1" ] || [[ "$m" == "$1"/* ]]; then echo "$m"; fi
      done; } >&2 ;;
  load)
    for m in "$@"; do
      if [ -d "$root/$m/bin" ]; then
        echo "export PATH=\"$root/$m/bin:\$PATH\"; export LOADEDMODULES=\"\${LOADEDMODULES:+\$LOADEDMODULES:}$m\";"
      else
        echo "echo 'Lmod has detected the following error: The following module(s) are unknown: \"$m\"' >&2; false;"
      fi
    done ;;
  purge)
    echo "PATH=\$(printf %s \"\$PATH\" | tr : '\n' | grep -v '^$root/' | paste -sd: -); export PATH; export LOADEDMODULES=;" ;;
  list)
    echo "echo \"Currently Loaded Modules: \$LOADEDMODULES\" >&2;" ;;
  *)
    echo "echo 'module: unknown subcommand $sub' >&2; false;" ;;
esac
"""


@dataclass
class Cluster:
    root: Path                  # the temp dir (login node working dir)
    dir: Path                   # fake cluster files
    bin: Path                   # sbatch, squeue, ... (always on PATH)
    home: Path                  # fake HOME
    venv: Path
    python: str
    env: dict[str, str] = field(default_factory=dict)

    @property
    def state_path(self) -> Path:
        return self.dir / STATE_FILE

    def state(self) -> dict[str, Any]:
        with slurm_state(self.dir) as state:
            return json.loads(json.dumps(state))

    def calls(self) -> list[dict[str, Any]]:
        path = self.dir / CALLS_LOG
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def control(self, name: str, folders: list[str]) -> None:
        (self.dir / "control" / f"{name}.txt").write_text("".join(f + "\n" for f in folders))


def _write_exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def build_cluster(root: Path, python: str, max_submit: int) -> Cluster:
    cdir = root / "cluster"
    cbin = cdir / "bin"
    home = root / "home" / FAKE_USER
    venv = home / "vacancy_generator_env"
    me = Path(__file__).resolve()
    for tool in ("sbatch", "squeue", "sacct", "scontrol", "scancel"):
        _write_exe(cbin / tool, f'#!/bin/bash\nexec {shlex.quote(python)} -B {shlex.quote(str(me))} '
                                f'--fake {tool} "$@"\n')
    _write_exe(cbin / "modulecmd", MODULECMD)
    for module in (VASP_MODULE, *OTHER_MODULES):
        _write_exe(cdir / "modules" / module / "bin" / "vasp",
                   f'#!/bin/bash\nexec {shlex.quote(python)} -B {shlex.quote(str(me))} --fake vasp "$@"\n')
    (cdir / "control").mkdir(parents=True, exist_ok=True)
    (cdir / CLUSTER_JSON).write_text(json.dumps({
        "template_dir": str(EXAMPLE_DIR), "max_submit_per_user": max_submit}))
    module_fn = f'() {{  eval "$({shlex.quote(str(cbin / "modulecmd"))} bash "$@")"; }}'
    # Login profile of the fake HOME: overrides the workstation's own `module`
    # function (environment-modules is installed here) with the fake one.
    home.mkdir(parents=True, exist_ok=True)
    (home / ".bash_profile").write_text(
        "# fake cluster login profile (tests/pipeline_simulation.py)\n"
        f'export PATH={shlex.quote(str(cbin))}:"$PATH"\n'
        f"module {module_fn}\n")
    # venv: bin/activate puts bin/ first; bin/python3 is the ASE conda python. A folder
    # listed in control/kill_before_collect.txt "loses its node" right before collect.
    kill_list = cdir / "control" / "kill_before_collect.txt"
    py_wrapper = (
        "#!/bin/bash\n"
        f"if [ -f {shlex.quote(str(kill_list))} ] && grep -qxF \"$(basename \"$PWD\")\" "
        f"{shlex.quote(str(kill_list))}; then\n"
        '    echo "slurmstepd: error: *** JOB CANCELLED DUE TO NODE FAILURE (fake) ***" >&2\n'
        "    exit 137\nfi\n"
        f'exec {shlex.quote(python)} "$@"\n')
    _write_exe(venv / "bin" / "python3", py_wrapper)
    _write_exe(venv / "bin" / "python", py_wrapper)
    (venv / "bin" / "activate").write_text(
        f"# fake venv (tests/pipeline_simulation.py)\nexport VIRTUAL_ENV={shlex.quote(str(venv))}\n"
        'export PATH="$VIRTUAL_ENV/bin:$PATH"\n')

    env = {k: v for k, v in os.environ.items()
           if not k.startswith("BASH_FUNC_") and k not in ("VIRTUAL_ENV", "PYTHONHOME")}
    env.update({
        "PATH": f"{cbin}:{env.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(home), "USER": FAKE_USER, "LOGNAME": FAKE_USER,
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO_ROOT),
        CLUSTER_ENV: str(cdir),
        "BASH_FUNC_module%%": module_fn,
    })
    return Cluster(root, cdir, cbin, home, venv, python, env)


def _run_job(cluster: Cluster, job: dict[str, Any]) -> int:
    import subprocess

    env = dict(cluster.env)
    env.update({
        "SLURM_JOB_ID": str(job["id"]), "SLURM_JOB_NAME": job["name"],
        "SLURM_JOB_NUM_NODES": str(job["nodes"]),
        "SLURM_NTASKS_PER_NODE": str(job["ntasks_per_node"]),
        "SLURM_NTASKS": str(job["nodes"] * job["ntasks_per_node"]),
        "SLURM_SUBMIT_DIR": job["workdir"], "SLURM_MEM_PER_CPU": "2000",
    })
    with open(job["stdout"], "a") as out, open(job["stderr"], "a") as err:
        proc = subprocess.run(["bash", job["script"]], cwd=job["workdir"], env=env,
                              stdout=out, stderr=err, timeout=600, check=False)
    return proc.returncode


def tick(cluster: Cluster, *, start: bool = True, finish: bool = True, workers: int = 4) -> dict[str, int]:
    """
    One scheduler step. start: every released PENDING job -> RUNNING. finish: every
    RUNNING job's script is run with bash (`workers` at a time), then COMPLETED (exit
    0) or FAILED. Returns counts.
    """
    from concurrent.futures import ThreadPoolExecutor

    counts = Counter()
    if start:
        with slurm_state(cluster.dir) as state:
            for job in state["jobs"].values():
                if job["state"] == "PENDING" and not job["held"]:
                    job["state"], job["reason"] = "RUNNING", "None"
                    counts["started"] += 1
    if finish:
        with slurm_state(cluster.dir) as state:
            running = [dict(j) for j in state["jobs"].values() if j["state"] == "RUNNING"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            codes = list(pool.map(lambda j: _run_job(cluster, j), running))
        with slurm_state(cluster.dir) as state:
            for job, rc in zip(running, codes):
                rec = state["jobs"][str(job["id"])]
                rec["state"] = "COMPLETED" if rc == 0 else "FAILED"
                rec["exit_code"] = rc
                counts[f"exit_{rc}"] += 1
                counts["finished"] += 1
    return dict(counts)


# ════════════════════════════════════════════════════════════════════════════
# The simulation
# ════════════════════════════════════════════════════════════════════════════

class SimulationError(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SimulationError(message)


@dataclass
class Report:
    timings: list[tuple[str, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    n_checks: int = 0

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"    NOTE: {text}")


REPORT = Report()


@contextmanager
def step(title: str) -> Iterator[None]:
    print(f"\n=== {title}")
    t0 = time.monotonic()
    yield
    dt = time.monotonic() - t0
    REPORT.timings.append((title, dt))
    print(f"    ({dt:.1f} s)")


def ok(message: str) -> None:
    REPORT.n_checks += 1
    print(f"    ok  {message}")


def run_cmd(cluster: Cluster, args: list[str], *, timeout: int = 900) -> subprocess.CompletedProcess:
    import subprocess

    return subprocess.run(args, cwd=cluster.root, env=cluster.env, capture_output=True,
                          text=True, timeout=timeout, check=False)


def set_key(lines: list[str], section: str, key: str, value: str) -> list[str]:
    """Set key = value in [section] of .inp lines (uncommenting a commented
    section header / key; the inline comment is kept)."""
    header = re.compile(rf"^#?\s*\[{re.escape(section)}\]")
    any_header = re.compile(r"^#?\s*\[\w+\]")      # a section header, commented or not
    start = next(i for i, line in enumerate(lines) if header.match(line))
    lines[start] = f"[{section}]"
    end = next((i for i in range(start + 1, len(lines)) if any_header.match(lines[i])),
               len(lines))
    key_re = re.compile(rf"^#?\s*{re.escape(key)}\s*=")
    for i in range(start + 1, end):
        if key_re.match(lines[i]):
            body = lines[i].lstrip("#").strip()
            comment = re.search(r"\s(#.*)$", body.split("=", 1)[1])
            lines[i] = f"{key:<16} = {value}" + (f"   {comment.group(1)}" if comment else "")
            return lines
    lines.insert(end, f"{key:<16} = {value}")
    return lines


def make_inp(root: Path, args: Any, *, input_dir: str, output_dir: str,
             set_name: str) -> str:
    lines = EXAMPLE_INP.read_text().splitlines()
    # [structure] poscar_file = ./input_files/POSCAR and [dft_setup] input_dir =
    # ./input_files stay relative, as in the example; the commands run in `root`.
    lines = set_key(lines, "dft_setup", "input_dir", input_dir)
    lines = set_key(lines, "output", "output_dir", output_dir)
    if args.path_images is not None:
        lines = set_key(lines, "migration", "path_images", str(args.path_images))
    if args.seeds_per_image is not None:
        lines = set_key(lines, "migration", "seeds_per_image", str(args.seeds_per_image))
    if args.full:
        lines = set_key(lines, "migration", "symmetry_reduction", "false")
    for key, value in (("enabled", "true"), ("db_path", "./ml_training.db"),
                       ("set_name", set_name), ("author", "pipeline_simulation"),
                       ("description", "tests/pipeline_simulation.py on a fake cluster")):
        lines = set_key(lines, "database", key, value)
    for key, value in (("vasp_module", VASP_MODULE), ("vasp_command", "vasp"),
                       ("slurm_nodes", "1"), ("slurm_ntasks", "48"),
                       ("slurm_time_single_point", "02:00:00"),
                       ("slurm_mem_per_cpu_mb", "2000"), ("email", ""),
                       ("venv_path", "~/vacancy_generator_env")):
        lines = set_key(lines, "slurm", key, value)
    return "\n".join(lines) + "\n"


def db_rows(db: Path) -> list[sqlite3.Row]:
    import sqlite3

    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM ml_training_configuration "
                            "ORDER BY config_index").fetchall()
    finally:
        conn.close()


def status_counts(rows: list[sqlite3.Row]) -> dict[str, int]:
    return dict(Counter(r["status"] for r in rows))


def lock_free(db: Path) -> bool:
    lock = db.with_name(db.name + ".submit.lock")
    if not lock.exists():
        return True
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def parse_summary(stdout: str) -> dict[str, int]:
    """'  <label>   <count>' lines of submit's summary -> {label: count}."""
    out = {}
    for line in stdout.splitlines():
        m = re.match(r"^\s{2}(\S.*?)\s{2,}(\d+)(\s|$)", line)
        if m:
            out[m.group(1).strip()] = int(m.group(2))
    return out


def summary_value(summary: dict[str, int], prefix: str) -> int | None:
    for label, value in summary.items():
        if label.startswith(prefix):
            return value
    return None


class Sim:
    def __init__(self, args: Any, root: Path):
        self.args = args
        self.root = root
        self.python = sys.executable
        self.inputs = root / "input_files"
        self.inp = root / "run.inp"
        self.out = root / SET_NAME
        self.db = root / "ml_training.db"
        self.cluster: Cluster | None = None
        self.n = 0
        self.order: list[str] = []          # folder names in config_index order
        self.fail_unconverged: list[str] = []
        self.fail_crash: list[str] = []
        self.kill_before_collect: list[str] = []
        self.round_no = 0

    # ── 1. Inputs ────────────────────────────────────────────────────────────
    def step_inputs(self) -> None:
        import difflib

        from pymatgen.core import Structure

        from vacancy_generator.dft_input_check import DftInputError, check_dft_inputs
        from vacancy_generator.file_input_package import load_single_point_inputs

        original = self.root / "input_files_unmodified"
        for d in (self.inputs, original):
            d.mkdir()
            for name in ("POSCAR", "POTCAR", "KPOINTS"):
                shutil.copyfile(EXAMPLE_DIR / name, d / name)
        shutil.copyfile(EXAMPLE_DIR / "INCAR", original / "INCAR")
        check((EXAMPLE_DIR / "POSCAR").read_bytes() == (REPO_ROOT / "input_files" / "POSCAR").read_bytes()
              or Structure.from_file(str(EXAMPLE_DIR / "POSCAR")) == Structure.from_file(str(REPO_ROOT / "input_files" / "POSCAR")),
              "example_files/4x4x4/POSCAR differs from input_files/POSCAR")
        ok("example POSCAR = input_files/POSCAR")

        structure = Structure.from_file(str(original / "POSCAR"))
        try:
            warnings = check_dft_inputs(load_single_point_inputs(str(original)), structure, {"Mg": 1})
        except DftInputError as exc:
            problems = exc.problems
            print("    DFT-input check of the UNMODIFIED example INCAR: rejected")
            for p in problems:
                print(f"      - {p}")
        else:
            problems = []
            print(f"    DFT-input check of the UNMODIFIED example INCAR: passed (warnings: {warnings})")
        REPORT.counts["unmodified_incar_problems"] = problems
        check(any("ICHARG = 1" in p for p in problems),
              f"expected the unmodified INCAR to be rejected for ICHARG = 1, got {problems}")
        ok(f"unmodified INCAR rejected ({len(problems)} problem(s)), ICHARG = 1 among them")

        # Only the needed change: ICHARG = 1 -> 2 (fresh start from atomic densities)
        incar = (EXAMPLE_DIR / "INCAR").read_text()
        fixed = re.sub(r"(?m)^ICHARG = 1\s*$", "ICHARG = 2", incar)
        check(fixed != incar, "could not find the line 'ICHARG = 1' in the example INCAR")
        (self.inputs / "INCAR").write_text(fixed)
        diff = list(difflib.unified_diff(incar.splitlines(), fixed.splitlines(),
                                         "example_files/4x4x4/INCAR", "input_files/INCAR", lineterm="", n=0))
        print("    INCAR change:\n" + "\n".join(f"      {d}" for d in diff))
        warnings = check_dft_inputs(load_single_point_inputs(str(self.inputs)), structure, {"Mg": 1})
        ok(f"changed INCAR passes the DFT-input check (warnings: {warnings or 'none'})")

    # ── 2./3. Input file and generation ─────────────────────────────────────
    def step_generate(self) -> None:
        import difflib
        import sqlite3

        self.cluster = build_cluster(self.root, self.python, max_submit=10**9)
        c = self.cluster

        # The generator with the unmodified INCAR must stop before writing anything
        (self.root / "rejected.inp").write_text(make_inp(
            self.root, self.args, input_dir="./input_files_unmodified",
            output_dir="./rejected_output", set_name=SET_NAME))
        proc = run_cmd(c, [self.python, "-m", "vacancy_generator.migration_runner", "rejected.inp"])
        check(proc.returncode == 1, f"generator with the unmodified INCAR: exit {proc.returncode}, "
                                    f"expected 1\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        check("ICHARG" in proc.stdout + proc.stderr, "generator did not name ICHARG")
        check(not (self.root / "rejected_output").exists(), "rejected run left an output dir")
        ok("generator with the unmodified INCAR: exit 1, ICHARG named, no output dir")
        if self.db.exists():
            rows = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True).execute(
                "SELECT COUNT(*) FROM ml_training_sets").fetchone()[0]
            REPORT.note(f"the rejected generator run left a database file ({rows} training sets)")
            check(rows == 0, "the rejected run registered a training set")

        text = make_inp(self.root, self.args, input_dir="./input_files",
                        output_dir=f"./{SET_NAME}", set_name=SET_NAME)
        self.inp.write_text(text)
        diff = difflib.unified_diff(EXAMPLE_INP.read_text().splitlines(), text.splitlines(),
                                    "generate_migration_images.inp", "run.inp", lineterm="", n=0)
        print("    run.inp vs generate_migration_images.inp:\n"
              + "\n".join(f"      {d}" for d in diff if not d.startswith("@@")))

        proc = run_cmd(c, [self.python, "-m", "vacancy_generator.migration_runner", "run.inp"])
        (self.root / "generation.log").write_text(proc.stdout + proc.stderr)
        check(proc.returncode == 0, f"generation failed (exit {proc.returncode}):\n"
                                    f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
        ok("generation: exit 0")
        m = re.search(r"Total written structures:\s*(\d+)", proc.stdout)
        check(m is not None, "no 'Total written structures' line in the generator output")
        n_written = int(m.group(1))
        summary_lines = re.findall(r"^\s{2}(\w+): (\d+)$", proc.stdout, re.MULTILINE)
        REPORT.counts["generation_summary"] = {k: int(v) for k, v in summary_lines}

        folders = sorted(d for d in self.out.iterdir() if d.is_dir() and (d / "POSCAR").is_file())
        self.n = len(folders)
        check(self.n == n_written, f"{self.n} structure folders, generator says {n_written}")
        import csv
        with open(self.out / "metadata.csv") as fh:
            meta = list(csv.DictReader(fh))
        written = [m for m in meta if m["poscar_file"]]
        rejected = [m for m in meta if m["record_type"].startswith("rejected")]
        check(len(written) == self.n and len(written) + len(rejected) == len(meta),
              f"metadata.csv: {len(written)} written + {len(rejected)} rejected of {len(meta)} "
              f"rows, {self.n} folders")
        check(self.n >= 12, f"only {self.n} structures; the rounds need at least 12")
        ok(f"{self.n} structure folders = 'Total written structures' = metadata.csv rows with a "
           f"POSCAR ({len(rejected)} more rows: rejected rattled seeds, no folder)")

        staged = {"INCAR": self.inputs / "INCAR", "POTCAR": EXAMPLE_DIR / "POTCAR",
                  "KPOINTS": EXAMPLE_DIR / "KPOINTS"}
        for name, source in staged.items():
            check((self.out / name).is_file() and not (self.out / name).is_symlink(),
                  f"staged {name} missing in the output dir")
            check((self.out / name).read_bytes() == source.read_bytes(), f"staged {name} differs")
        for d in folders:
            for name in staged:
                link = d / name
                check(link.is_symlink() and os.readlink(link) == f"../{name}",
                      f"{link}: not a relative link to ../{name}")
                check(link.resolve() == (self.out / name).resolve(), f"{link} resolves elsewhere")
            p = read_poscar(d / "POSCAR")
            check(p.species == ["Mg", "Sc", "Se"] and p.counts == [7, 16, 32],
                  f"{d.name}: species {p.species} {p.counts}, expected Mg Sc Se 7 16 32")
        ok("INCAR / POTCAR / KPOINTS staged once, relative links in every folder, "
           "every POSCAR Mg7 Sc16 Se32 in POTCAR order")

        marker = json.loads((self.out / "ml_database.json").read_text())
        check(Path(marker["db_path"]).resolve() == self.db.resolve(),
              f"ml_database.json db_path {marker['db_path']} != {self.db}")
        base = read_poscar(self.out / "base_structure.vasp")
        check(base.n_atoms == 56, f"base_structure.vasp has {base.n_atoms} atoms")
        ok(f"ml_database.json (set id {marker.get('MLTrainingSetId')}) and base_structure.vasp (56 atoms)")

        rows = db_rows(self.db)
        check(len(rows) == self.n, f"{len(rows)} rows in the database, {self.n} folders")
        check(all(r["status"] == "pending" and r["slurm_job_id"] is None and r["submitted_at"] is None
                  for r in rows), f"not all rows pending without job: {status_counts(rows)}")
        dirs = {Path(r["calculation_dir"]).name for r in rows}
        check(dirs == {d.name for d in folders}, "calculation_dir of the rows != the folders")
        check(all(Path(r["calculation_dir"]).is_absolute() for r in rows), "relative calculation_dir")
        reduced = json.loads((self.out / "summary.json").read_text())["migration_symmetry_reduction"]
        on_path = [r for r in rows if r["path_family"] is not None]
        check(all(r["symmetry_multiplicity"] is None for r in rows if r["path_family"] is None),
              "a base structure row has a symmetry_multiplicity")
        if reduced:
            check(on_path and all((r["symmetry_multiplicity"] or 0) >= 1 for r in on_path),
                  "symmetry_reduction is on, but a path row has no symmetry_multiplicity >= 1")
        else:
            check(all(r["symmetry_multiplicity"] is None for r in on_path),
                  "symmetry_reduction is off, but a path row has a symmetry_multiplicity")
        ok(f"symmetry_reduction = {str(reduced).lower()}: symmetry_multiplicity "
           f"{'filled in every path row' if reduced else 'NULL'}, NULL for the base structure")
        indices = [r["config_index"] for r in rows]
        check(len(set(indices)) == len(indices), "duplicate config_index")
        self.order = [Path(r["calculation_dir"]).name for r in rows]
        self.set_id = rows[0]["MLTrainingSetId"]
        ok(f"{len(rows)} rows, all 'pending', no job id, calculation_dir = folders")
        REPORT.counts["structures"] = self.n

        # Deliberate failures, by position in config_index order
        self.fail_unconverged = [self.order[2]]
        self.kill_before_collect = [self.order[5]]
        self.fail_crash = [self.order[self.n - 3]]
        print(f"    deliberate failures: unconverged SCF {self.fail_unconverged}, "
              f"VASP crash {self.fail_crash}, node lost before collect {self.kill_before_collect}")

    # ── 4. Fake cluster ──────────────────────────────────────────────────────
    def step_cluster(self) -> None:
        c = self.cluster
        limit = (2 * self.n) // 3
        cfg = json.loads((c.dir / CLUSTER_JSON).read_text())
        cfg["max_submit_per_user"] = limit
        (c.dir / CLUSTER_JSON).write_text(json.dumps(cfg))
        REPORT.counts["sbatch_limit"] = limit
        c.control("unconverged", self.fail_unconverged)
        c.control("crash", self.fail_crash)
        c.control("kill_before_collect", self.kill_before_collect)

        proc = run_cmd(c, ["bash", "-lc", f"module -t avail {VASP_MODULE}; type -t module"])
        check(VASP_MODULE in proc.stderr and "function" in proc.stdout,
              f"fake `module` not active in a login shell:\n{proc.stdout}\n{proc.stderr}")
        preamble = (f"module purge && module load {VASP_MODULE} && "
                    "source ~/vacancy_generator_env/bin/activate && command -v vasp python3 sbatch")
        proc = run_cmd(c, ["bash", "-lc", preamble])
        found = proc.stdout.split()
        check(proc.returncode == 0 and len(found) == 3 and found[0].startswith(str(c.dir / "modules"))
              and found[1].startswith(str(c.venv)), f"login-shell preamble:\n{proc.stdout}\n{proc.stderr}")
        proc = run_cmd(c, ["bash", "-c", "command -v vasp || echo no-vasp"])
        check("no-vasp" in proc.stdout, "vasp is on PATH without `module load`")
        ok(f"fake cluster: `module` function in login shells, vasp only after module load, "
           f"venv python3 -> {self.python}; sbatch refuses above {limit} active jobs")

    # ── 5. Submission rounds ─────────────────────────────────────────────────
    def submit(self, *extra: str, expect_rc: int = 0, label: str = "") -> dict[str, Any]:
        c = self.cluster
        self.round_no += 1
        before_calls = len(c.calls())
        before_rows = {r["MLTrainingConfigurationId"]: dict(r) for r in db_rows(self.db)}
        t0 = time.monotonic()
        proc = run_cmd(c, [self.python, "-m", "vacancy_generator.ml_database.submit", "run.inp", *extra])
        dt = time.monotonic() - t0
        log = self.root / f"submit_round{self.round_no}.log"
        log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        summary = parse_summary(proc.stdout)
        calls = c.calls()[before_calls:]
        sb = [x for x in calls if x["tool"] == "sbatch" and "--version" not in x["argv"]]
        rows = db_rows(self.db)
        print(f"  R{self.round_no} submit {' '.join(extra) or '(no options)'}  {label}: exit "
              f"{proc.returncode}, {dt:.1f} s; sbatch ok/failed {sum(x['rc'] == 0 for x in sb)}/"
              f"{sum(x['rc'] != 0 for x in sb)}, scontrol {sum(x['tool'] == 'scontrol' for x in calls)}, "
              f"squeue {sum(x['tool'] == 'squeue' for x in calls)}, sacct {sum(x['tool'] == 'sacct' for x in calls)}")
        for line in proc.stdout.strip().splitlines():
            print(f"      | {line}")
        if proc.returncode != expect_rc:
            tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
            raise SimulationError(f"round {self.round_no}: exit {proc.returncode}, expected "
                                  f"{expect_rc} (log {log}):\n{tail}")
        check(lock_free(self.db), f"round {self.round_no}: submit lock still held after the call")
        return {"proc": proc, "summary": summary, "calls": calls, "sbatch": sb,
                "rows": rows, "before": before_rows, "time": dt}

    def check_queue_consistency(self, where: str) -> None:
        """Every row's job id is its folder's newest job; no folder has two live jobs;
        no job is left held."""
        state = self.cluster.state()
        rows = db_rows(self.db)
        by_folder: dict[str, list[dict[str, Any]]] = {}
        for job in state["jobs"].values():
            by_folder.setdefault(Path(job["script"]).parent.name, []).append(job)
        for r in rows:
            name = Path(r["calculation_dir"]).name
            jobs = sorted(by_folder.get(name, []), key=lambda j: j["id"])
            if r["slurm_job_id"] is None:
                check(not jobs, f"{where}: {name} has jobs {[j['id'] for j in jobs]} but no job id in the DB")
                continue
            check(jobs and jobs[-1]["id"] == r["slurm_job_id"],
                  f"{where}: {name}: DB job {r['slurm_job_id']}, newest SLURM job "
                  f"{jobs[-1]['id'] if jobs else None}")
            check(jobs[-1]["name"] == f"vasp_sp_s{r['MLTrainingSetId']}_c{r['MLTrainingConfigurationId']}",
                  f"{where}: job name {jobs[-1]['name']}")
            check(r["submitted_at"] is not None, f"{where}: {name} has a job but no submitted_at")
            live = [j for j in jobs if j["state"] in _ACTIVE]
            check(len(live) <= 1, f"{where}: {name} has {len(live)} live jobs")
        held = [j["id"] for j in state["jobs"].values() if j["state"] == "PENDING" and j["held"]]
        check(not held, f"{where}: jobs left held: {held}")

    def step_submit(self) -> None:
        c = self.cluster
        n = self.n
        w = self.args.workers

        # R1: dry run — nothing changes
        r = self.submit("--dry-run", label="(nothing may change)")
        check(not r["sbatch"] and not any(x["tool"] in ("scontrol", "scancel") for x in r["calls"]),
              "dry run called sbatch / scontrol / scancel")
        check({k: dict(v) for k, v in ((x["MLTrainingConfigurationId"], x) for x in r["rows"])} == r["before"],
              "dry run changed the database")
        check(not any((self.out / f / "single_point.job").exists() for f in self.order),
              "dry run wrote a job script")
        # submit's summary always prints every count line (submit.Summary.format)
        would = summary_value(r["summary"], "would be submitted")
        check(would == n, f"dry run: 'would be submitted' {would}, expected {n}")
        ok(f"dry run: no SLURM call, database and folders unchanged, would submit {would}")

        # R2: --max-jobs 1 on the fresh set — exactly one job
        r = self.submit("--max-jobs", "1", label="(exactly one job)")
        ok_sb = [x for x in r["sbatch"] if x["rc"] == 0]
        check(len(ok_sb) == 1, f"--max-jobs 1 made {len(ok_sb)} submissions")
        with_job = [x for x in r["rows"] if x["slurm_job_id"] is not None]
        check(len(with_job) == 1 and with_job[0]["config_index"] == r["rows"][0]["config_index"],
              "--max-jobs 1 did not submit the first configuration")
        check(with_job[0]["status"] == "pending" and with_job[0]["submitted_at"], "row not pending/submitted_at")
        check(sum(x["tool"] == "scontrol" and x["argv"][:1] == ["release"] and x["rc"] == 0
                  for x in r["calls"]) == 1, "the job was not released exactly once")
        self.check_queue_consistency("after --max-jobs 1")
        script = (self.out / self.order[0] / "single_point.job").read_text()
        for needle in (f"module load {VASP_MODULE}", f"source {c.venv}/bin/activate",
                       f"export PYTHONPATH={REPO_ROOT}", "#SBATCH --ntasks-per-node=48",
                       "#SBATCH --time=02:00:00", "#SBATCH --mem-per-cpu=2000M",
                       "vasp > vasp.log 2>&1", "collect_result",
                       f"--db-path {self.db.resolve()}"):
            check(needle in script, f"single_point.job lacks {needle!r}")
        ok("--max-jobs 1: one job (first configuration), held -> recorded -> released; "
           "job script has module, venv (~ expanded), PYTHONPATH, [slurm] values")

        print(f"  tick: start -> {tick(c, finish=False, workers=w)}")

        # R3: no cap — runs into the (fake) per-user submit limit
        limit = REPORT.counts["sbatch_limit"]
        r = self.submit(expect_rc=1, label=f"(fake sbatch limit {limit} active jobs)")
        ok_sb = [x for x in r["sbatch"] if x["rc"] == 0]
        bad_sb = [x for x in r["sbatch"] if x["rc"] != 0]
        check(len(ok_sb) == limit - 1 and len(bad_sb) == 1,
              f"expected {limit - 1} submissions and 1 refused sbatch, got {len(ok_sb)}/{len(bad_sb)}")
        rows = r["rows"]
        check(rows[0]["status"] == "running", f"first row is {rows[0]['status']}, expected running")
        with_job = [x for x in rows if x["slurm_job_id"] is not None]
        check(len(with_job) == limit, f"{len(with_job)} rows with a job, expected {limit}")
        refused = rows[limit]
        check(refused["slurm_job_id"] is None and refused["status"] == "pending",
              "the row whose sbatch was refused changed")
        check("sbatch failed" in r["proc"].stdout + r["proc"].stderr or "QOSMaxSubmit" in r["proc"].stdout + r["proc"].stderr,
              "the sbatch error is not reported")
        self.check_queue_consistency("after the refused sbatch")
        ok(f"no cap: {limit - 1} submitted, sbatch refused at the limit -> exit 1, refused row "
           "unchanged, first row pending -> running")

        # A second call while one holds the lock stops at once
        lock = self.db.with_name(self.db.name + ".submit.lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            before = len(c.calls())
            proc = run_cmd(c, [self.python, "-m", "vacancy_generator.ml_database.submit", "run.inp"])
            check(proc.returncode == 1 and "another submit is running" in proc.stdout + proc.stderr,
                  f"submit with the lock taken: exit {proc.returncode}")
            check(len(c.calls()) == before, "submit with the lock taken called SLURM")
        finally:
            os.close(fd)
        ok("lock taken: submit stops at once (exit 1, no SLURM call)")

        t0 = time.monotonic()
        print(f"  tick: start+finish -> {tick(c, workers=w)}  ({time.monotonic() - t0:.0f} s)")
        rows = {Path(x["calculation_dir"]).name: x for x in db_rows(self.db)}
        check(rows[self.fail_unconverged[0]]["status"] == "failed", "unconverged row not failed")
        check(rows[self.kill_before_collect[0]]["status"] == "pending",
              "node-lost row should still be pending (its collect never ran)")

        # R4: collect the lost one, leave the failed one, submit the rest
        r = self.submit(label="(collect the lost job, submit the rest)")
        ok_sb = [x for x in r["sbatch"] if x["rc"] == 0]
        check(len(ok_sb) == n - limit, f"{len(ok_sb)} submitted, expected {n - limit}")
        rows = {Path(x["calculation_dir"]).name: x for x in r["rows"]}
        lost = rows[self.kill_before_collect[0]]
        check(lost["status"] == "completed" and lost["free_energy_eV"] is not None,
              f"the node-lost row was not collected by submit ({lost['status']})")
        collected = summary_value(r["summary"], "collected now")
        check(collected == 1, f"'collected now' {collected}, expected 1")
        check(rows[self.fail_unconverged[0]]["status"] == "failed", "failed row was touched")
        failed_count = summary_value(r["summary"], "failed")
        check(failed_count == 1, f"summary failed {failed_count}, expected 1")
        self.check_queue_consistency("after round 4")
        ok(f"ended job with finished OUTCAR collected by submit; failed row left; "
           f"{n - limit} submitted")

        print(f"  tick: start -> {tick(c, finish=False, workers=w)}")
        # R5: status refresh while the jobs run
        r = self.submit(label="(jobs running: pending -> running)")
        check(not r["sbatch"], "submitted although nothing was left")
        running = [x for x in r["rows"] if x["status"] == "running"]
        check(len(running) == n - limit, f"{len(running)} rows running, expected {n - limit}")
        ok(f"{n - limit} rows pending -> running, nothing submitted")

        t0 = time.monotonic()
        print(f"  tick: finish -> {tick(c, start=False, workers=w)}  ({time.monotonic() - t0:.0f} s)")
        # R6: everything ended: 2 failed
        r = self.submit(label="(all ended)")
        check(not r["sbatch"], "submitted without --rerun-failed")
        counts = status_counts(r["rows"])
        check(counts == {"completed": n - 2, "failed": 2}, f"statuses {counts}, expected {n - 2} completed, 2 failed")
        failed_rows = {Path(x["calculation_dir"]).name for x in r["rows"] if x["status"] == "failed"}
        check(failed_rows == set(self.fail_unconverged + self.fail_crash), f"failed rows {failed_rows}")
        ok(f"{n - 2} completed, the 2 deliberate failures failed, nothing submitted")

        # Fix the cause, rerun the failed ones
        c.control("unconverged", [])
        c.control("crash", [])
        before = {Path(x["calculation_dir"]).name: x for x in r["rows"]}
        r = self.submit("--rerun-failed", label="(after fixing the cause)")
        ok_sb = [x for x in r["sbatch"] if x["rc"] == 0]
        check(len(ok_sb) == 2, f"--rerun-failed submitted {len(ok_sb)}, expected 2")
        rows = {Path(x["calculation_dir"]).name: x for x in r["rows"]}
        for name in self.fail_unconverged + self.fail_crash:
            row = rows[name]
            check(row["status"] == "pending" and row["slurm_job_id"] != before[name]["slurm_job_id"],
                  f"{name}: rerun not recorded ({row['status']}, job {row['slurm_job_id']})")
            check(row["free_energy_eV"] is None and row["outcar_gz"] is None and row["converged"] is None,
                  f"{name}: old result not cleared at the resubmission")
            check(row["submitted_at"] > before[name]["submitted_at"], f"{name}: submitted_at not renewed")
        reruns = re.search(r"(\d+) of them reruns", r["proc"].stdout)
        check(reruns is not None and int(reruns.group(1)) == 2,
              "summary does not say 2 reruns")
        self.check_queue_consistency("after --rerun-failed")
        ok("--rerun-failed: 2 resubmitted with new job ids, old results cleared, submitted_at renewed")

        print(f"  tick: start+finish -> {tick(c, workers=w)}")
        r = self.submit(label="(final)")
        check(not r["sbatch"], "final round submitted something")
        counts = status_counts(r["rows"])
        check(counts == {"completed": n}, f"final statuses {counts}")
        completed = summary_value(r["summary"], "completed")
        check(completed == n, f"summary completed {completed}, expected {n}")
        self.check_queue_consistency("final")

        # No folder submitted twice (only the two reruns have a second job)
        state = c.state()
        per_folder = Counter(Path(j["script"]).parent.name for j in state["jobs"].values())
        twice = {k for k, v in per_folder.items() if v > 1}
        check(twice == set(self.fail_unconverged + self.fail_crash) and max(per_folder.values()) == 2
              and len(per_folder) == n, f"jobs per folder: {dict(Counter(per_folder.values()))}, twice: {twice}")
        live = [j for j in state["jobs"].values() if j["state"] in _ACTIVE]
        check(not live, f"jobs still in the queue: {len(live)}")
        all_calls = c.calls()
        REPORT.counts["sbatch_ok"] = sum(x["tool"] == "sbatch" and x["rc"] == 0 and "--version" not in x["argv"] for x in all_calls)
        REPORT.counts["sbatch_refused"] = sum(x["tool"] == "sbatch" and x["rc"] != 0 for x in all_calls)
        REPORT.counts["slurm_calls"] = dict(Counter(x["tool"] for x in all_calls))
        REPORT.counts["submit_rounds"] = self.round_no
        REPORT.counts["job_exit_codes"] = dict(Counter(j["exit_code"] for j in state["jobs"].values()))
        ok(f"all {n} completed; {len(state['jobs'])} jobs for {n} folders (only the 2 reruns twice); queue empty")

    # ── 6. Final database checks ─────────────────────────────────────────────
    def step_database(self) -> None:
        import gzip
        import io

        import numpy as np

        from vacancy_generator.ml_database.db_interface import check_database

        check_database(self.db)
        ok("check_database passes")
        rows = db_rows(self.db)
        cores = 48
        wall = fake_wall_s(cores)
        n_atoms = set()
        for r in rows:
            d = Path(r["calculation_dir"])
            p = read_poscar(d / "POSCAR")
            forces = np.load(io.BytesIO(r["forces_eV_per_A"]), allow_pickle=False)
            stress = np.load(io.BytesIO(r["stress_eV_per_A3"]), allow_pickle=False)
            check(forces.shape == (p.n_atoms, 3) and forces.dtype == np.float64,
                  f"{d.name}: forces {forces.shape} {forces.dtype}")
            check(stress.shape == (6,), f"{d.name}: stress shape {stress.shape}")
            expected = np.array(fake_forces(p))
            check(np.allclose(forces, expected, atol=1e-9, rtol=0),
                  f"{d.name}: stored forces are not those of the POSCAR atoms in order "
                  f"(max diff {np.abs(forces - expected).max():.3g})")
            free, e0, sigma0 = fake_energies(fake_forces(p))
            check(abs(r["free_energy_eV"] - free) < 1e-7 and abs(r["energy_without_entropy_eV"] - e0) < 1e-7
                  and abs(r["total_energy_eV"] - sigma0) < 1e-7,
                  f"{d.name}: energies {r['free_energy_eV']} {r['energy_without_entropy_eV']} {r['total_energy_eV']}")
            kb = fake_stress_kB(fake_forces(p))
            voigt = -np.array([kb[0], kb[1], kb[2], kb[4], kb[5], kb[3]]) * 0.1 / 160.21766208
            check(np.allclose(stress, voigt, atol=1e-12, rtol=0), f"{d.name}: stress {stress} != {voigt}")
            check(r["converged"] == 1, f"{d.name}: converged {r['converged']}")
            check(abs(r["max_force_eV_per_A"] - float(np.linalg.norm(expected, axis=1).max())) < 1e-6,
                  f"{d.name}: max_force {r['max_force_eV_per_A']}")
            check(r["cores"] == cores and abs(r["computational_cost_total_seconds"] - wall) < 1e-6
                  and abs(r["computational_cost_cpu_seconds"] - wall * cores) < 1e-3,
                  f"{d.name}: cost {r['cores']} {r['computational_cost_total_seconds']} "
                  f"{r['computational_cost_cpu_seconds']}")
            check(gzip.decompress(r["outcar_gz"]) == (d / "OUTCAR").read_bytes(),
                  f"{d.name}: outcar_gz is not the folder's OUTCAR")
            check(r["calculated_at"] and r["slurm_job_id"] and r["submitted_at"], f"{d.name}: timestamps")
            n_atoms.add(p.n_atoms)
        check(n_atoms == {55}, f"atom counts {n_atoms}, expected 55")
        ok(f"all {len(rows)} rows: F/E0/E(sigma->0), forces (55, 3) in POSCAR atom order, stress (6,) "
           f"in ASE Voigt eV/Å^3, converged, max force, cores {cores}, wall {wall} s, cpu {wall * cores:.1f} s, "
           "gzipped OUTCAR = folder OUTCAR")

        # Independent cross-check with ASE's OUTCAR reader (3 rows)
        try:
            from ase.io import read as ase_read
        except ImportError:
            REPORT.note("ase not importable: ASE cross-check skipped")
            return
        sample = [rows[0], rows[len(rows) // 2], rows[-1]]
        for r in sample:
            d = Path(r["calculation_dir"])
            atoms = ase_read(str(d / "OUTCAR"), format="vasp-out", index=-1)
            forces = np.load(io.BytesIO(r["forces_eV_per_A"]))
            stress = np.load(io.BytesIO(r["stress_eV_per_A3"]))
            poscar_symbols = [s for s, c_ in zip(read_poscar(d / "POSCAR").species,
                                                 read_poscar(d / "POSCAR").counts) for _ in range(c_)]
            check(atoms.get_chemical_symbols() == poscar_symbols, f"{d.name}: ASE species order")
            check(np.allclose(atoms.get_forces(), forces, atol=1e-9), f"{d.name}: ASE forces differ")
            check(np.allclose(atoms.get_stress(voigt=True), stress, atol=1e-9),
                  f"{d.name}: ASE stress {atoms.get_stress()} != DB {stress}")
            check(abs(atoms.calc.get_property("free_energy", atoms) - r["free_energy_eV"]) < 1e-7,
                  f"{d.name}: ASE free energy differs from free_energy_eV")
            check(abs(atoms.get_potential_energy() - r["total_energy_eV"]) < 1e-7,
                  f"{d.name}: ASE energy {atoms.get_potential_energy()} != total_energy_eV {r['total_energy_eV']}")
        ok("ASE's OUTCAR reader agrees on 3 rows: species order, forces, stress (sign, Voigt order, "
           "unit), free energy = free_energy_eV, energy = total_energy_eV (E(sigma->0))")

    def step_extraction(self) -> None:
        proc = run_cmd(self.cluster, [self.python, "-m", "vacancy_generator.dft_extraction.runner",
                                      str(self.out)])
        csv_path = self.out / "dft_results.csv"
        if proc.returncode != 0 or not csv_path.is_file():
            REPORT.note(f"dft_extraction: exit {proc.returncode}, no dft_results.csv "
                        f"({(proc.stderr or proc.stdout).strip()[-300:]})")
            return
        import csv
        with open(csv_path) as fh:
            statuses = Counter(row.get("status") for row in csv.DictReader(fh))
        REPORT.counts["dft_extraction"] = dict(statuses)
        print(f"    dft_extraction (informational): exit 0, statuses {dict(statuses)} "
              "(no vasprun.xml is written by the fake VASP)")


def measure_example_outputs() -> dict[str, Any]:
    """Output volume of the example single point (for the report)."""
    sizes = {p.name: p.stat().st_size for p in EXAMPLE_DIR.iterdir() if p.is_file()}
    incar = _incar_tags((EXAMPLE_DIR / "INCAR").read_text())
    return {"sizes": sizes, "incar": incar}


def print_report(sim: Sim, total: float) -> None:
    print("\n" + "=" * 78)
    print("REPORT")
    print("=" * 78)
    c = REPORT.counts
    print(f"structures generated / registered / completed: {c.get('structures')}")
    print(f"generation summary: {c.get('generation_summary')}")
    print(f"submit rounds: {c.get('submit_rounds')}, successful sbatch: {c.get('sbatch_ok')}, "
          f"refused sbatch: {c.get('sbatch_refused')} (fake limit {c.get('sbatch_limit')})")
    print(f"fake SLURM calls: {c.get('slurm_calls')}")
    print(f"job exit codes: {c.get('job_exit_codes')}")
    if "dft_extraction" in c:
        print(f"dft_extraction statuses: {c['dft_extraction']}")
    print(f"checks passed: {REPORT.n_checks}")
    print("timings:")
    for title, dt in REPORT.timings:
        print(f"  {dt:7.1f} s  {title}")
    print(f"  {total:7.1f} s  total")
    ex = measure_example_outputs()
    big = {k: v for k, v in sorted(ex["sizes"].items(), key=lambda kv: -kv[1]) if v > 50_000}
    per_point = sum(v for k, v in ex["sizes"].items() if k not in ("POTCAR",) and not k.startswith("test_calc"))
    print("example single point (example_files/4x4x4): "
          + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in big.items()))
    print(f"  outputs per single point ~{per_point / 1e6:.0f} MB (LORBIT = {ex['incar'].get('LORBIT')}, "
          f"NEDOS = {ex['incar'].get('NEDOS')}): x {c.get('structures')} structures of this run "
          f"= ~{per_point * (c.get('structures') or 0) / 1e9:.1f} GB, x 289 (the example input without "
          f"symmetry_reduction, --full) = ~{per_point * 289 / 1e9:.1f} GB")
    if REPORT.notes:
        print("notes:")
        for note in REPORT.notes:
            print(f"  - {note}")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--fake"]:
        return fake_main(argv[1:])
    import argparse
    import tempfile

    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", action="store_true", help="keep the temp dir")
    parser.add_argument("--workers", type=int, default=4, help="jobs run in parallel per tick")
    parser.add_argument("--full", action="store_true",
                        help="symmetry_reduction = false: every path and image "
                             "(289 structures, ~5 min); default: the example as it is "
                             "(symmetry_reduction = true, 63 structures, ~4.5 min)")
    parser.add_argument("--seeds-per-image", type=int, default=None,
                        help="override seeds_per_image of the example (8)")
    parser.add_argument("--path-images", type=int, default=None,
                        help="override path_images of the example (default: keep, 8)")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    root = Path(tempfile.mkdtemp(prefix="pipeline_sim_"))
    check(not re.search(r"[\s%]", str(root)), f"temp dir {root} has whitespace or %")
    print(f"Pipeline simulation in {root}\npython: {sys.executable}")
    print(f"path_images = {args.path_images or 'as in the example (8)'}, seeds_per_image = "
          f"{args.seeds_per_image if args.seeds_per_image is not None else 'as in the example (8)'}"
          f", symmetry_reduction = {'false (--full)' if args.full else 'as in the example'}"
          f", {args.workers} job(s) in parallel")
    sim = Sim(args, root)
    t0 = time.monotonic()
    failed = False
    try:
        with step("1. inputs and DFT-input check"):
            sim.step_inputs()
        with step("2./3. run.inp and generation"):
            sim.step_generate()
        with step("4. fake cluster"):
            sim.step_cluster()
        with step("5. submission rounds"):
            sim.step_submit()
        with step("6. database checks"):
            sim.step_database()
        with step("6b. dft_extraction (informational)"):
            sim.step_extraction()
    except (SimulationError, AssertionError) as exc:
        failed = True
        print(f"\nFAILED: {exc}")
    except Exception as exc:  # noqa: BLE001 — report and keep the temp dir
        failed = True
        import traceback
        traceback.print_exc()
        print(f"\nFAILED with {type(exc).__name__}: {exc}")
    total = time.monotonic() - t0
    if not failed:
        print_report(sim, total)
    if failed or args.keep:
        print(f"\ntemp dir kept: {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    print("\nRESULT:", "FAILED" if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
