# coding: utf-8
# Copied from vasp_pipeline/core/outcar.py (convergence_calcs, commit c595414, 2026-12-21).
# Source file had no uncommitted changes at copy time.
# Changes: additions only, everything copied is unchanged:
#   - last_forces(): public, numpy version of _last_force_table() (raises ValueError
#     without a TOTAL-FORCE table); needs the new numpy import.
#   - last_stress_kB() and its patterns IN_KB_RE, _KB_VALUE_RE: the six values of
#     the last "in kB" line, in VASP order XX YY ZZ XY YZ ZX.
#   - one paragraph about both in the module docstring.
"""
Shared OUTCAR energy parsing.

VASP prints three energies per electronic/ionic step (whole cell, eV):

    free  energy   TOTEN  =       F eV
    energy  without entropy=     E0  energy(sigma->0) =  E(sigma->0)

  F            — free energy, F = E0 - T*S. Forces and stress are consistent with F.
  E0           — energy without the smearing entropy term.
  E(sigma->0)  — extrapolation to zero smearing; (F + E0) / 2 for Gaussian smearing.
                 The ground-state estimate for extended systems; used as the pipeline's
                 total energy (same convention as pymatgen Vasprun.final_energy and
                 ASE get_potential_energy()).

The last occurrence of each line is the final value of the run.

last_scf_converged() tells whether the electronic loop of the LAST ionic step reached
EDIFF (not whether any step did): a run whose final SCF hit NELM, or that was killed
mid-SCF, is not converged even if earlier ionic steps were.

max_force_eV_per_A() returns the largest atomic force |F| of the last ionic step, from
the last TOTAL-FORCE table (VASP 5 and 6). Only VASP 6 also prints
"FORCES: max atom, RMS  a  b"; that line is the fallback for OUTCARs without a table.
With selective dynamics (slabs with fixed layers) pass free_atom_mask(POSCAR): atoms
fixed in all three directions are then left out, since VASP prints the (large, but
irrelevant) forces on frozen atoms too. The FORCES: fallback cannot apply the mask.
Additions in vacancy_generator (not in vasp_pipeline): last_forces() returns the whole
last TOTAL-FORCE table as an (n_atoms, 3) array, last_stress_kB() the six values of
the last "in kB" line as VASP prints them (XX YY ZZ XY YZ ZX, kB, sign as printed).
The conversion to the stress convention of ASE / MACE is in arrays.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Any whitespace between words: VASP prints "free energy    TOTEN" per SCF step and
# "free  energy   TOTEN" in the per-ionic-step summary.
TOTEN_RE = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-+]?\d*\.?\d+)\s*eV")
# Header of every electronic step: "--- Iteration    3(  12)  ---" = ionic 3, SCF 12
ITERATION_RE = re.compile(r"Iteration\s*(\d+)\s*\(\s*(\d+)\s*\)")
# Printed once per ionic step when the SCF loop reached EDIFF (VASP 5 and 6). An SCF
# loop that hits NELM prints nothing (VASP 5) or "aborting loop EDIFF was not reached
# (unconverged)" (VASP 6), which this does not match.
EDIFF_REACHED_RE = re.compile(r"aborting loop because EDIFF is reached")
# One LOOP+ line closes every ionic step (real OUTCARs indent it by 5 spaces)
LOOP_PLUS_RE = re.compile(r"^\s*LOOP\+:", re.MULTILINE)
# Header of the per-atom force table; its rows hold x y z fx fy fz
FORCE_TABLE_RE = re.compile(r"POSITION\s+TOTAL-FORCE")
# VASP 6 only: "FORCES: max atom, RMS     0.100000    0.050000" (max first)
FORCES_LINE_RE = re.compile(r"FORCES:\s*max atom, RMS\s+([\d.]+)\s+([\d.]+)")
# Stress line after the "FORCE on cell =-STRESS" table, once per ionic step:
# "  in kB     -15.97488   -16.36165    -6.35581     4.14452     0.80305    -2.47689"
IN_KB_RE = re.compile(r"^\s*in kB\s+(.*)$", re.MULTILINE)
# One number of that line. VASP's fixed-width format can glue two numbers together
# ("-1234.56789-1234.56789") or print asterisks on overflow; findall copes with the
# former, the latter leaves fewer than six numbers.
_KB_VALUE_RE = re.compile(r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?")
E0_SIGMA0_RE = re.compile(
    r"energy\s+without\s+entropy\s*=\s*([-+]?\d*\.?\d+)"
    r"\s+energy\(sigma->0\)\s*=\s*([-+]?\d*\.?\d+)"
)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class OutcarEnergies:
    free_energy_eV: float | None             # F (TOTEN)
    energy_without_entropy_eV: float | None  # E0
    energy_sigma0_eV: float | None           # E(sigma->0) — the pipeline's total energy


# ── Parser ────────────────────────────────────────────────────────────────────

def parse_energies(outcar_text: str) -> OutcarEnergies:
    """Return the final F, E0 and E(sigma->0) from OUTCAR text (None when absent)."""
    toten = TOTEN_RE.findall(outcar_text)
    e0_lines = E0_SIGMA0_RE.findall(outcar_text)
    e0, e_sigma0 = (float(v) for v in e0_lines[-1]) if e0_lines else (None, None)
    return OutcarEnergies(
        free_energy_eV=float(toten[-1]) if toten else None,
        energy_without_entropy_eV=e0,
        energy_sigma0_eV=e_sigma0,
    )


# ── SCF convergence ───────────────────────────────────────────────────────────

def _last_ionic_step(outcar_text: str) -> str:
    """
    The text of the last ionic step. With "Iteration n(m)" headers (every real
    OUTCAR): from the first SCF header of the highest ionic step to the end. Without
    them (abridged OUTCARs): the text after the last-but-one LOOP+ line when the run
    ends with a LOOP+ (finished step), else after the last LOOP+ (unfinished step).
    """
    headers = list(ITERATION_RE.finditer(outcar_text))
    if headers:
        last_ionic = headers[-1].group(1)
        start = next(m.start() for m in headers if m.group(1) == last_ionic)
        return outcar_text[start:]
    loops = list(LOOP_PLUS_RE.finditer(outcar_text))
    if not loops:
        return outcar_text
    tail = outcar_text[loops[-1].end():]
    if EDIFF_REACHED_RE.search(tail) or TOTEN_RE.search(tail):
        return tail                                     # an unfinished last step
    return outcar_text[loops[-2].end():] if len(loops) > 1 else outcar_text


def last_scf_converged(outcar_text: str) -> bool:
    """True when the SCF loop of the last ionic step reached EDIFF."""
    return bool(EDIFF_REACHED_RE.search(_last_ionic_step(outcar_text)))


# ── Forces ────────────────────────────────────────────────────────────────────

def _last_force_table(outcar_text: str) -> list[tuple[float, float, float]]:
    """(fx, fy, fz) per atom of the last complete TOTAL-FORCE table ([] when none)."""
    tables = list(FORCE_TABLE_RE.finditer(outcar_text))
    if not tables:
        return []
    lines = outcar_text[tables[-1].end():].splitlines()[2:]   # rest of header, dashes
    forces: list[tuple[float, float, float]] = []
    for line in lines:
        fields = line.split()
        if len(fields) != 6:
            break                                               # closing dashes
        try:
            fx, fy, fz = (float(v) for v in fields[3:])
        except ValueError:
            break
        forces.append((fx, fy, fz))
    return forces


def last_forces(outcar_text: str) -> np.ndarray:
    """
    Forces (eV/Å) of the last ionic step as an (n_atoms, 3) float64 array, in the
    atom order of the POSCAR, from the last TOTAL-FORCE table. Raises ValueError when
    the OUTCAR has no (non-empty) table. No selective-dynamics mask is applied: MLIP
    training wants the forces on every atom.
    """
    forces = _last_force_table(outcar_text)
    if not forces:
        raise ValueError("OUTCAR has no TOTAL-FORCE table")
    return np.array(forces, dtype=np.float64).reshape(-1, 3)


# ── Stress ────────────────────────────────────────────────────────────────────

def last_stress_kB(
    outcar_text: str,
) -> tuple[float, float, float, float, float, float] | None:
    """
    The six values of the last "in kB" line (the stress of the last ionic step), as
    VASP prints them: order XX YY ZZ XY YZ ZX, unit kB, VASP's sign (the negative of
    the stress tensor ASE uses; see arrays.stress_kB_to_voigt_eV_per_A3). None when
    the OUTCAR has no such line (e.g. a run killed before its first ionic step ended).
    Raises ValueError when the last line does not hold six numbers (asterisks on
    overflow): falling back to an earlier step would return a wrong stress.
    """
    lines = IN_KB_RE.findall(outcar_text)
    if not lines:
        return None
    values = _KB_VALUE_RE.findall(lines[-1])
    if len(values) != 6 or "*" in lines[-1]:
        raise ValueError(f"cannot read six stress values from 'in kB' line: {lines[-1]!r}")
    xx, yy, zz, xy, yz, zx = (float(v) for v in values)
    return xx, yy, zz, xy, yz, zx


def max_force_eV_per_A(outcar_text: str,
                       free_mask: list[bool] | None = None) -> float | None:
    """
    Largest |F| (eV/Å) of the last TOTAL-FORCE table, over the atoms with
    free_mask[i] True (all atoms when None or when its length does not match the
    table). Fallback without a table: the max of VASP 6's "FORCES:" line (all atoms).
    None when neither is present or no atom is free.
    """
    forces = _last_force_table(outcar_text)
    if forces:
        if free_mask is not None and len(free_mask) == len(forces):
            forces = [f for f, free in zip(forces, free_mask) if free]
        if not forces:
            return None
        return max((fx * fx + fy * fy + fz * fz) ** 0.5 for fx, fy, fz in forces)
    line = FORCES_LINE_RE.findall(outcar_text)
    return float(line[-1][0]) if line else None


def free_atom_mask(poscar: str | Path) -> list[bool] | None:
    """
    Per atom of a POSCAR with selective dynamics: True when at least one of its three
    flags is T. None without selective dynamics or when the file is missing/unreadable.
    """
    try:
        lines = Path(poscar).read_text(errors="replace").splitlines()
        row = 5
        if not lines[row].split()[0].lstrip("+-").isdigit():
            row += 1                                    # VASP 5 species-name line
        n_atoms = sum(int(v) for v in lines[row].split())
        row += 1
        if not lines[row].strip().lower().startswith("s"):
            return None                                 # no selective dynamics
        row += 2                                        # "Selective", Direct/Cartesian
        mask = []
        for line in lines[row:row + n_atoms]:
            flags = line.split()[3:6]
            if len(flags) != 3:
                return None
            mask.append(any(f.upper().startswith("T") for f in flags))
        return mask if len(mask) == n_atoms else None
    except (OSError, IndexError, ValueError):
        return None
