"""
Array and structure (de)serialisation for the ML training tables, and the stress
unit/sign conversion from VASP's OUTCAR to the convention MACE trains on.

Stress
------
stress_kB_to_voigt_eV_per_A3() turns the six values of VASP's "in kB" line
(outcar.last_stress_kB: order XX YY ZZ XY YZ ZX, kB) into the 6-vector ASE's VASP
reader produces and MACE reads (eV/Å³, Voigt order xx yy zz yz xz xy, ASE sign).

Arrays (forces, stress)
-----------------------
array_to_npy_bytes() / npy_bytes_to_array(): a float64 array as the bytes of a .npy
file (np.save into memory), never pickled, so a BLOB column can be read back with
numpy alone.

Structures
----------
structure_to_hdf5_bytes() / hdf5_bytes_to_structure(): a pymatgen Structure as the
bytes of an in-memory HDF5 file (h5py). PROVISIONAL layout, may still change before
real data is stored (bump the format string when it does):

    /lattice       (3, 3) float64   Å, rows = lattice vectors a, b, c
    /species       (n,)   variable-length UTF-8 strings, element symbols
    /frac_coords   (n, 3) float64   fractional coordinates
    attribute format = "vacancy_generator.structure.v1"   (on the root group)

The atom order is kept exactly: forces and the structure must match atom by atom.
Only ordered structures (one element per site, occupancy 1) are accepted; oxidation
states are dropped (only the element symbol is stored). Fractional coordinates are
stored as they are (not wrapped into [0, 1)), so the round trip is bit-identical.
"""

from __future__ import annotations

import io
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike
from pymatgen.core import Lattice, Structure

# ── Stress ────────────────────────────────────────────────────────────────────

# 1 eV/Å³ = 160.21766208 GPa (CODATA 2014, the value of ase.units: 1 / ase.units.GPa).
# Kept as a plain constant so ase is not a dependency of this module.
EV_PER_A3_IN_GPA = 160.21766208
# 1 kB (kilobar) = 0.1 GPa
GPA_PER_KB = 0.1
# VASP order XX YY ZZ XY YZ ZX → Voigt xx yy zz yz xz xy (xz = zx)
_VASP_TO_VOIGT = [0, 1, 2, 4, 5, 3]


def stress_kB_to_voigt_eV_per_A3(stress_kB: ArrayLike) -> np.ndarray:
    """
    VASP "in kB" values (XX YY ZZ XY YZ ZX) → stress in eV/Å³, Voigt order
    (xx yy zz yz xz xy), shape (6,), float64.

    Sign: VASP's "in kB" line is the negative of the stress tensor ASE uses (it
    follows the "FORCE on cell =-STRESS" table: positive values mean the cell wants
    to expand, i.e. compressive stress / positive pressure). ASE's OUTCAR reader,
    and therefore MACE trained on ASE-read data, negates it:

        stress = -value_kB * 0.1 GPa / 160.21766208 GPa per eV/Å³

    This is the same as ase.io.vasp_parsers.vasp_outcar_parsers
    .convert_vasp_outcar_stress().
    """
    values = np.asarray(stress_kB, dtype=np.float64)
    if values.shape != (6,):
        raise ValueError(f"expected 6 stress values, got shape {values.shape}")
    return -values[_VASP_TO_VOIGT] * GPA_PER_KB / EV_PER_A3_IN_GPA


# ── Arrays as .npy bytes ──────────────────────────────────────────────────────

def array_to_npy_bytes(array: ArrayLike) -> bytes:
    """The bytes of a .npy file of `array` cast to float64 (no pickling)."""
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array, dtype=np.float64), allow_pickle=False)
    return buffer.getvalue()


def npy_bytes_to_array(blob: bytes) -> np.ndarray:
    """Inverse of array_to_npy_bytes (refuses pickled object arrays)."""
    return np.load(io.BytesIO(blob), allow_pickle=False)


# ── Structures as HDF5 bytes ──────────────────────────────────────────────────

STRUCTURE_FORMAT = "vacancy_generator.structure.v1"


def structure_to_hdf5_bytes(structure: Structure) -> bytes:
    """
    The bytes of an in-memory HDF5 file holding `structure` (layout: module
    docstring). Raises ValueError for disordered / partially occupied sites.
    """
    if not structure.is_ordered:
        raise ValueError("structure has partially occupied or disordered sites; "
                         "only ordered structures can be stored")
    species = [site.specie.symbol for site in structure]   # Species("Fe", 2) → "Fe"
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as fh:
        fh.attrs["format"] = STRUCTURE_FORMAT
        fh.create_dataset("lattice",
                          data=np.asarray(structure.lattice.matrix, dtype=np.float64))
        fh.create_dataset("species", data=species,
                          dtype=h5py.string_dtype(encoding="utf-8"))
        fh.create_dataset("frac_coords",
                          data=np.asarray(structure.frac_coords, dtype=np.float64))
    return buffer.getvalue()


def hdf5_bytes_to_structure(blob: bytes) -> Structure:
    """Inverse of structure_to_hdf5_bytes. Raises ValueError for another layout."""
    with h5py.File(io.BytesIO(blob), "r") as fh:
        fmt: Any = fh.attrs.get("format")
        if isinstance(fmt, bytes):
            fmt = fmt.decode("utf-8")
        if fmt != STRUCTURE_FORMAT:
            raise ValueError(f"unknown structure format {fmt!r}, "
                             f"expected {STRUCTURE_FORMAT!r}")
        lattice = np.asarray(fh["lattice"][()], dtype=np.float64)
        species = list(fh["species"].asstr()[()])
        frac_coords = np.asarray(fh["frac_coords"][()], dtype=np.float64)
    if lattice.shape != (3, 3) or frac_coords.shape != (len(species), 3):
        raise ValueError(f"inconsistent structure datasets: lattice {lattice.shape}, "
                         f"{len(species)} species, frac_coords {frac_coords.shape}")
    return Structure(Lattice(lattice), species, frac_coords, coords_are_cartesian=False)
