"""Shared test helpers: plain constants and functions (fixtures are in conftest.py).

tests/ has no __init__.py, so pytest's default import mode puts tests/ on sys.path and
``from helpers import ...`` works for the whole suite and for a single test file.
Only the standard library is imported at module level; pymatgen and the package are
imported where they are used.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pymatgen.core import Structure

    from vacancy_generator.records import ComboContext

REPO = Path(__file__).resolve().parent.parent
POSCAR_PATH = REPO / "vacancy_generator" / "POSCAR"          # Mg8 Sc16 Se32 spinel
OUTCAR_EXAMPLE = REPO / "example_files" / "OUTCAR_example"   # VASP 6.6.1, Ni12Se8
INPUT_DIR = REPO / "input_files"

# POTCAR labels in the species order of POSCAR_PATH
SPINEL_POTCARS = ("Mg_pv", "Sc_sv", "Se")


# ---------------------------------------------------------------------------
# DFT input files
# ---------------------------------------------------------------------------

def fake_potcar(*labels: str, realistic: bool = False) -> str:
    """POTCAR headers, one block per label (default: the spinel's Mg_pv Sc_sv Se).

    Default blocks: ``PAW_PBE``, ``VRHFIN =<label>: s p`` and ``TITEL`` lines (date
    01Jan2000). ``realistic=True`` writes the blocks as a real POTCAR has them:
    VRHFIN with the bare element symbol, date 13Apr2007 and a POMASS / ZVAL line.
    """
    labels = labels or SPINEL_POTCARS
    if realistic:
        return "".join(
            f"  PAW_PBE {el} 13Apr2007\n   VRHFIN ={el.split('_')[0]}: p6s2\n"
            f"   TITEL  = PAW_PBE {el} 13Apr2007\n   POMASS =   24.305; ZVAL   =    8.000\n"
            for el in labels)
    return "".join(
        f"  PAW_PBE {el} 01Jan2000\n   VRHFIN ={el}: s p\n   TITEL  = PAW_PBE {el} 01Jan2000\n"
        for el in labels)


def write_inputs(folder: Path, **files: str | bytes | None) -> Path:
    """Write a DFT input folder; returns ``folder`` (created with its parents).

    Defaults: INCAR ``ENCUT = 520``, POTCAR ``fake_potcar()``, KPOINTS ``mesh``.
    Keyword arguments by file name replace them or add files (``POTCAR=b"..."``,
    ``**{"single_point.job": "..."}``); ``None`` leaves a file out.
    """
    folder.mkdir(parents=True, exist_ok=True)
    contents = {"INCAR": "ENCUT = 520\n", "POTCAR": fake_potcar(), "KPOINTS": "mesh",
                **files}
    for name, content in contents.items():
        if isinstance(content, bytes):
            (folder / name).write_bytes(content)
        elif content is not None:
            (folder / name).write_text(content)
    return folder


def write_inp(path: Path, sections: Mapping[str, Mapping[str, Any]]) -> Path:
    """Write a .inp file from ``{section: {key: value}}``; ``None`` values are left out.

    For deliberately malformed .inp files write the text literally instead.
    """
    lines = []
    for section, values in sections.items():
        lines.append(f"[{section}]")
        lines += [f"{key} = {value}" for key, value in values.items() if value is not None]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Structures and records
# ---------------------------------------------------------------------------

# The 20-atom Ni12Se8 slab of example_files/OUTCAR_example (Cartesian, Å)
NISE_LATTICE = [[5.945795683, 0.0, 0.0],
                [-8.918693524, 3.014597281, 0.0],
                [0.0, 0.0, 29.631476309]]
NISE_CART = [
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


def nise_structure() -> Structure:
    """The structure of example_files/OUTCAR_example (Ni12Se8, 20 atoms)."""
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(NISE_LATTICE), ["Ni"] * 12 + ["Se"] * 8, NISE_CART,
                     coords_are_cartesian=True)


def combo_context(**overrides: Any) -> ComboContext:
    """A ComboContext for one Mg vacancy at site 0; keyword arguments replace fields."""
    from vacancy_generator.records import ComboContext
    values = dict(
        class_label="Mg1", combo_index=1, combo=(0,), canonical_combo=(0,),
        combo_hash="abc123", removed_species=["Mg"],
        removed_frac_coords=[[0.25, 0.25, 0.25]], vacancy_topology="single",
        scaling=(1, 1, 1),
    )
    values.update(overrides)
    return ComboContext(**values)


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

def query(db: Path, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    """Rows of one SELECT (sqlite3.Row: by name and by index)."""
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def execute(db: Path, sql: str, params: tuple = ()) -> None:
    """Run one statement and commit."""
    conn = sqlite3.connect(db)
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()
