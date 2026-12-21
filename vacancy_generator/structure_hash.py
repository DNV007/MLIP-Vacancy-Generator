"""Hash for finding exact duplicates among generated structures.

Definition and reasons: ``documentation/database_decisions.md``. Changing anything
here changes every hash, so hashes already stored in a database become useless.
"""

from __future__ import annotations

import hashlib
import json
import math

from pymatgen.core import Structure

PRECISION_A = 0.01
ANGLE_PRECISION_DEG = 0.01
# Shifts the rounding boundaries away from simple fractions. Without it, positions like
# 0.25 can lie exactly on a boundary, where noise of 1e-15 Å changes the hash.
_GRID_SHIFT = 0.618034


def _grid_step(value: float) -> int:
    """Return the grid step ``value`` (given in units of the precision) falls into."""
    return math.floor(value + _GRID_SHIFT)


def structure_hash(structure: Structure) -> str:
    """Return a SHA-256 hash of lattice, species and coordinates.

    Positions are rounded to a grid of about 0.01 Å along each lattice vector.
    The hash does not depend on the atom order, on the periodic image an atom is
    given in, or on how the cell is rotated in space. It does depend on the choice and
    order of the lattice vectors. Oxidation states are ignored.

    Raises:
        ValueError: if a site is partially occupied.
    """
    if not structure.is_ordered:
        raise ValueError("structure_hash needs fully occupied sites")
    lattice = structure.lattice
    grid = [max(1, _grid_step(length / PRECISION_A)) for length in lattice.abc]
    angles = [_grid_step(angle / ANGLE_PRECISION_DEG) for angle in lattice.angles]
    atoms = sorted(
        # "% n" maps an atom just below 1.0 onto the same grid point as one at 0.0
        [site.specie.symbol, *(_grid_step(float(x) * n) % n for x, n in zip(site.frac_coords, grid))]
        for site in structure
    )
    payload = json.dumps([grid, angles, atoms], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
