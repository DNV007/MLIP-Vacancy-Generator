"""Symmetry of the parent structure: exact vacancy-pattern deduplication and the
structure-level duplicate check of the migration symmetry reduction."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Tuple

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import DEFAULT_SYMMETRY_TOLERANCE_A
from .structure_hash import structure_hash
from .structure_utils import get_indices_by_species, wrap_fractional_coords


@dataclass(frozen=True)
class ParentSymmetry:
    """Symmetry operations of the parent structure and how they permute its sites.

    ``ops[k]`` (fractional coordinates) and ``maps[k]`` belong together:
    ``maps[k][i]`` is the site that ``ops[k]`` moves site ``i`` onto.
    """

    ops: Tuple[SymmOp, ...]
    maps: Tuple[Dict[int, int], ...]


def build_parent_symmetry(structure: Structure,
                          symprec: float,
                          match_tol: float) -> ParentSymmetry:
    """Return the parent's symmetry operations together with their site maps."""
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    symm_ops = analyzer.get_symmetry_operations(cartesian=False)
    maps = _site_maps(structure, symm_ops, match_tol)
    return ParentSymmetry(ops=tuple(symm_ops), maps=tuple(maps))


def build_parent_symmetry_maps(structure: Structure,
                               symprec: float,
                               match_tol: float) -> List[Dict[int, int]]:
    """Build how each symmetry operation permutes parent-site indices.

    Returns
    -------
    list of dict
        One dictionary per symmetry operation. Each dictionary maps
        original_site_index -> transformed_equivalent_site_index.
    """
    return list(build_parent_symmetry(structure, symprec, match_tol).maps)


def _site_maps(structure: Structure,
               symm_ops: List[SymmOp],
               match_tol: float) -> List[Dict[int, int]]:
    """One site permutation per operation (RuntimeError if a site has no image)."""
    indices_by_species = get_indices_by_species(structure)

    frac_coords = np.array([wrap_fractional_coords(site.frac_coords) for site in structure])

    maps: List[Dict[int, int]] = []
    for op_index, op in enumerate(symm_ops):
        op_map: Dict[int, int] = {}
        for i, site in enumerate(structure):
            transformed = wrap_fractional_coords(op.operate(frac_coords[i]))
            symbol = site.specie.symbol
            candidates = indices_by_species[symbol]

            candidate_coords = frac_coords[candidates]
            diff = candidate_coords - transformed
            diff -= np.round(diff)
            dists = np.linalg.norm(diff, axis=1)

            best_local = int(np.argmin(dists))
            best_dist = float(dists[best_local])

            if best_dist >= match_tol:
                raise RuntimeError(
                    f"Could not map site {i} under symmetry operation {op_index}. "
                    f"Closest same-species site is {best_dist:.6f} fractional units away "
                    f"(tolerance is {match_tol}). "
                    f"Try a slightly larger site-matching tolerance."
                )
            op_map[i] = candidates[best_local]
        maps.append(op_map)
    return maps


def canonicalize_combo(combo: Tuple[int, ...],
                       symmetry_maps: List[Dict[int, int]]) -> Tuple[int, ...]:
    """Return the lexicographically smallest symmetry-related image of a combo."""
    images = []
    for op_map in symmetry_maps:
        transformed = tuple(sorted(op_map[i] for i in combo))
        images.append(transformed)
    return min(images)


def combo_stabilizer(combo: Tuple[int, ...],
                     symmetry_maps: List[Dict[int, int]]) -> List[int]:
    """Indices of the operations that map the vacancy set ``combo`` onto itself."""
    target = set(combo)
    return [k for k, op_map in enumerate(symmetry_maps)
            if {op_map[i] for i in combo} == target]


def make_combo_hash(structure: Structure,
                    recipe: Dict[str, int],
                    canonical_combo: Tuple[int, ...],
                    scaling: Tuple[int, int, int]) -> str:
    """Create a short stable hash for an exact vacancy pattern."""
    species_part = ";".join(f"{symbol}:{recipe[symbol]}" for symbol in sorted(recipe))
    combo_part = ",".join(str(i) for i in canonical_combo)
    payload = f"scale={scaling};recipe={species_part};combo={combo_part}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def keep_only_unique_combinations_by_hash(
    raw_combos: List[Tuple[int, ...]],
    structure: Structure,
    recipe: Dict[str, int],
    symmetry_maps: List[Dict[int, int]],
    scaling: Tuple[int, int, int],
) -> Tuple[
    List[Tuple[int, ...]],
    Dict[Tuple[int, ...], str],
    Dict[Tuple[int, ...], Tuple[int, ...]],
]:
    """Keep one representative from each exact symmetry-unique vacancy pattern.

    Returns
    -------
    unique_combos
        One representative raw combo from each unique exact defect pattern.
    combo_to_hash
        Mapping from representative combo -> short canonical hash.
    combo_to_canonical
        Mapping from representative combo -> canonical tuple used for the hash.
    """
    unique_by_hash: Dict[str, Tuple[int, ...]] = {}
    combo_to_hash: Dict[Tuple[int, ...], str] = {}
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]] = {}

    for combo in raw_combos:
        canonical = canonicalize_combo(combo, symmetry_maps)
        combo_hash = make_combo_hash(structure, recipe, canonical, scaling)
        if combo_hash not in unique_by_hash:
            unique_by_hash[combo_hash] = combo
            combo_to_hash[combo] = combo_hash
            combo_to_canonical[combo] = canonical

    unique_combos = list(unique_by_hash.values())
    return unique_combos, combo_to_hash, combo_to_canonical


# ---------------------------------------------------------------------------
# Structure-level duplicate check (migration symmetry reduction)
# ---------------------------------------------------------------------------

# Default tolerance: [migration] symmetry_tolerance_A (config.py), the largest
# per-site distance (Å) at which two unrattled structures still count as the same.
# Lattice and angle tolerances of StructureMatcher stay tight: all structures of a run
# share the lattice of the working cell.
DUPLICATE_LTOL = 0.01
DUPLICATE_ANGLE_TOL = 0.1


def stol_for_tolerance(tolerance_a: float, structure: Structure) -> float:
    """StructureMatcher ``stol`` that allows a per-site distance of ``tolerance_a`` Å.

    StructureMatcher measures site distances in units of the average free length per
    atom, ``(V / N) ** (1/3)``, and accepts a match if the largest such distance (after
    removing the average translation) is at most ``stol``. So
    ``stol = tolerance_a / (V / N) ** (1/3)``; e.g. 0.1 Å in the 55-atom example cell
    (V = 1368 Å^3): stol = 0.1 / 2.92 = 0.034.
    """
    return tolerance_a / (structure.volume / len(structure)) ** (1.0 / 3.0)


# structure_hash rounds to a grid of ~0.01 Å; two structures with the same hash may
# differ by up to about one grid step per coordinate (~0.017 Å per site), so the hash
# shortcut is only used when the tolerance allows that much.
_HASH_SHORTCUT_MIN_TOLERANCE_A = 0.02


class StructureDuplicateFilter:
    """Remembers structures and finds one that a new structure duplicates.

    Two structures are duplicates if they are the same up to a symmetry operation,
    a different choice of lattice vectors or atom order and a rigid translation, with
    no site farther than ``tolerance_a`` Å from its partner (``StructureMatcher``,
    same cell size, no scaling; ``stol`` from :func:`stol_for_tolerance`). Cheap tests
    run first: an equal :func:`~.structure_hash.structure_hash` is a duplicate at once
    (only for ``tolerance_a >= 0.02`` Å, the hash's own precision); the sorted pair
    distances must agree within ``2 * tolerance_a`` (what two sites each moved by
    ``tolerance_a`` can change) before ``StructureMatcher`` runs.
    """

    def __init__(self, tolerance_a: float = DEFAULT_SYMMETRY_TOLERANCE_A) -> None:
        if not (math.isfinite(tolerance_a) and tolerance_a > 0):
            raise ValueError(f"tolerance_a must be finite and > 0, got {tolerance_a}")
        self.tolerance_a = float(tolerance_a)
        self._use_hash = self.tolerance_a >= _HASH_SHORTCUT_MIN_TOLERANCE_A
        self._matchers: Dict[Tuple[int, float], StructureMatcher] = {}
        self._entries: List[Tuple[Optional[str], np.ndarray, Structure, Hashable]] = []
        # (structure, hash, fingerprint) of the last structure looked at, so that
        # add() after find() does not compute them again (identity check: do not
        # change a structure between find() and add())
        self._last: Optional[Tuple[Structure, Optional[str], np.ndarray]] = None

    def __len__(self) -> int:
        return len(self._entries)

    def _matcher(self, structure: Structure) -> StructureMatcher:
        key = (len(structure), round(structure.volume, 6))
        if key not in self._matchers:
            self._matchers[key] = StructureMatcher(
                ltol=DUPLICATE_LTOL, stol=stol_for_tolerance(self.tolerance_a, structure),
                angle_tol=DUPLICATE_ANGLE_TOL, primitive_cell=False, scale=False,
                attempt_supercell=False,
            )
        return self._matchers[key]

    def _signature(self, structure: Structure) -> Tuple[Optional[str], np.ndarray]:
        if self._last is not None and self._last[0] is structure:
            return self._last[1], self._last[2]
        new_hash = structure_hash(structure) if self._use_hash else None
        matrix = structure.distance_matrix
        fingerprint = np.sort(matrix[np.triu_indices(len(structure), k=1)])
        self._last = (structure, new_hash, fingerprint)
        return new_hash, fingerprint

    def _find_index(self, structure: Structure) -> Optional[int]:
        new_hash, fingerprint = self._signature(structure)
        if new_hash is not None:
            for index, entry in enumerate(self._entries):
                if entry[0] == new_hash:
                    return index
        tolerance = 2.0 * self.tolerance_a + 1e-3
        for index, (_, stored_fp, stored, _) in enumerate(self._entries):
            if len(stored) != len(structure) or stored_fp.shape != fingerprint.shape:
                continue
            if float(np.max(np.abs(stored_fp - fingerprint), initial=0.0)) > tolerance:
                continue
            if self._matcher(structure).fit(stored, structure):
                return index
        return None

    def find(self, structure: Structure) -> Optional[Hashable]:
        """Key of a stored structure that ``structure`` duplicates, else None."""
        index = self._find_index(structure)
        return None if index is None else self._entries[index][3]

    def is_duplicate(self, structure: Structure) -> bool:
        """True if ``structure`` duplicates a stored structure."""
        return self._find_index(structure) is not None

    def add(self, structure: Structure, key: Hashable) -> None:
        """Store ``structure``; :meth:`find` returns ``key`` (not None) for its duplicates."""
        if key is None:
            raise ValueError("key must not be None (find() returns None for 'not found')")
        new_hash, fingerprint = self._signature(structure)
        self._entries.append((new_hash, fingerprint, structure, key))
