"""Symmetry reduction of migration paths (``[migration] symmetry_reduction``).

Pre-check, done before anything is written (per vacancy combination and target
family). It decides which of the enumerated paths are written and over which part of
the path their images are spread:

* A *path* is one (assignment, saddle sign) pair, numbered by ``path_index`` as
  without the reduction; its curve ``p(t)``, ``t`` in [0, 1], is what
  ``migration.build_migration_image`` builds (bump and pocket point included).
* **Hop orbits (index-based).** An operation that maps the vacancy set onto itself
  and every (vacancy, source) pair of path P onto a pair of path Q (same saddle
  sign) makes P and Q equivalent. The path of an equivalent hop is *defined* as the
  symmetry image of its orbit's first path (lowest ``path_index``), including the
  saddle bump and the pocket point. Only that first path is written, with today's
  bump. (The bump direction and pocket point come from a per-hop heuristic that does
  not follow the symmetry; a run without the reduction writes the hops with these
  non-equivalent bumps, the reduction replaces them by the symmetric images.)
  ``max_assignments`` then caps the assignments of the kept paths, so the cap counts
  inequivalent assignments only.
* **Relations between kept paths (geometric).** An operation maps kept path P
  **forward** onto kept path R if it maps P's pairs onto R's and the moving atoms'
  curves onto R's (``g(p_P(t)) = p_R(t)``; e.g. + and - with saddle_shift 0), or
  **reversed** if it maps every source of P onto a vacancy of R and that vacancy onto
  R's source, with ``g(p_P(t)) = p_R(1 - t)``. Then every image of R is the image of
  one of P, and R is not written (a whole path is dropped only so).
* **Reduction within a path (time group).** Every operation that maps P's pairs onto
  themselves, forward or reversed, and P's curve onto itself induces an affine map
  ``t -> a * t + b`` of the path parameter (one hop: ``t -> t`` or ``t -> 1 - t``).
  The verified maps form a group; the path is written only on its smallest
  fundamental segment ``[0, t_max]`` (whose images under the group cover [0, 1]),
  with the ``path_images`` points spread over that segment. Without such a symmetry
  (e.g. a one-sided bump, or inequivalent hop endpoints) ``t_max = 1``: no reduction.
  Nothing here is specific to a half path; longer multi-hop paths with
  ``t -> t + 1/3`` maps are not built yet.
* Curves are compared at ``PATH_SAMPLE_FRACTIONS`` within ``PATH_MATCH_TOL_A``; that
  decides it for every t, because each curve is quadratic in t.

``symmetry_multiplicity`` of the image at t is (number of enumerated paths the kept
path stands for) x (size of the orbit of t under the time group), e.g. 4 hops x 2 =
8, and 4 at the midpoint, which the reversal fixes.

The structure-level checks (``symmetry.StructureDuplicateFilter`` with
``symmetry_tolerance_A``) run in ``main._write_migration_paths``: they only verify
(start image = base, end image = start image, op image of the image at t = built
image at g(t)); they never merge single images.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Hashable, List, Optional, Set, Tuple

import numpy as np
from pymatgen.core import Structure
from pymatgen.core.operations import SymmOp

from .migration import build_migration_image
from .structure_ops import parent_indices_to_defect_indices
from .symmetry import ParentSymmetry, combo_stabilizer

# Fractions at which the moving atoms' curves are compared (symmetric around 0.5, so
# the reversed comparison uses the same points; more than the 3 a quadratic needs).
PATH_SAMPLE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Largest distance (Å) at which two curve points count as the same.
PATH_MATCH_TOL_A = 0.01
# Rounding of path parameters when t-orbits are counted.
_T_DECIMALS = 9


@dataclass(frozen=True)
class MigrationPath:
    """One enumerated path; ``path_index`` as in a run without the reduction."""

    path_index: int
    assignment: Tuple[int, ...]
    saddle_sign: int


def enumerate_paths(assignments: List[Tuple[int, ...]],
                    saddle_signs: List[int]) -> List[MigrationPath]:
    """All paths of one combination and family, numbered from 1 in the order
    (assignment, then saddle sign). The one numbering of ``path_index``, with and
    without the reduction (folder names and rattling seeds depend on it)."""
    pairs = ((assignment, sign) for assignment in assignments for sign in saddle_signs)
    return [MigrationPath(n, tuple(assignment), sign)
            for n, (assignment, sign) in enumerate(pairs, start=1)]


@dataclass(frozen=True)
class TimeMap:
    """Map ``t -> a * t + b`` of the path parameter induced by a symmetry operation
    (``op`` in fractional coordinates; None for the identity)."""

    a: int
    b: float
    op: Optional[SymmOp] = field(default=None, compare=False, hash=False)

    def __call__(self, t: float) -> float:
        return self.a * t + self.b

    @property
    def is_identity(self) -> bool:
        return self.a == 1 and abs(self.b) < 1e-12


IDENTITY_MAP = TimeMap(1, 0.0)


def close_time_group(maps: List[TimeMap]) -> List[TimeMap]:
    """Close a set of affine maps of [0, 1] under composition (identity included).

    Only maps that send the path ends {0, 1} onto {0, 1} (``t -> t``, ``t -> 1 - t``)
    are supported: one hop has no others. Shifts such as ``t -> t + 1/3`` (multi-hop
    paths) raise NotImplementedError.
    """
    group: Dict[Tuple[int, float], TimeMap] = {(1, 0.0): IDENTITY_MAP}
    for m in maps:
        ends = sorted(round(m(t), _T_DECIMALS) for t in (0.0, 1.0))
        if ends != [0.0, 1.0]:
            raise NotImplementedError(
                f"time map t -> {m.a} * t + {m.b} does not map the path ends onto "
                f"each other (multi-hop paths are not supported)")
        group.setdefault((m.a, round(m.b, _T_DECIMALS)), m)
    changed = True
    while changed:
        changed = False
        for f in list(group.values()):
            for g in list(group.values()):
                a, b = f.a * g.a, f.a * g.b + f.b            # f(g(t))
                key = (a, round(b, _T_DECIMALS))
                if key not in group:
                    group[key] = TimeMap(a, b, None)
                    changed = True
    return sorted(group.values(), key=lambda m: (-m.a, m.b))


def fundamental_segment(group: List[TimeMap]) -> float:
    """Smallest ``t_max`` such that the images of [0, t_max] under ``group`` cover
    [0, 1] (1 for the identity alone, 0.5 with the reversal ``t -> 1 - t``)."""
    n = len(group)
    candidates = sorted({j / m for m in range(1, 2 * n + 1) for j in range(1, m + 1)})
    for t_max in candidates:
        intervals = sorted(tuple(sorted((g(0.0), g(t_max)))) for g in group)
        reach = 0.0
        for lo, hi in intervals:
            if lo > reach + 1e-9:
                break
            reach = max(reach, hi)
        else:
            if reach >= 1.0 - 1e-9:
                return t_max
    return 1.0


def t_orbit_size(group: List[TimeMap], t: float) -> int:
    """Number of distinct path parameters ``g(t)``, g in ``group``."""
    return len({round(g(t), _T_DECIMALS) for g in group})


@dataclass(frozen=True)
class KeptPath:
    """A written path: the enumerated paths it stands for and its time group."""

    path: MigrationPath
    class_size: int                       # enumerated paths it stands for (>= 1)
    time_group: Tuple[TimeMap, ...] = (IDENTITY_MAP,)

    @property
    def t_max(self) -> float:
        return fundamental_segment(list(self.time_group))

    def fractions(self, n_images: int) -> np.ndarray:
        """Path parameters of the images: ``n_images`` points spread over [0, t_max]."""
        return np.linspace(0.0, self.t_max, n_images)

    def multiplicity(self, t: float) -> int:
        return self.class_size * t_orbit_size(list(self.time_group), t)

    def unreduced(self) -> "KeptPath":
        """The same path without reduction within it (t_max = 1)."""
        return replace(self, time_group=(IDENTITY_MAP,))


@dataclass
class ReducedPaths:
    """Result of :func:`reduce_migration_paths` for one combination and family."""

    paths: List[KeptPath]
    kept_assignments: List[Tuple[int, ...]] = field(default_factory=list)
    paths_removed: int = 0            # paths of kept classes that are not written
    min_adjacent_shift_A: Optional[float] = None   # smallest moving-atom step between
                                                   # neighbouring images of a kept path


class _UnionFind:
    """Disjoint sets of hashable nodes (representatives are chosen by the caller)."""

    def __init__(self) -> None:
        self._parent: Dict[Hashable, Hashable] = {}

    def add(self, node: Hashable) -> None:
        self._parent.setdefault(node, node)

    def find(self, node: Hashable) -> Hashable:
        parent = self._parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def groups(self) -> List[List[Hashable]]:
        out: Dict[Hashable, List[Hashable]] = {}
        for node in self._parent:
            out.setdefault(self.find(node), []).append(node)
        return list(out.values())


def moving_atom_curves(
    parent_structure: Structure,
    defect_structure: Structure,
    combo: Tuple[int, ...],
    path: MigrationPath,
    saddle_shift: float,
    target_family: str,
    fractions: Tuple[float, ...] = PATH_SAMPLE_FRACTIONS,
) -> np.ndarray:
    """Fractional positions of the moving atoms, shape (n_vacancies, n_fractions, 3)."""
    parent_to_defect = parent_indices_to_defect_indices(len(parent_structure), combo)
    curves = np.zeros((len(combo), len(fractions), 3))
    for s, fraction in enumerate(fractions):
        image = build_migration_image(
            defect_structure=defect_structure,
            parent_structure=parent_structure,
            vacancy_indices=combo,
            source_indices=path.assignment,
            image_fraction=float(fraction),
            saddle_shift=saddle_shift,
            saddle_sign=path.saddle_sign,
            target_family=target_family,
        )
        for k, source in enumerate(path.assignment):
            curves[k, s] = image[parent_to_defect[source]].frac_coords
    return curves


def curves_match(mapped: np.ndarray, target: np.ndarray, lattice_matrix: np.ndarray,
                 tol: float = PATH_MATCH_TOL_A) -> bool:
    """True if two sets of fractional points agree within ``tol`` Å (periodically)."""
    diff = mapped - target
    diff -= np.round(diff)
    return bool(np.all(np.linalg.norm(diff @ lattice_matrix, axis=-1) <= tol))


def curve_points(curves: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Positions at the parameters ``ts`` of curves sampled at ``PATH_SAMPLE_FRACTIONS``
    (each curve is quadratic in t: Lagrange through the samples at 0, 0.5 and 1).
    Shape (n_vacancies, len(ts), 3)."""
    # The samples are not wrapped into the cell, so they lie on the written curve.
    p0, ph, p1 = curves[:, 0], curves[:, 2], curves[:, 4]
    t = np.asarray(ts, dtype=float)[None, :, None]
    return (2 * (t - 0.5) * (t - 1) * p0[:, None] - 4 * t * (t - 1) * ph[:, None]
            + 2 * t * (t - 0.5) * p1[:, None])


def _min_adjacent_shift(curves: np.ndarray, fractions: np.ndarray,
                        lattice_matrix: np.ndarray) -> float:
    """Smallest step (Å) of the moving atoms between neighbouring images of a path."""
    points = curve_points(curves, fractions)
    steps = np.linalg.norm(np.diff(points, axis=1) @ lattice_matrix, axis=-1)
    return float(np.min(np.max(steps, axis=0)))


def _pair_map(op_map: Dict[int, int], pairs: List[Tuple[int, int]],
              reverse: bool) -> FrozenSet[Tuple[int, int]]:
    """Image of the (vacancy, source) pairs; reversed: (op(source), op(vacancy))."""
    if reverse:
        return frozenset((op_map[s], op_map[v]) for v, s in pairs)
    return frozenset((op_map[v], op_map[s]) for v, s in pairs)


def _maps_curve(op: SymmOp, curves: np.ndarray, target: np.ndarray, order: List[int],
                g: TimeMap, lattice_matrix: np.ndarray) -> bool:
    """True if ``op(curve_k(t)) = target_order[k](g(t))`` at the sample fractions."""
    samples = np.array(PATH_SAMPLE_FRACTIONS)
    target_points = curve_points(target, g(samples))
    return all(
        curves_match(op.operate_multi(curves[k]), target_points[order[k]], lattice_matrix)
        for k in range(len(order))
    )


def path_time_group(
    combo: Tuple[int, ...], path: MigrationPath, curves: np.ndarray,
    parent_symmetry: ParentSymmetry, lattice_matrix: np.ndarray,
) -> Tuple[TimeMap, ...]:
    """Time group of a path: the maps ``t -> a * t + b`` induced by the operations that
    map the path (pairs and curve) onto itself, verified on the curve samples."""
    pairs = list(zip(combo, path.assignment))
    own = frozenset(pairs)
    found: List[TimeMap] = []
    # An operation that maps every pair onto a pair (forward) induces t -> t, the
    # identity, and adds nothing; one that swaps the vacancy and the source of every
    # pair induces t -> 1 - t. With several vacancies, an operation that swaps some
    # pairs and keeps others maps neither pair set onto ``own`` and is skipped.
    for op, op_map in zip(parent_symmetry.ops, parent_symmetry.maps):
        if _pair_map(op_map, pairs, reverse=True) != own:
            continue
        # moving atom k (vacancy v, source s) goes onto the atom of the pair whose
        # vacancy is op(s)
        order = [combo.index(op_map[s]) for v, s in pairs]
        reversal = TimeMap(-1, 1.0, op)
        if _maps_curve(op, curves, curves, order, reversal, lattice_matrix):
            found.append(reversal)
            break                    # one verified operation per map is enough
    return tuple(close_time_group(found))


def _class_sizes(union_find: _UnionFind) -> Dict[int, int]:
    """First path (lowest ``path_index``) of every class -> class size."""
    return {min(group): len(group) for group in union_find.groups()}


def _index_orbits(combo: Tuple[int, ...], paths: List[MigrationPath],
                  maps: Tuple[Dict[int, int], ...]) -> _UnionFind:
    """Index-based hop orbits: join paths (by ``path_index``) that an operation of the
    vacancy set's stabilizer maps onto each other (pairs onto pairs, same saddle sign)."""
    by_key = {(frozenset(zip(combo, p.assignment)), p.saddle_sign): p for p in paths}
    uf = _UnionFind()
    for p in paths:
        uf.add(p.path_index)
    stabilizer = [maps[k] for k in combo_stabilizer(combo, list(maps))]
    for p in paths:
        for op_map in stabilizer:
            key = frozenset((op_map[v], op_map[s]) for v, s in zip(combo, p.assignment))
            q = by_key.get((key, p.saddle_sign))
            if q is not None and q.path_index != p.path_index:
                uf.union(p.path_index, q.path_index)
    return uf


def _geometric_relations(
    combo: Tuple[int, ...], reps: List[MigrationPath], curves: Dict[int, np.ndarray],
    parent_symmetry: ParentSymmetry, lattice_matrix: np.ndarray,
) -> Set[Tuple[int, int]]:
    """Pairs (P, R) of different orbit representatives such that an operation maps P's
    path forward (same t) or reversed (t -> 1 - t) onto R's, verified on the curves."""
    rep_by_pairs: Dict[FrozenSet[Tuple[int, int]], List[int]] = {}
    for p in reps:
        rep_by_pairs.setdefault(frozenset(zip(combo, p.assignment)), []).append(p.path_index)
    related: Set[Tuple[int, int]] = set()
    for p in reps:
        pi = p.path_index
        pairs = list(zip(combo, p.assignment))
        for op, op_map in zip(parent_symmetry.ops, parent_symmetry.maps):
            for reverse in (False, True):
                g = TimeMap(-1, 1.0) if reverse else IDENTITY_MAP
                for ri in rep_by_pairs.get(_pair_map(op_map, pairs, reverse), ()):
                    if ri == pi or (pi, ri) in related:
                        continue
                    order = [combo.index(op_map[s] if reverse else op_map[v])
                             for v, s in pairs]
                    if _maps_curve(op, curves[pi], curves[ri], order, g, lattice_matrix):
                        related.add((pi, ri))
    return related


def reduce_migration_paths(
    *,
    parent_structure: Structure,
    defect_structure: Structure,
    combo: Tuple[int, ...],
    assignments: List[Tuple[int, ...]],
    saddle_signs: List[int],
    target_family: str,
    path_images: int,
    saddle_shift: float,
    parent_symmetry: ParentSymmetry,
    max_assignments: Optional[int],
) -> ReducedPaths:
    """Decide which paths of one combination and family are written, and over which
    segment of each path its images are spread.

    Args:
        assignments: All enumerated assignments (uncapped), in enumeration order.
    """
    combo = tuple(combo)
    lattice_matrix = np.array(parent_structure.lattice.matrix)
    paths = enumerate_paths(assignments, saddle_signs)
    if not paths:
        return ReducedPaths(paths=[])

    orbits = _index_orbits(combo, paths, parent_symmetry.maps)
    by_index = {p.path_index: p for p in paths}

    # Geometric relations between the index-orbit representatives first (curves for
    # the representatives only): a hop and its reverse can be two index orbits (an
    # operation outside the vacancy set's stabilizer, e.g. a screw axis, maps the
    # source onto the vacancy), and must count as one path before the cap.
    reps = [by_index[r] for r in sorted(_class_sizes(orbits))]
    curves = {p.path_index: moving_atom_curves(parent_structure, defect_structure, combo,
                                               p, saddle_shift, target_family)
              for p in reps}
    for a, b in _geometric_relations(combo, reps, curves, parent_symmetry, lattice_matrix):
        orbits.union(a, b)

    # The cap counts the distinct assignments of the merged classes' first paths.
    class_size = _class_sizes(orbits)
    kept_assignments: List[Tuple[int, ...]] = []
    for root in sorted(class_size):
        if by_index[root].assignment not in kept_assignments:
            kept_assignments.append(by_index[root].assignment)
    if max_assignments is not None:
        kept_assignments = kept_assignments[:max_assignments]
    kept_roots = sorted(r for r in class_size if by_index[r].assignment in kept_assignments)
    kept = [
        KeptPath(by_index[r], class_size[r],
                 path_time_group(combo, by_index[r], curves[r], parent_symmetry,
                                 lattice_matrix))
        for r in kept_roots
    ]
    retained = sum(class_size[r] for r in kept_roots)
    return ReducedPaths(
        paths=kept,
        kept_assignments=kept_assignments,
        paths_removed=retained - len(kept_roots),
        min_adjacent_shift_A=min(
            (_min_adjacent_shift(curves[k.path.path_index], k.fractions(path_images),
                                 lattice_matrix) for k in kept),
            default=None),
    )
