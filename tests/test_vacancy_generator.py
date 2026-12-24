"""Unit tests for the vacancy_generator package."""

from __future__ import annotations

import contextlib
import importlib
import io as _io
import json
import os
import pathlib
from typing import NamedTuple

import numpy as np
import pytest
from helpers import POSCAR_PATH, REPO, combo_context, write_inp, write_inputs
from pymatgen.core import Lattice, Structure

# ---------------------------------------------------------------------------
# Helpers / fixtures (poscar_structure: conftest.py)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_structure() -> Structure:
    """Small NaCl-like structure with two species."""
    lattice = Lattice.cubic(5.0)
    coords = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
    ]
    species = ["Na", "Cl", "Na", "Cl", "Na", "Cl", "Na", "Cl"]
    return Structure(lattice, species, coords)


@pytest.fixture(scope="module")
def parent_symmetry(poscar_structure):
    """ParentSymmetry of vacancy_generator/POSCAR (192 operations)."""
    from vacancy_generator.symmetry import build_parent_symmetry
    return build_parent_symmetry(poscar_structure, symprec=1e-3, match_tol=1e-4)


class RunResult(NamedTuple):
    folders: dict[str, bytes]      # structure folder name -> POSCAR bytes
    summary: dict
    metadata: list[dict]
    stdout: str


def run_migration(workdir: pathlib.Path, name: str, migration: dict, *,
                  poscar: pathlib.Path = POSCAR_PATH, recipe: str = "Mg:1",
                  output: dict | None = None, **sections: dict) -> RunResult:
    """Write ``<name>.inp`` and run the migration runner into ``workdir/<name>``
    (stdout captured). ``sections`` are further .inp sections, e.g. dft_setup."""
    from vacancy_generator.migration_runner import run_migration_from_config
    out = workdir / name
    inp = write_inp(workdir / f"{name}.inp", {
        "structure": {"poscar_file": poscar}, "defect": {"recipe": recipe},
        "migration": migration, "output": {"output_dir": out, **(output or {})},
        **sections})
    stdout = _io.StringIO()
    with contextlib.redirect_stdout(stdout):
        run_migration_from_config(str(inp))
    folders = {d.name: (d / "POSCAR").read_bytes()
               for d in out.iterdir() if (d / "POSCAR").is_file()}
    return RunResult(folders, json.loads((out / "summary.json").read_text()),
                     json.loads((out / "metadata.json").read_text()), stdout.getvalue())


def write_structures(structure, output_dir, combo, **overrides):
    """main._write_structures in seeded mode for one combination (interactive path)."""
    from vacancy_generator.main import _write_structures
    summary = {"base_structures_written": 0, "seed_structures_written": 0,
               "seed_structures_rejected_by_distance_filter": 0}
    kwargs = dict(
        base_combos=[combo], working_structure=structure,
        combo_to_hash={}, combo_to_canonical={},
        class_label="Mg1", base_name="POSCAR", output_dir=str(output_dir),
        scaling=(1, 1, 1), mode="seeded", write_base_structures=True,
        write_extxyz=False, seeds_per_base=4, perturb_radius=4.0,
        min_rattle=0.0, max_rattle=3.0, distance_scale=0.55, distance_floor=0.80,
        sampling_seed=0, summary=summary,
    )
    kwargs.update(overrides)
    return _write_structures(**kwargs), summary


# ===========================================================================
# Imports
# ===========================================================================

_PUBLIC_NAMES = {
    "structure_utils": (
        "get_species_counts", "get_indices_by_species", "wrap_fractional_coords",
        "periodic_fractional_distance", "minimum_image_cartesian_vector",
        "minimum_image_cartesian_distance", "propose_supercell_scaling",
        "maybe_build_supercell", "print_species_counts", "print_space_group_info",
        "print_equivalent_site_groups"),
    "structure_ops": (
        "remove_sites_from_structure", "parent_indices_to_defect_indices",
        "classify_vacancy_topology", "element_radius",
        "structure_passes_min_distance_filter", "get_nearby_atom_indices",
        "random_unit_vector", "make_rattled_copy_near_vacancies"),
    "recipe": (
        "parse_removal_recipe", "ask_removal_recipe", "defect_class_label",
        "generate_raw_removal_combinations"),
    "symmetry": (
        "build_parent_symmetry_maps", "canonicalize_combo", "make_combo_hash",
        "keep_only_unique_combinations_by_hash"),
    "migration": (
        "expand_migration_target_families", "find_migration_candidates",
        "enumerate_migration_assignments", "build_migration_image",
        "estimate_interstitial_target_point", "estimate_local_shell_normal",
        "choose_perpendicular_unit"),
    "io": (
        "ensure_directory", "structure_filename", "migration_filename", "write_poscar",
        "maybe_write_extxyz", "save_metadata_csv", "save_json", "build_base_record",
        "build_seed_record", "build_migration_record"),
    "diversity": ("cap_items_randomly", "select_diverse_structures_by_soap"),
    "reporting": (
        "build_dataset_report", "build_soap_distance_report", "describe_output_summary"),
    "input_helpers": ("ask_choice", "ask_float", "ask_int", "ask_string", "ask_yes_no"),
}


class TestImports:
    def test_package_importable(self):
        import vacancy_generator
        assert hasattr(vacancy_generator, "main")

    @pytest.mark.parametrize("module, names", list(_PUBLIC_NAMES.items()),
                             ids=list(_PUBLIC_NAMES))
    def test_module_names(self, module, names):
        mod = importlib.import_module(f"vacancy_generator.{module}")
        missing = [name for name in names if not hasattr(mod, name)]
        assert not missing, f"Missing in {module}: {missing}"

    def test_compat_flags_are_bool(self):
        from vacancy_generator._compat import (
            ASE_ADAPTOR_AVAILABLE,
            ASE_IO_AVAILABLE,
            DSCRIBE_AVAILABLE,
        )
        assert isinstance(ASE_ADAPTOR_AVAILABLE, bool)
        assert isinstance(ASE_IO_AVAILABLE, bool)
        assert isinstance(DSCRIBE_AVAILABLE, bool)


# ===========================================================================
# structure_utils
# ===========================================================================

class TestStructureUtils:
    def test_get_species_counts_poscar(self, poscar_structure):
        from vacancy_generator.structure_utils import get_species_counts
        counts = get_species_counts(poscar_structure)
        assert counts["Mg"] == 8
        assert counts["Sc"] == 16
        assert counts["Se"] == 32

    def test_get_species_counts_sums_to_total(self, poscar_structure):
        from vacancy_generator.structure_utils import get_species_counts
        counts = get_species_counts(poscar_structure)
        assert sum(counts.values()) == len(poscar_structure)

    def test_get_indices_by_species_all_covered(self, poscar_structure):
        from vacancy_generator.structure_utils import get_indices_by_species
        indices = get_indices_by_species(poscar_structure)
        all_indices = sorted(i for group in indices.values() for i in group)
        assert all_indices == list(range(len(poscar_structure)))

    def test_wrap_fractional_coords(self):
        from vacancy_generator.structure_utils import wrap_fractional_coords
        arr = np.array([-0.1, 0.5, 1.3])
        result = wrap_fractional_coords(arr)
        assert np.all(result >= 0.0)
        assert np.all(result < 1.0)

    def test_periodic_fractional_distance_self_is_zero(self):
        from vacancy_generator.structure_utils import periodic_fractional_distance
        assert periodic_fractional_distance([0.3, 0.3, 0.3], [0.3, 0.3, 0.3]) == pytest.approx(0.0)

    def test_periodic_fractional_distance_wraps(self):
        from vacancy_generator.structure_utils import periodic_fractional_distance
        d1 = periodic_fractional_distance([0.01, 0.0, 0.0], [0.99, 0.0, 0.0])
        d2 = periodic_fractional_distance([0.01, 0.0, 0.0], [0.01, 0.0, 0.0])
        assert d1 == pytest.approx(0.02, abs=1e-10)
        assert d2 == pytest.approx(0.0, abs=1e-10)

    def test_minimum_image_cartesian_vector_shape(self):
        from vacancy_generator.structure_utils import minimum_image_cartesian_vector
        latt = np.eye(3) * 5.0
        vec = minimum_image_cartesian_vector(latt, [0.0, 0.0, 0.0], [0.5, 0.5, 0.5])
        assert vec.shape == (3,)

    def test_minimum_image_cartesian_distance_symmetric(self):
        from vacancy_generator.structure_utils import minimum_image_cartesian_distance
        latt = np.eye(3) * 4.0
        a, b = [0.1, 0.2, 0.3], [0.6, 0.7, 0.8]
        d1 = minimum_image_cartesian_distance(latt, a, b)
        d2 = minimum_image_cartesian_distance(latt, b, a)
        assert d1 == pytest.approx(d2)

    def test_propose_supercell_scaling_min_length(self, poscar_structure):
        from vacancy_generator.structure_utils import propose_supercell_scaling
        scaling = propose_supercell_scaling(poscar_structure, min_lattice_length=10.0)
        sc = poscar_structure.copy()
        sc.make_supercell(scaling)
        assert all(l >= 10.0 for l in sc.lattice.abc)


# ===========================================================================
# recipe
# ===========================================================================

class TestStructureHash:
    LATTICE = Lattice.cubic(10.0)
    COORDS = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.1, 0.3]]

    def _hash(self, species=("Mg", "Se", "Mg"), coords=None, lattice=None):
        from vacancy_generator.structure_hash import structure_hash
        return structure_hash(Structure(lattice or self.LATTICE, species, coords or self.COORDS))

    def test_same_structure_same_hash(self):
        reference = self._hash()
        # other atom order
        assert self._hash(("Mg", "Mg", "Se"), [self.COORDS[i] for i in (2, 0, 1)]) == reference
        # other periodic image, and noise across the cell boundary
        assert self._hash(coords=[[1.0, -0.00001, 0.0], [0.5, -0.5, 1.5], self.COORDS[2]]) == reference
        # rotated cell
        rotated = Lattice([[0, 10, 0], [0, 0, 10], [10, 0, 0]])
        assert self._hash(lattice=rotated) == reference

    def test_rotated_triclinic_cell_same_hash(self):
        lattice = Lattice.from_parameters(5, 6, 7, 80, 95, 110)
        c, s = np.cos(0.7), np.sin(0.7)
        rotated = Lattice(lattice.matrix @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
        assert self._hash(lattice=rotated) == self._hash(lattice=lattice)

    @pytest.mark.parametrize("x", [0.0, 0.125, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 0.875])
    @pytest.mark.parametrize("a", [10.0, 11.10, 11.11, 4.125])
    def test_noise_on_symmetric_positions_same_hash(self, x, a):
        hashes = {
            self._hash(coords=[[x + noise, 0.0, 0.0], *self.COORDS[1:]],
                       lattice=Lattice.cubic(a + noise))
            for noise in (-1e-9, 0.0, 1e-9)
        }
        assert len(hashes) == 1

    def test_partial_occupancy_raises(self):
        with pytest.raises(ValueError, match="fully occupied"):
            self._hash(({"Mg": 0.5, "Sc": 0.5}, "Se", "Mg"))

    def test_different_structure_different_hash(self):
        reference = self._hash()
        assert self._hash(("Se", "Mg", "Mg")) != reference  # elements swapped
        assert self._hash(coords=[[0.002, 0.0, 0.0], *self.COORDS[1:]]) != reference  # 0.02 Å
        assert self._hash(("Mg", "S", "Mg")) != reference
        assert self._hash(lattice=Lattice.cubic(10.05)) != reference
        assert self._hash(lattice=Lattice.from_parameters(10, 10, 10, 90, 90, 91)) != reference


class TestRecipe:
    def test_parse_single_species(self, poscar_structure):
        from vacancy_generator.recipe import parse_removal_recipe
        from vacancy_generator.structure_utils import get_species_counts
        available = get_species_counts(poscar_structure)
        recipe = parse_removal_recipe("Mg:1", available)
        assert recipe == {"Mg": 1}

    def test_parse_multi_species(self, poscar_structure):
        from vacancy_generator.recipe import parse_removal_recipe
        from vacancy_generator.structure_utils import get_species_counts
        available = get_species_counts(poscar_structure)
        recipe = parse_removal_recipe("Mg:1, Se:2", available)
        assert recipe == {"Mg": 1, "Se": 2}

    @pytest.mark.parametrize("text, match", [
        ("X:1", "not present"),              # unknown species
        ("Mg:1, Mg:2", "more than once"),    # duplicate species
        ("Mg:100", "only"),                  # count too large
        ("Mg:0", "at least 1"),              # count zero
    ])
    def test_parse_invalid_recipe_raises(self, text, match):
        from vacancy_generator.recipe import parse_removal_recipe
        with pytest.raises(ValueError, match=match):
            parse_removal_recipe(text, {"Mg": 8})

    def test_defect_class_label(self):
        from vacancy_generator.recipe import defect_class_label
        assert defect_class_label({"Mg": 1}) == "Mg1"
        assert defect_class_label({"Se": 2, "Mg": 1}) == "Mg1+Se2"

    def test_generate_raw_combinations_count(self, binary_structure):
        from vacancy_generator.recipe import generate_raw_removal_combinations
        combos = generate_raw_removal_combinations(binary_structure, {"Na": 1})
        na_count = sum(1 for s in binary_structure if s.specie.symbol == "Na")
        assert len(combos) == na_count

    def test_generate_raw_combinations_no_duplicates(self, binary_structure):
        from vacancy_generator.recipe import generate_raw_removal_combinations
        combos = generate_raw_removal_combinations(binary_structure, {"Na": 1})
        assert len(combos) == len(set(combos))

    def test_generate_raw_combinations_indices_sorted(self, binary_structure):
        from vacancy_generator.recipe import generate_raw_removal_combinations
        combos = generate_raw_removal_combinations(binary_structure, {"Na": 2})
        for combo in combos:
            assert list(combo) == sorted(combo)


# ===========================================================================
# structure_ops
# ===========================================================================

class TestStructureOps:
    def test_remove_sites_reduces_count(self, poscar_structure):
        from vacancy_generator.structure_ops import remove_sites_from_structure
        original_len = len(poscar_structure)
        defect = remove_sites_from_structure(poscar_structure, (0,))
        assert len(defect) == original_len - 1

    def test_remove_sites_does_not_modify_original(self, poscar_structure):
        from vacancy_generator.structure_ops import remove_sites_from_structure
        original_len = len(poscar_structure)
        remove_sites_from_structure(poscar_structure, (0, 1))
        assert len(poscar_structure) == original_len

    def test_remove_sites_multi_removes_correct_count(self, poscar_structure):
        from vacancy_generator.structure_ops import remove_sites_from_structure
        defect = remove_sites_from_structure(poscar_structure, (0, 1, 5))
        assert len(defect) == len(poscar_structure) - 3

    def test_parent_indices_to_defect_indices_basic(self):
        from vacancy_generator.structure_ops import parent_indices_to_defect_indices
        mapping = parent_indices_to_defect_indices(5, (2,))
        assert mapping == {0: 0, 1: 1, 3: 2, 4: 3}

    def test_parent_indices_to_defect_indices_no_removal(self):
        from vacancy_generator.structure_ops import parent_indices_to_defect_indices
        mapping = parent_indices_to_defect_indices(4, ())
        assert mapping == {0: 0, 1: 1, 2: 2, 3: 3}

    def test_classify_vacancy_topology_single(self, poscar_structure):
        from vacancy_generator.structure_ops import classify_vacancy_topology
        label = classify_vacancy_topology(poscar_structure, (0,))
        assert label == "single"

    def test_classify_vacancy_topology_cluster(self, poscar_structure):
        from vacancy_generator.structure_ops import classify_vacancy_topology
        label = classify_vacancy_topology(poscar_structure, (0, 1))
        assert label.startswith("cluster_") or label == "isolated"

    def test_distance_filter_passes_equilibrium(self, poscar_structure):
        from vacancy_generator.structure_ops import structure_passes_min_distance_filter
        passed, reason = structure_passes_min_distance_filter(poscar_structure)
        assert passed is True
        assert reason is None

    def test_distance_filter_fails_collapsed(self):
        from vacancy_generator.structure_ops import structure_passes_min_distance_filter
        lattice = Lattice.cubic(0.1)
        collapsed = Structure(lattice, ["Mg", "Mg"], [[0, 0, 0], [0.01, 0, 0]])
        passed, reason = structure_passes_min_distance_filter(collapsed, absolute_floor=0.5)
        assert passed is False
        assert reason is not None

    def test_random_unit_vector_is_unit(self):
        from vacancy_generator.structure_ops import random_unit_vector
        rng = np.random.default_rng(42)
        for _ in range(20):
            vec = random_unit_vector(rng)
            assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-10)

    def test_make_rattled_copy_changes_positions(self, poscar_structure):
        from vacancy_generator.structure_ops import (
            make_rattled_copy_near_vacancies,
            remove_sites_from_structure,
        )
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        rng = np.random.default_rng(0)
        rattled, perturbed = make_rattled_copy_near_vacancies(
            defect, poscar_structure, combo, radius=4.0, max_displacement=0.1, rng=rng
        )
        assert len(perturbed) > 0
        moved = any(
            not np.allclose(defect[i].coords, rattled[i].coords)
            for i in perturbed
        )
        assert moved

    def test_make_rattled_copy_preserves_atom_count(self, poscar_structure):
        from vacancy_generator.structure_ops import (
            make_rattled_copy_near_vacancies,
            remove_sites_from_structure,
        )
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        rng = np.random.default_rng(1)
        rattled, _ = make_rattled_copy_near_vacancies(
            defect, poscar_structure, combo, radius=4.0, max_displacement=0.05, rng=rng
        )
        assert len(rattled) == len(defect)

    def test_rattle_all_default_perturbs_every_atom(self, poscar_structure):
        """rattle_all=True (default) should displace all atoms in the structure."""
        from vacancy_generator.structure_ops import (
            make_rattled_copy_near_vacancies,
            remove_sites_from_structure,
        )
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        rng = np.random.default_rng(42)
        rattled, perturbed = make_rattled_copy_near_vacancies(
            defect, poscar_structure, combo, radius=4.0, max_displacement=0.1, rng=rng,
            rattle_all=True,
        )
        assert len(perturbed) == len(defect), (
            f"Expected all {len(defect)} atoms in perturbed list, got {len(perturbed)}"
        )

    def test_rattle_local_only_perturbs_subset(self, poscar_structure):
        """rattle_all=False should displace only atoms near the vacancy (fewer than all)."""
        from vacancy_generator.structure_ops import (
            make_rattled_copy_near_vacancies,
            remove_sites_from_structure,
        )
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        rng = np.random.default_rng(99)
        _, perturbed_local = make_rattled_copy_near_vacancies(
            defect, poscar_structure, combo, radius=4.0, max_displacement=0.1, rng=rng,
            rattle_all=False,
        )
        assert len(perturbed_local) < len(defect), (
            "Local rattling should perturb fewer atoms than the full structure"
        )


# ===========================================================================
# symmetry
# ===========================================================================

class TestSymmetry:
    def test_make_combo_hash_deterministic(self, poscar_structure):
        from vacancy_generator.symmetry import make_combo_hash
        recipe = {"Mg": 1}
        h1 = make_combo_hash(poscar_structure, recipe, (0,), (1, 1, 1))
        h2 = make_combo_hash(poscar_structure, recipe, (0,), (1, 1, 1))
        assert h1 == h2

    def test_make_combo_hash_different_combos_differ(self, poscar_structure):
        """The hash is of the canonical combination as given: different tuples give
        different hashes (canonicalisation happens before, see below)."""
        from vacancy_generator.symmetry import make_combo_hash
        recipe = {"Mg": 1}
        h1 = make_combo_hash(poscar_structure, recipe, (0,), (1, 1, 1))
        h2 = make_combo_hash(poscar_structure, recipe, (3,), (1, 1, 1))
        assert h1 != h2
        for h in (h1, h2):
            assert len(h) == 16 and int(h, 16) >= 0
        assert make_combo_hash(poscar_structure, recipe, (0,), (2, 1, 1)) != h1

    def test_canonicalize_combo_equivalent_sites(self, parent_symmetry):
        """All 8 Mg sites are equivalent: every Mg vacancy canonicalises to (0,)."""
        from vacancy_generator.symmetry import canonicalize_combo
        maps = list(parent_symmetry.maps)
        assert {canonicalize_combo((i,), maps) for i in range(8)} == {(0,)}

    @staticmethod
    def _unique(structure, symmetry, recipe):
        from vacancy_generator.recipe import generate_raw_removal_combinations
        from vacancy_generator.symmetry import keep_only_unique_combinations_by_hash
        raw = generate_raw_removal_combinations(structure, recipe)
        return raw, keep_only_unique_combinations_by_hash(
            raw, structure, recipe, list(symmetry.maps), (1, 1, 1))

    def test_keep_unique_combinations_reduces_count(self, poscar_structure, parent_symmetry):
        raw, (unique, _, _) = self._unique(poscar_structure, parent_symmetry, {"Mg": 1})
        # All Mg sites are symmetry-equivalent in this cubic structure
        assert len(raw) == 8
        assert unique == [(0,)]

    def test_keep_unique_combinations_hashes_are_unique(self, poscar_structure,
                                                        parent_symmetry):
        """Mg:2: 28 raw pairs, 2 inequivalent ones with distinct hashes."""
        raw, (unique, combo_to_hash, combo_to_canonical) = self._unique(
            poscar_structure, parent_symmetry, {"Mg": 2})
        assert len(raw) == 28
        assert unique == [(0, 1), (0, 2)]
        assert set(combo_to_hash) == set(combo_to_canonical) == set(unique)
        assert len(set(combo_to_hash.values())) == 2


# ===========================================================================
# migration
# ===========================================================================

class TestMigration:
    def test_expand_migration_target_families_all(self):
        from vacancy_generator.migration import expand_migration_target_families
        families = expand_migration_target_families("all")
        assert set(families) == {"direct", "tetrahedral", "octahedral"}

    def test_expand_migration_target_families_direct(self):
        from vacancy_generator.migration import expand_migration_target_families
        assert expand_migration_target_families("direct") == ["direct"]

    def test_expand_migration_target_families_invalid(self):
        from vacancy_generator.migration import expand_migration_target_families
        with pytest.raises(ValueError):
            expand_migration_target_families("bogus")

    def test_find_migration_candidates_returns_same_species(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        vacancy_idx = 0  # Mg site
        vacancy_symbol = poscar_structure[vacancy_idx].specie.symbol
        candidates = find_migration_candidates(
            poscar_structure,
            vacancy_index=vacancy_idx,
            forbidden_indices=(vacancy_idx,),
            max_candidates=4,
            cutoff=6.0,
        )
        assert len(candidates) == 4
        for c in candidates:
            assert poscar_structure[c].specie.symbol == vacancy_symbol

    def test_find_migration_candidates_respects_max(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        candidates = find_migration_candidates(
            poscar_structure,
            vacancy_index=0,
            forbidden_indices=(0,),
            max_candidates=3,
            cutoff=10.0,
        )
        # 6 Mg within 10 Å (test_large_cutoff_still_includes_far_shell): the nearest 3
        assert len(candidates) == 3
        assert set(candidates) < {1, 3, 5, 7}

    # -- hop_cutoff fallback (bug 6): nearest shell only ---------------------

    NEAREST_MG_MG_A = 4.8066  # Mg-Mg nearest shell around site 0 in vacancy_generator/POSCAR

    def test_fallback_keeps_only_nearest_shell(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=6, cutoff=4.0,
        )
        assert sorted(candidates) == [1, 3, 5, 7]
        for idx in candidates:
            assert poscar_structure.get_distance(0, idx) == pytest.approx(
                self.NEAREST_MG_MG_A, abs=1e-3)

    def test_fallback_records_vacancy_and_nearest_distance(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        fallbacks: list = []
        find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=6, cutoff=4.0, fallbacks=fallbacks,
        )
        assert len(fallbacks) == 1
        assert fallbacks[0][0] == 0
        assert fallbacks[0][1] == pytest.approx(self.NEAREST_MG_MG_A, abs=1e-3)

    def test_fallback_shell_tolerance_and_tie_order(self):
        from vacancy_generator.migration import (
            FALLBACK_SHELL_TOLERANCE_A,
            find_migration_candidates,
        )
        assert FALLBACK_SHELL_TOLERANCE_A == 0.01
        a = 20.0
        lattice = Lattice.cubic(a)
        # index: 0 vacancy, 1 at d+0.005, 2 at d, 3 at d+0.05, 4 at d (other side), 5 other species
        coords = [
            [0.0, 0.0, 0.0],
            [5.005 / a, 0.0, 0.0],
            [0.0, 5.0 / a, 0.0],
            [0.0, 0.0, 5.05 / a],
            [0.0, 1.0 - 5.0 / a, 0.0],
            [3.0 / a, 0.0, 0.0],
        ]
        structure = Structure(lattice, ["Mg", "Mg", "Mg", "Mg", "Mg", "Se"], coords)
        fallbacks: list = []
        candidates = find_migration_candidates(
            structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=10, cutoff=4.0, fallbacks=fallbacks,
        )
        assert candidates == [2, 4, 1]
        assert fallbacks == [(0, pytest.approx(5.0))]

    def test_fallback_capped_by_max_candidates(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=2, cutoff=4.0,
        )
        assert sorted(candidates) == [1, 3]

    def test_no_fallback_when_cutoff_catches_atoms(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        fallbacks: list = []
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=6, cutoff=6.0, fallbacks=fallbacks,
        )
        assert fallbacks == []
        assert sorted(candidates) == [1, 3, 5, 7]

    def test_large_cutoff_still_includes_far_shell(self, poscar_structure):
        from vacancy_generator.migration import find_migration_candidates
        fallbacks: list = []
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=6, cutoff=10.0, fallbacks=fallbacks,
        )
        assert fallbacks == []
        assert len(candidates) == 6
        far = [poscar_structure.get_distance(0, i) for i in candidates[4:]]
        assert far == pytest.approx([7.849, 7.849], abs=1e-3)

    def test_enumerate_assignments_fallback_gives_nearest_shell(self, poscar_structure):
        from vacancy_generator.migration import enumerate_migration_assignments
        fallbacks: list = []
        assignments = enumerate_migration_assignments(
            poscar_structure, vacancy_indices=(0,), max_candidates_per_vacancy=6,
            cutoff=4.0, max_assignments=5, fallbacks=fallbacks,
        )
        assert sorted(assignments) == [(1,), (3,), (5,), (7,)]
        assert [v for v, _ in fallbacks] == [0]

    def test_runner_reports_hop_cutoff_fallback(self, tmp_path):
        run = run_migration(tmp_path, "out", {
            "target_family": "direct", "hop_cutoff": 4.0, "max_assignments": 1,
            "path_images": 2, "seeds_per_image": 0})
        # Mg:1 in this spinel has one symmetry-unique combination -> one case.
        assert run.summary["migration_hop_cutoff_fallbacks"] == 1
        assert run.summary["migration_combos_without_paths"] == 0
        raw = run.stdout
        assert "\nWARNING: hop_cutoff" in raw
        lines = [ln for ln in raw.splitlines() if "WARNING: hop_cutoff" in ln]
        assert len(lines) == 1
        assert lines[0].startswith("WARNING:")
        assert "1 vacancy case(s)" in lines[0]
        assert "4.81 Å" in lines[0]
        assert "WARNING" not in raw.replace("WARNING: hop_cutoff", "")

    def test_forbidden_nearest_atoms_trigger_fallback(self):
        """In a multi-vacancy combo the other vacancy is never a candidate,
        even when it is the only same-species atom within the cutoff."""
        from vacancy_generator.migration import find_migration_candidates
        a = 20.0
        coords = [
            [0.0, 0.0, 0.0],        # 0 vacancy
            [3.0 / a, 0.0, 0.0],    # 1 second vacancy (forbidden), within cutoff
            [0.0, 5.0 / a, 0.0],    # 2 nearest allowed shell
            [0.0, 0.0, 8.0 / a],    # 3 farther
        ]
        structure = Structure(Lattice.cubic(a), ["Mg"] * 4, coords)
        fallbacks: list = []
        candidates = find_migration_candidates(
            structure, vacancy_index=0, forbidden_indices=(0, 1),
            max_candidates=6, cutoff=4.0, fallbacks=fallbacks,
        )
        assert candidates == [2]
        assert fallbacks == [(0, pytest.approx(5.0))]

    def test_no_same_species_atoms_returns_empty(self):
        from vacancy_generator.migration import find_migration_candidates
        a = 10.0
        coords = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.5, 0.0]]
        structure = Structure(Lattice.cubic(a), ["Mg", "Se", "Se"], coords)
        fallbacks: list = []
        candidates = find_migration_candidates(
            structure, vacancy_index=0, forbidden_indices=(0,),
            max_candidates=6, cutoff=4.0, fallbacks=fallbacks,
        )
        assert candidates == []
        assert fallbacks == []

    def test_enumerate_no_injective_assignment(self):
        """Two vacancies whose only candidate is the same atom: no assignment."""
        from vacancy_generator.migration import enumerate_migration_assignments
        a = 20.0
        coords = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0, 0.0]]
        structure = Structure(Lattice.cubic(a), ["Mg"] * 3, coords)
        assert enumerate_migration_assignments(
            structure, vacancy_indices=(0, 1), max_candidates_per_vacancy=6,
            cutoff=6.0, max_assignments=5,
        ) == []

    def test_runner_counts_combos_without_paths(self, tmp_path):
        """Mg:2 in a cell with 3 Mg leaves one Mg for two vacancies: no paths."""
        a = 8.0
        coords = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0, 0.0],
                  [0.0, 0.5, 0.5], [0.5, 0.5, 0.5]]
        structure = Structure(Lattice.cubic(a), ["Mg", "Mg", "Mg", "Se", "Se"], coords)
        poscar = tmp_path / "POSCAR"
        structure.to(filename=str(poscar), fmt="poscar")
        run = run_migration(tmp_path, "out", {
            "target_family": "direct", "hop_cutoff": 6.0, "path_images": 2,
            "seeds_per_image": 0}, poscar=poscar, recipe="Mg:2")
        summary = run.summary
        # every combination: one Mg is left for two vacancies
        assert summary["migration_combos_without_paths"] == summary["unique_combinations"] == 2
        assert summary["migration_path_images_written"] == 0
        assert "\nWARNING: " in run.stdout
        lines = [ln for ln in run.stdout.splitlines()
                 if "have no source->vacancy assignment" in ln]
        assert len(lines) == 1
        assert lines[0].startswith(
            f"WARNING: {summary['migration_combos_without_paths']} of ")

    def test_enumerate_migration_assignments_single_vacancy(self, poscar_structure):
        from vacancy_generator.migration import enumerate_migration_assignments
        assignments = enumerate_migration_assignments(
            poscar_structure,
            vacancy_indices=(0,),
            max_candidates_per_vacancy=4,
            cutoff=6.0,
            max_assignments=3,
        )
        assert len(assignments) == 3
        for assignment in assignments:
            assert len(assignment) == 1

    def test_build_migration_image_fraction_zero_is_start(self, poscar_structure):
        from vacancy_generator.migration import build_migration_image, find_migration_candidates
        from vacancy_generator.structure_ops import remove_sites_from_structure
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=combo,
            max_candidates=1, cutoff=8.0,
        )
        assert candidates == [1]
        source_idx = candidates[0]
        img = build_migration_image(
            defect_structure=defect,
            parent_structure=poscar_structure,
            vacancy_indices=combo,
            source_indices=(source_idx,),
            image_fraction=0.0,
            saddle_shift=0.0,
            saddle_sign=1,
            target_family="direct",
        )
        assert len(img) == len(defect)
        # fraction 0 is the vacancy structure itself: every atom at its site
        delta = img.frac_coords - defect.frac_coords
        assert np.abs(delta - np.round(delta)).max() < 1e-8

    def test_build_migration_image_fraction_one_near_vacancy(self, poscar_structure):
        from vacancy_generator.migration import build_migration_image, find_migration_candidates
        from vacancy_generator.structure_ops import (
            parent_indices_to_defect_indices,
            remove_sites_from_structure,
        )
        combo = (0,)
        defect = remove_sites_from_structure(poscar_structure, combo)
        candidates = find_migration_candidates(
            poscar_structure, vacancy_index=0, forbidden_indices=combo,
            max_candidates=1, cutoff=8.0,
        )
        assert candidates == [1]
        source_idx = candidates[0]
        img = build_migration_image(
            defect_structure=defect,
            parent_structure=poscar_structure,
            vacancy_indices=combo,
            source_indices=(source_idx,),
            image_fraction=1.0,
            saddle_shift=0.0,
            saddle_sign=1,
            target_family="direct",
        )
        # At fraction=1 the source atom should be near the vacancy site
        defect_idx = parent_indices_to_defect_indices(len(poscar_structure), combo)[source_idx]
        vacancy_cart = poscar_structure[0].coords
        atom_cart = img[defect_idx].coords
        dist = np.linalg.norm(atom_cart - vacancy_cart)
        assert dist < 1.0  # Should be within 1 Å of the vacancy

    def test_choose_perpendicular_unit_orthogonal(self):
        from vacancy_generator.migration import choose_perpendicular_unit
        v = np.array([1.0, 0.0, 0.0])
        perp = choose_perpendicular_unit(v)
        assert abs(np.dot(v, perp)) < 1e-10
        assert np.linalg.norm(perp) == pytest.approx(1.0)

    def test_safe_unit_vector_normalizes(self):
        from vacancy_generator.migration import _safe_unit_vector
        result = _safe_unit_vector(np.array([3.0, 0.0, 0.0]))
        assert np.linalg.norm(result) == pytest.approx(1.0)

    def test_safe_unit_vector_zero_returns_none(self):
        from vacancy_generator.migration import _safe_unit_vector
        result = _safe_unit_vector(np.array([0.0, 0.0, 0.0]))
        assert result is None


# ===========================================================================
# io
# ===========================================================================

class TestIO:
    def test_structure_filename_base(self):
        from vacancy_generator.io import structure_filename
        name = structure_filename("POSCAR", "Mg1", 3, None, ".vasp")
        assert name == "POSCAR_Mg1_base0003.vasp"

    def test_structure_filename_seed(self):
        from vacancy_generator.io import structure_filename
        name = structure_filename("POSCAR", "Mg1", 3, 7, ".vasp")
        assert name == "POSCAR_Mg1_base0003_seed007.vasp"

    def test_migration_filename_positive_sign(self):
        from vacancy_generator.io import migration_filename
        name = migration_filename("POSCAR", "Mg1", 1, "direct", 2, 3, 1, ".vasp")
        assert "pimg003" in name
        assert "direct" in name

    def test_migration_filename_negative_sign(self):
        from vacancy_generator.io import migration_filename
        name = migration_filename("POSCAR", "Mg1", 1, "direct", 2, 3, -1, ".vasp")
        assert "mimg003" in name

    def test_write_poscar_creates_file(self, poscar_structure, tmp_path):
        from vacancy_generator.io import write_poscar
        out = str(tmp_path / "test.vasp")
        write_poscar(poscar_structure, out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    def test_save_json_creates_file(self, tmp_path):
        from vacancy_generator.io import save_json
        path = str(tmp_path / "data.json")
        save_json({"key": "value", "count": 42}, path)
        assert os.path.isfile(path)
        with open(path) as f:
            data = json.load(f)
        assert data["count"] == 42

    def test_save_metadata_csv_creates_file(self, tmp_path):
        from vacancy_generator.io import save_metadata_csv
        records = [{"record_type": "base", "defect_class": "Mg1", "combo_index": 1}]
        path = str(tmp_path / "meta.csv")
        save_metadata_csv(records, path)
        assert os.path.isfile(path)

    def test_save_metadata_csv_empty_does_not_create(self, tmp_path):
        from vacancy_generator.io import save_metadata_csv
        path = str(tmp_path / "empty.csv")
        save_metadata_csv([], path)
        assert not os.path.isfile(path)

    def test_build_base_record_fields(self):
        from vacancy_generator.io import build_base_record
        ctx = combo_context(combo=(5,), canonical_combo=(5,))
        record = build_base_record(ctx, poscar_name="foo.vasp", extxyz_name=None)
        assert record.record_type == "base"
        assert record.distance_filter_passed is True
        assert record.n_removed_total == 1

    def test_build_seed_record_rejected(self):
        from vacancy_generator.io import build_seed_record
        ctx = combo_context(combo=(5,), canonical_combo=(5,))
        record = build_seed_record(
            ctx, seed_offset=2, perturb_radius=4.0, amplitude=0.1,
            perturbed_indices=[3, 4], passed=False, reason={"pair": (0, 1)},
            poscar_name="", extxyz_name=None,
        )
        assert record.record_type == "rejected_seed"
        assert record.distance_filter_passed is False


# ===========================================================================
# Config
# ===========================================================================

class TestConfig:
    """MigrationRunConfig of the generator (more value checks: test_config.py; the
    missing recipe: test_config.py::TestValueErrors::test_missing_recipe)."""

    @staticmethod
    def _config(tmp_path, body: str):
        from vacancy_generator.config import MigrationRunConfig
        path = tmp_path / "test.inp"
        path.write_text("[defect]\nrecipe = Mg:1\n" + body)
        return MigrationRunConfig.from_inp_file(str(path))

    def test_from_inp_file_defaults(self, tmp_path):
        config = self._config(tmp_path, "[migration]\nsampling_seed = 42\n")
        assert config.recipe_text == "Mg:1"
        assert config.poscar_file == "POSCAR"
        assert config.path_images == 5
        assert config.dft_setup is None

    @pytest.mark.parametrize("body, expected", [
        ("[migration]\nsampling_seed = 0\n", 0),
        (f"[migration]\nsampling_seed = {2**63 - 1}\n", 2**63 - 1),   # largest
        ("", 42),                                                    # default
        ("[migration]\npath_images = 3\n", 42),
    ])
    def test_sampling_seed_accepted(self, tmp_path, body, expected):
        from vacancy_generator.config import DEFAULT_SAMPLING_SEED
        assert DEFAULT_SAMPLING_SEED == 42
        assert self._config(tmp_path, body).sampling_seed == expected

    @pytest.mark.parametrize("value, match", [
        *[(v, rf"sampling_seed must be >= 0 and < 2\*\*63.*{v}") for v in ("-1", str(2**63))],
        *[(v, rf"\[migration\] sampling_seed must be an integer >= 0, got '{v}'")
          for v in ("", "abc", "4.2")],
    ])
    def test_sampling_seed_rejected(self, tmp_path, value, match):
        with pytest.raises(ValueError, match=match):
            self._config(tmp_path, f"[migration]\nsampling_seed = {value}\n")

    def test_from_inp_file_invalid_path_images_raises(self, tmp_path):
        with pytest.raises(ValueError, match="path_images"):
            self._config(tmp_path, "\n[migration]\nsampling_seed = 42\npath_images = 1\n")

    @pytest.mark.parametrize("dft_setup", ["", "[dft_setup]\nenabled = false\n"])
    def test_dft_setup_absent(self, tmp_path, dft_setup):
        config = self._config(tmp_path, "[migration]\nsampling_seed = 42\n" + dft_setup)
        assert config.dft_setup is None

    @pytest.mark.parametrize("line, message", [
        ("enabled = true", "input_dir"),
        ("path_to_potcar = POTCAR", "path_to_potcar"),
    ])
    def test_dft_setup_invalid_keys_raise(self, tmp_path, line, message):
        with pytest.raises(ValueError, match=message):
            self._config(tmp_path, f"[migration]\nsampling_seed = 42\n[dft_setup]\n{line}\n")

    def test_dft_setup_reads_input_dir(self, tmp_path):
        config = self._config(
            tmp_path, "[migration]\nsampling_seed = 42\n[dft_setup]\ninput_dir = ./inputs  # x\n")
        assert config.dft_setup is not None
        assert config.dft_setup.input_dir == "./inputs"


# ===========================================================================
# Single-point inputs (file_input_package + staging)
# ===========================================================================

class TestSinglePointInputs:
    @staticmethod
    def _input_dir(tmp_path, **overrides):
        """Write an input folder; pass ``NAME=None`` to leave a file out. The POTCAR
        headers match vacancy_generator/POSCAR (Mg Sc Se), for the DFT input check."""
        return write_inputs(tmp_path / "inputs", **overrides)

    def test_not_a_folder_raises(self, tmp_path):
        from vacancy_generator.file_input_package import load_single_point_inputs
        with pytest.raises(NotADirectoryError):
            load_single_point_inputs(str(tmp_path / "nope"))

    def test_lists_all_missing_files(self, tmp_path):
        from vacancy_generator.file_input_package import load_single_point_inputs
        folder = self._input_dir(tmp_path, INCAR=None, POTCAR=None)
        with pytest.raises(FileNotFoundError, match=r"INCAR, POTCAR"):
            load_single_point_inputs(str(folder))

    def test_job_script_in_input_dir_ignored(self, tmp_path, capsys):
        # The job script is generated at submission (ml_database.submit) now.
        from vacancy_generator.file_input_package import load_single_point_inputs
        folder = self._input_dir(tmp_path, **{"single_point.job": "#!/bin/bash\n"})
        inputs = load_single_point_inputs(str(folder))
        assert "single_point.job" not in inputs.files()
        out = capsys.readouterr().out
        assert "WARNING" in out and "single_point.job" in out and "ignored" in out

    def test_kpoints_optional_with_kspacing(self, tmp_path):
        from vacancy_generator.file_input_package import load_single_point_inputs
        folder = self._input_dir(tmp_path, KPOINTS=None, INCAR="KSPACING = 0.2\n")
        inputs = load_single_point_inputs(str(folder))
        assert "KPOINTS" not in inputs.files()

    @pytest.mark.parametrize("incar", ["ENCUT = 520\n", "# KSPACING = 0.2\n"])
    def test_no_kpoints_no_kspacing_raises(self, tmp_path, incar):
        from vacancy_generator.file_input_package import load_single_point_inputs
        folder = self._input_dir(tmp_path, KPOINTS=None, INCAR=incar)
        with pytest.raises(ValueError, match="KSPACING"):
            load_single_point_inputs(str(folder))

    @staticmethod
    def _run(tmp_path, input_dir):
        run_migration(tmp_path, "out", {
            "sampling_seed": 42, "target_family": "direct", "max_assignments": 1,
            "path_images": 3, "seeds_per_image": 1}, dft_setup={"input_dir": input_dir})
        return tmp_path / "out"

    def test_runner_links_inputs_into_every_structure_folder(self, tmp_path):
        out = self._run(tmp_path, self._input_dir(tmp_path))
        # The links must survive moving the whole output tree.
        moved = tmp_path / "moved"
        out.rename(moved)
        folders = [p for p in moved.iterdir() if p.is_dir()]
        assert folders
        for folder in folders:
            assert (folder / "POSCAR").is_file()
            assert not (folder / "single_point.job").exists()
            for name in ("INCAR", "POTCAR", "KPOINTS"):
                assert (folder / name).is_symlink()
                assert os.readlink(folder / name) == f"../{name}"
                assert (folder / name).read_bytes() == (tmp_path / "inputs" / name).read_bytes()

    def test_runner_writes_nothing_if_inputs_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self._run(tmp_path, self._input_dir(tmp_path, INCAR=None))
        assert not (tmp_path / "out").exists()


# ===========================================================================
# JSON serialisability
# ===========================================================================

class TestJSONSerialisability:
    """Ensure every record type and report produced by the pipeline is JSON-safe.

    This guards against the class of bug where dict keys or values contain
    Python-only types (tuples, numpy scalars, etc.) that json.dump rejects.
    """

    @staticmethod
    def _assert_json_round_trips(data: object, label: str) -> None:
        """Serialise to a string and parse it back: no TypeError, and the parsed data
        equals the input.

        Accepts plain JSON-able data (dicts/lists) or a MetadataRecord, which
        is flattened via ``to_dict()`` first since dataclasses are not
        natively JSON-serialisable.
        """
        from vacancy_generator.records import MetadataRecord
        payload = data.to_dict() if isinstance(data, MetadataRecord) else data
        try:
            serialised = json.dumps(payload)
        except TypeError as exc:
            raise AssertionError(f"{label} is not JSON-serialisable: {exc}") from exc
        assert json.loads(serialised) == payload, label

    _REJECTED_REASON = {"pair": (0, 1), "species": ("Mg", "Mg"), "distance": 0.3,
                        "minimum_allowed": 0.8}

    @staticmethod
    def _record(kind: str):
        from vacancy_generator.io import (
            build_base_record, build_migration_record, build_seed_record)
        ctx = combo_context()
        if kind == "base":
            return build_base_record(ctx, poscar_name="foo.vasp", extxyz_name=None)
        if kind == "seed":
            return build_seed_record(
                ctx, seed_offset=1, perturb_radius=4.0, amplitude=0.05,
                perturbed_indices=[2, 3], passed=True, reason=None,
                poscar_name="foo_seed.vasp", extxyz_name=None)
        if kind == "rejected_seed":
            return build_seed_record(
                ctx, seed_offset=2, perturb_radius=4.0, amplitude=0.1,
                perturbed_indices=[2], passed=False,
                reason=TestJSONSerialisability._REJECTED_REASON,
                poscar_name="", extxyz_name=None)
        return build_migration_record(
            ctx, poscar_name="img.vasp", extxyz_name=None,
            path_index=1, image_index=2, path_fraction=0.5, source_indices=(3,),
            vacancy_indices=(0,), target_family="direct",
            target_points=None, saddle_sign=1, record_type="path_saddle")

    @pytest.mark.parametrize("kind, record_type", [
        ("base", "base"), ("seed", "seed"), ("rejected_seed", "rejected_seed"),
        ("migration", "path_saddle")])
    def test_record_is_json_serialisable(self, kind, record_type):
        record = self._record(kind)
        assert record.record_type == record_type
        self._assert_json_round_trips(record, f"{kind} record")
        if kind == "migration":
            assert record.to_dict()["image_index"] == 2

    def test_sampling_seed_reaches_every_record(self):
        from vacancy_generator.io import (
            _METADATA_FIELD_ORDER, build_base_record, build_migration_record,
        )
        ctx = combo_context(sampling_seed=42)
        base = build_base_record(ctx, poscar_name="b.vasp", extxyz_name=None)
        image = build_migration_record(
            ctx, poscar_name="img.vasp", extxyz_name=None, path_index=1,
            image_index=0, path_fraction=0.0, source_indices=(3,),
            vacancy_indices=(0,), target_family="direct", target_points=None,
            saddle_sign=1, record_type="path_start",
        )
        assert base.to_dict()["sampling_seed"] == image.to_dict()["sampling_seed"] == 42
        assert combo_context().common_fields()["sampling_seed"] is None
        order = _METADATA_FIELD_ORDER
        assert order.index("sampling_seed") == order.index("seed_index") + 1

    def test_write_structures_seeded_writes_sampling_seed_zero(self, poscar_structure, tmp_path):
        """Interactive seeded mode: sampling_seed 0 (falsy) reaches base, seed and
        rejected-seed records."""
        records, _ = write_structures(poscar_structure, tmp_path, (0,))
        types = {r.record_type for r in records}
        assert {"base", "seed", "rejected_seed"} <= types
        assert all(r.sampling_seed == 0 for r in records)
        sidecars = list(tmp_path.glob("*/*.json"))
        assert sidecars
        assert all(json.loads(p.read_text())["sampling_seed"] == 0 for p in sidecars)

    def test_dataset_report_base_mode_is_json_serialisable(self):
        from vacancy_generator.io import build_base_record
        from vacancy_generator.reporting import build_dataset_report
        records = [
            build_base_record(
                combo_context(combo_index=i), poscar_name=f"foo{i}.vasp",
                extxyz_name=None,
            )
            for i in range(3)
        ]
        summary = {"defect_local_soap_diversity_used": False, "soap_settings": None}
        report = build_dataset_report(records, summary)
        self._assert_json_round_trips(report, "dataset report (base mode)")

    def test_dataset_report_migration_mode_is_json_serialisable(self, poscar_structure):
        """Regression test for tuple keys in migration_path_index_counts."""
        from vacancy_generator.io import build_migration_record
        from vacancy_generator.reporting import build_dataset_report

        families = ["direct", "tetrahedral", "octahedral"]
        records = []
        for family in families:
            for path_idx in range(1, 3):
                for img_idx, fraction in enumerate([0.0, 0.5, 1.0]):
                    rtype = {0: "path_start", 1: "path_saddle", 2: "path_end"}[img_idx]
                    records.append(build_migration_record(
                        combo_context(),
                        poscar_name=f"{family}_{path_idx}_{img_idx}.vasp",
                        extxyz_name=None, path_index=path_idx, image_index=img_idx,
                        path_fraction=fraction,
                        source_indices=(3,), vacancy_indices=(0,), target_family=family,
                        target_points=None, saddle_sign=1, record_type=rtype,
                    ))
        summary = {"defect_local_soap_diversity_used": False, "soap_settings": None}
        report = build_dataset_report(records, summary)
        # All keys in migration_path_index_counts must be strings, not tuples
        counts = report["migration_path_index_counts"]
        assert counts
        for key in counts:
            assert isinstance(key, str), f"Non-string key found: {key!r}"
        self._assert_json_round_trips(report, "dataset report (migration mode)")

    def test_save_json_round_trips_nested_data(self, tmp_path):
        from vacancy_generator.io import save_json
        data = {
            "string": "hello",
            "integer": 42,
            "float": 3.14,
            "bool": True,
            "none": None,
            "list": [1, 2, 3],
            "nested": {"a": [1.0, 2.0], "b": "x"},
        }
        path = str(tmp_path / "round_trip.json")
        save_json(data, path)
        with open(path) as f:
            recovered = json.load(f)
        assert recovered == data

    def test_save_json_list_of_records(self, tmp_path):
        from vacancy_generator.io import build_base_record, save_json
        records = [
            build_base_record(
                combo_context(combo_index=i), poscar_name=f"foo{i}.vasp",
                extxyz_name=None,
            )
            for i in range(5)
        ]
        path = str(tmp_path / "records.json")
        save_json(records, path)
        with open(path) as f:
            recovered = json.load(f)
        assert len(recovered) == 5
        assert all(r["record_type"] == "base" for r in recovered)


# ===========================================================================
# [migration] symmetry_reduction
# ===========================================================================

def _tight_matcher():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return StructureMatcher(ltol=0.01, stol=0.01, angle_tol=0.1, primitive_cell=False,
                            scale=False, attempt_supercell=False)


class TestMigrationSymmetry:
    """Pre-check (migration_symmetry.py), structure checks (StructureDuplicateFilter),
    the options in config.py and their effect on a runner run. The example cell
    (vacancy_generator/POSCAR = input_files/POSCAR) has 192 operations; Mg:1 has one
    combination (site 0) with 4 hops at 4.807 Å (hop_cutoff 4.0 -> nearest shell)."""

    COMBO = (0,)

    @pytest.fixture(scope="class")
    def sym(self, parent_symmetry):
        return parent_symmetry

    @pytest.fixture(scope="class")
    def defect(self, poscar_structure):
        from vacancy_generator.structure_ops import remove_sites_from_structure
        return remove_sites_from_structure(poscar_structure, self.COMBO)

    def _assignments(self, structure, combo=COMBO, cap=None):
        from vacancy_generator.migration import enumerate_migration_assignments
        return enumerate_migration_assignments(
            structure, combo, max_candidates_per_vacancy=6, cutoff=4.0, max_assignments=cap)

    def _reduce(self, structure, defect, sym, *, combo=COMBO, signs=(1,), shift=0.0,
                n_images=8, cap=None, family="direct", assignments=None):
        from vacancy_generator.migration_symmetry import reduce_migration_paths
        if assignments is None:
            assignments = self._assignments(structure, combo)
        return reduce_migration_paths(
            parent_structure=structure, defect_structure=defect, combo=combo,
            assignments=assignments, saddle_signs=list(signs), target_family=family,
            path_images=n_images, saddle_shift=shift, parent_symmetry=sym,
            max_assignments=cap,
        )

    @staticmethod
    def _summary(reduced, n_images=8):
        """[(path_index, class_size, t_max, [multiplicity per image])]"""
        return [(k.path.path_index, k.class_size, k.t_max,
                 [k.multiplicity(float(t)) for t in k.fractions(n_images)])
                for k in reduced.paths]

    def _image(self, structure, defect, assignment, fraction, shift=0.0, sign=1,
               combo=COMBO, family="direct"):
        from vacancy_generator.migration import build_migration_image
        return build_migration_image(defect, structure, combo, assignment, fraction,
                                     shift, sign, family)

    # -- enumeration ---------------------------------------------------------

    def test_uncapped_enumeration_extends_capped(self, poscar_structure):
        full = self._assignments(poscar_structure)
        assert full == [(1,), (3,), (5,), (7,)]
        assert self._assignments(poscar_structure, cap=2) == full[:2]

    def test_uncapped_enumeration_bound(self, poscar_structure, monkeypatch):
        from vacancy_generator import migration
        monkeypatch.setattr(migration, "MAX_ENUMERATED_ASSIGNMENTS", 3)
        with pytest.raises(ValueError, match="More than 3 source->vacancy assignments"):
            self._assignments(poscar_structure)
        # a cap is never refused
        assert len(self._assignments(poscar_structure, cap=4)) == 4

    def test_combo_stabilizer(self, sym):
        from vacancy_generator.symmetry import combo_stabilizer
        stab = combo_stabilizer(self.COMBO, list(sym.maps))
        assert len(stab) == 24 and all(sym.maps[k][0] == 0 for k in stab)

    def test_parent_symmetry_maps_unchanged(self, poscar_structure, sym):
        from vacancy_generator.symmetry import build_parent_symmetry_maps
        assert build_parent_symmetry_maps(poscar_structure, 1e-3, 1e-4) == list(sym.maps)
        assert len(sym.ops) == len(sym.maps) == 192

    # -- time groups (generic) -------------------------------------------------

    def test_time_group_closure_and_segment(self):
        from vacancy_generator.migration_symmetry import (
            IDENTITY_MAP, TimeMap, close_time_group, fundamental_segment, t_orbit_size)
        identity = close_time_group([])
        assert identity == [IDENTITY_MAP] and fundamental_segment(identity) == 1.0
        reversal = close_time_group([TimeMap(-1, 1.0)])
        assert [(g.a, g.b) for g in reversal] == [(1, 0.0), (-1, 1.0)]
        assert fundamental_segment(reversal) == 0.5
        assert [t_orbit_size(reversal, t) for t in (0.0, 0.25, 0.5)] == [2, 2, 1]
        assert t_orbit_size(identity, 0.25) == 1

    # -- pre-check: hop orbits and reduction within a path ---------------------

    def test_straight_hop_reduced_by_reversal(self, poscar_structure, defect, sym):
        """saddle_shift 0: the 4 hops are one orbit and the reversal operation of the
        hop maps it onto itself (t -> 1 - t): [0, 0.5] with the 8 images spread over
        it (t = k/14); multiplicity 4 hops x 2, 4 at the midpoint."""
        red = self._reduce(poscar_structure, defect, sym)
        assert self._summary(red) == [(1, 4, 0.5, [8] * 7 + [4])]
        assert np.allclose(red.paths[0].fractions(8), np.arange(8) / 14)
        assert red.paths_removed == 3
        assert red.min_adjacent_shift_A == pytest.approx(4.8066 / 14, abs=1e-3)

    def test_orbit_paths_are_symmetry_images_when_heuristic_is_symmetric(
            self, poscar_structure, defect, sym):
        """With saddle_shift 0 the heuristic happens to be symmetric: the curve of
        every hop of the orbit is the symmetry image of path 1's curve."""
        from vacancy_generator.migration_symmetry import (
            MigrationPath, curves_match, moving_atom_curves)
        lattice = np.array(poscar_structure.lattice.matrix)
        first = moving_atom_curves(poscar_structure, defect, self.COMBO,
                                   MigrationPath(1, (1,), 1), 0.0, "direct")
        for source in (3, 5, 7):
            other = moving_atom_curves(poscar_structure, defect, self.COMBO,
                                       MigrationPath(2, (source,), 1), 0.0, "direct")
            assert any(
                curves_match(op.operate_multi(first[0]), other[0], lattice)
                for op, m in zip(sym.ops, sym.maps) if m[0] == 0 and m[1] == source
            )

    def test_reversal_is_exact(self, poscar_structure, defect):
        """What the reduction relies on, checked independently: image t of hop 1 is
        image 1-t of hop 1, and image t of every other hop (saddle_shift 0)."""
        sm = _tight_matcher()
        first = self._image(poscar_structure, defect, (1,), 2 / 7)
        assert sm.fit(first, self._image(poscar_structure, defect, (1,), 5 / 7))
        for other in ((3,), (5,), (7,)):
            assert sm.fit(first, self._image(poscar_structure, defect, other, 2 / 7))
        assert not sm.fit(first, self._image(poscar_structure, defect, (1,), 3 / 7))

    def test_no_reduction_with_one_bumped_side(self, poscar_structure, defect, sym):
        """saddle_shift > 0, one side: the reversal maps the + bump onto the - side,
        so the path is not its own reversal: t_max = 1, every image stands for 4."""
        red = self._reduce(poscar_structure, defect, sym, shift=0.15)
        assert self._summary(red) == [(1, 4, 1.0, [4] * 8)]
        assert len(red.paths[0].time_group) == 1 and red.paths_removed == 3
        # independent check: + is not its own reversal, but - reversed is
        sm = _tight_matcher()
        plus = self._image(poscar_structure, defect, (1,), 2 / 7, 0.15, 1)
        assert not sm.fit(plus, self._image(poscar_structure, defect, (1,), 5 / 7, 0.15, 1))
        assert sm.fit(plus, self._image(poscar_structure, defect, (1,), 5 / 7, 0.15, -1))

    def test_both_bumped_sides_are_one_path(self, poscar_structure, defect, sym):
        """both_saddle_sides with saddle_shift > 0: the - path is the reversal of the
        + path as a whole, so only + is written (t_max = 1), standing for 4 x 2."""
        red = self._reduce(poscar_structure, defect, sym, signs=(1, -1), shift=0.15)
        assert self._summary(red) == [(1, 8, 1.0, [8] * 8)]
        sm = _tight_matcher()
        for i in range(1, 7):
            minus = self._image(poscar_structure, defect, (1,), i / 7, 0.15, -1)
            plus = self._image(poscar_structure, defect, (1,), 1 - i / 7, 0.15, 1)
            assert sm.fit(plus, minus), i

    def test_both_sides_without_shift_are_one_path(self, poscar_structure, defect, sym):
        """saddle_shift 0: + and - are the same curve (forward), reduced by reversal."""
        red = self._reduce(poscar_structure, defect, sym, signs=(1, -1))
        assert self._summary(red) == [(1, 8, 0.5, [16] * 7 + [8])]

    @pytest.mark.parametrize("family", ["tetrahedral", "octahedral"])
    def test_pocket_family_without_reduction(self, poscar_structure, defect, sym, family):
        """Pocket families: one orbit of the 4 hops, but the pocket point does not make
        the path its own reversal: no reduction."""
        red = self._reduce(poscar_structure, defect, sym, family=family)
        assert self._summary(red) == [(1, 4, 1.0, [4] * 8)]

    def test_mg2_orbits_match_brute_force(self, poscar_structure, sym):
        """Mg:2 (sites 0 and 1): the path classes equal the groups that StructureMatcher
        finds among the images at fraction 0.25 of all assignments (saddle_shift 0);
        both representatives are reduced by a reversal operation."""
        from vacancy_generator.structure_ops import remove_sites_from_structure
        combo = (0, 1)
        defect = remove_sites_from_structure(poscar_structure, combo)
        assignments = self._assignments(poscar_structure, combo)
        assert len(assignments) == 9
        red = self._reduce(poscar_structure, defect, sym, combo=combo, n_images=5,
                           assignments=assignments)
        sm = _tight_matcher()
        images = [self._image(poscar_structure, defect, a, 0.25, combo=combo)
                  for a in assignments]
        groups: list = []
        for i, image in enumerate(images):
            for group in groups:
                if sm.fit(images[group[0] - 1], image):
                    group.append(i + 1)
                    break
            else:
                groups.append([i + 1])
        assert [g[0] for g in groups] == [p.path.path_index for p in red.paths] == [1, 2]
        assert [len(g) for g in groups] == [p.class_size for p in red.paths] == [3, 6]
        assert [p.t_max for p in red.paths] == [0.5, 0.5]
        # independent check of the reversal: image t of path 1 is image 1 - t
        path1 = red.paths[0].path.assignment
        assert sm.fit(self._image(poscar_structure, defect, path1, 0.2, combo=combo),
                      self._image(poscar_structure, defect, path1, 0.8, combo=combo))

    def test_reduce_before_cap(self, poscar_structure, defect, sym):
        """max_assignments caps the inequivalent assignments; the multiplicity still
        counts every enumerated hop."""
        red = self._reduce(poscar_structure, defect, sym, cap=1)
        assert red.kept_assignments == [(1,)]
        assert self._summary(red) == [(1, 4, 0.5, [8] * 7 + [4])]
        from vacancy_generator.structure_ops import remove_sites_from_structure
        combo = (0, 1)
        red = self._reduce(poscar_structure, remove_sites_from_structure(poscar_structure, combo),
                           sym, combo=combo, n_images=5, cap=1)
        assert red.kept_assignments == [(3, 2)] and [p.path.path_index for p in red.paths] == [1]

    @staticmethod
    def _p41_cell():
        """P4_1 cell (tetragonal, so minimum images are exact), 4 equivalent Mg on a
        4_1 helix: sites 2 and 3 are 2.18 Å from site 0, site 1 3.74 Å. The vacancy's
        stabilizer is trivial, so the hops 2 -> 0 and 3 -> 0 are two index orbits; the
        4_1 screw maps hop 3 -> 0 onto 0 -> 2, i.e. reversed onto hop 2 -> 0. No
        operation swaps sites 0 and 2: no reduction within these paths."""
        return Structure.from_spacegroup("P4_1", Lattice.tetragonal(5.0, 6.0), ["Mg", "Se"],
                                         [[0.2, 0.1, 0.0], [0.05, 0.55, 0.05]])

    @staticmethod
    def _p4mm_cell():
        """P4mm cell with Mg on 1a and 1b: the hop endpoints are inequivalent."""
        return Structure(Lattice.tetragonal(4.0, 6.0), ["Mg", "Mg", "Se", "Se"],
                         [[0, 0, 0], [0.5, 0.5, 0.3], [0, 0, 0.6], [0.5, 0.5, 0.85]])

    @pytest.mark.parametrize("cell", ["_p41_cell", "_p4mm_cell"])
    def test_no_reversal_operation_no_reduction(self, cell):
        """Not enough symmetry even with saddle_shift 0: no operation maps the hop onto
        its reverse, so t_max = 1."""
        from vacancy_generator.structure_ops import remove_sites_from_structure
        from vacancy_generator.symmetry import build_parent_symmetry
        structure = getattr(self, cell)()
        sym = build_parent_symmetry(structure, symprec=1e-3, match_tol=1e-4)
        combo = (0,)
        defect = remove_sites_from_structure(structure, combo)
        from vacancy_generator.migration import enumerate_migration_assignments
        assignments = enumerate_migration_assignments(
            structure, combo, max_candidates_per_vacancy=6, cutoff=4.0, max_assignments=None)
        red = self._reduce(structure, defect, sym, combo=combo, assignments=assignments)
        assert red.paths and all(k.t_max == 1.0 and len(k.time_group) == 1
                                 for k in red.paths)
        assert all(k.multiplicity(0.3) == k.class_size for k in red.paths)

    def _p41(self):
        from vacancy_generator.migration import enumerate_migration_assignments
        from vacancy_generator.structure_ops import remove_sites_from_structure
        from vacancy_generator.symmetry import build_parent_symmetry
        structure = self._p41_cell()
        sym = build_parent_symmetry(structure, symprec=1e-3, match_tol=1e-4)
        assignments = enumerate_migration_assignments(
            structure, (0,), max_candidates_per_vacancy=6, cutoff=4.0, max_assignments=None)
        return structure, sym, remove_sites_from_structure(structure, (0,)), assignments

    @pytest.mark.parametrize("cap", [None, 1])
    def test_reversed_index_orbits_merged_before_cap(self, cap):
        """P4_1: the hops 2 -> 0 and 3 -> 0 are two index orbits but one path (the
        reverse of each other); they are merged before max_assignments, so with cap 1
        the kept path still stands for both."""
        structure, sym, defect, assignments = self._p41()
        assert assignments == [(2,), (3,), (1,)]
        red = self._reduce(structure, defect, sym, combo=(0,), assignments=assignments,
                           cap=cap, n_images=4)
        expected = [(1, 2, 1.0, [2] * 4)] + ([] if cap else [(3, 1, 1.0, [1] * 4)])
        assert self._summary(red, 4) == expected
        assert red.paths_removed == 1
        assert red.kept_assignments == ([(2,)] if cap else [(2,), (1,)])

    def test_close_time_group_rejects_shifts(self):
        from vacancy_generator.migration_symmetry import TimeMap, close_time_group
        with pytest.raises(NotImplementedError, match="multi-hop"):
            close_time_group([TimeMap(1, 1 / 3)])

    def test_partial_pair_swap_induces_no_time_map(self):
        """Two vacancies: an operation that swaps vacancy and source of one pair and
        keeps the other induces no map of t and is skipped; one that swaps both pairs
        induces t -> 1 - t (curves that are their own reverse; identity operation)."""
        from pymatgen.core.operations import SymmOp
        from vacancy_generator.migration_symmetry import MigrationPath, path_time_group
        from vacancy_generator.symmetry import ParentSymmetry
        identity = SymmOp.from_rotation_and_translation(np.eye(3), np.zeros(3))
        partial = {0: 2, 2: 0, 1: 1, 3: 3}
        full = {0: 2, 2: 0, 1: 3, 3: 1}
        curves = np.zeros((2, 5, 3))
        lattice = np.eye(3) * 5.0
        path = MigrationPath(1, (2, 3), 1)
        group = path_time_group((0, 1), path, curves,
                                ParentSymmetry((identity,), (partial,)), lattice)
        assert [(g.a, g.b) for g in group] == [(1, 0.0)]
        group = path_time_group((0, 1), path, curves,
                                ParentSymmetry((identity, identity), (partial, full)), lattice)
        assert [(g.a, g.b) for g in group] == [(1, 0.0), (-1, 1.0)]

    @pytest.mark.parametrize("shift, verified", [(0.0, True), (0.15, False)])
    def test_verify_time_group_structure_check(self, poscar_structure, defect, sym,
                                               shift, verified):
        """The hop's reversal operation (found at saddle_shift 0) is confirmed by the
        structure comparison for the straight path and refuted for the bumped one."""
        from vacancy_generator.migration_symmetry import KeptPath
        main_module = importlib.import_module("vacancy_generator.main")
        straight = self._reduce(poscar_structure, defect, sym).paths[0]
        group = straight.time_group
        assert len(group) == 2 and group[1].op is not None
        bumped = KeptPath(straight.path, straight.class_size, group)

        def build(t):
            return self._image(poscar_structure, defect, (1,), t, shift)

        assert main_module._verify_time_group(
            bumped, build, bumped.fractions(8), 0.1) is verified

    # -- structure check (StructureDuplicateFilter) ----------------------------

    def test_stol_conversion(self, defect):
        from vacancy_generator.symmetry import stol_for_tolerance
        length = (defect.volume / len(defect)) ** (1 / 3)
        assert stol_for_tolerance(0.1, defect) == pytest.approx(0.1 / length)
        assert stol_for_tolerance(0.1, defect) == pytest.approx(0.0343, abs=1e-4)

    def test_duplicate_filter(self, poscar_structure, defect):
        from vacancy_generator.symmetry import StructureDuplicateFilter
        f = StructureDuplicateFilter()
        assert f.tolerance_a == 0.1
        f.add(defect, "base")
        first = self._image(poscar_structure, defect, (1,), 2 / 7)
        assert f.find(first) is None
        f.add(first, "img2")
        assert f.find(first.copy()) == "img2"                   # identical
        assert f.find(defect.copy()) == "base"
        assert f.find(self._image(poscar_structure, defect, (3,), 2 / 7)) == "img2"   # other hop
        assert f.find(self._image(poscar_structure, defect, (1,), 5 / 7)) == "img2"   # mirror
        assert f.is_duplicate(self._image(poscar_structure, defect, (5,), 5 / 7))
        assert not f.is_duplicate(self._image(poscar_structure, defect, (1,), 3 / 7))
        assert not f.is_duplicate(self._image(poscar_structure, defect, (1,), 1 / 7))
        assert len(f) == 2

    def test_duplicate_filter_key_required(self, defect):
        from vacancy_generator.symmetry import StructureDuplicateFilter
        f = StructureDuplicateFilter()
        with pytest.raises(ValueError, match="key must not be None"):
            f.add(defect, None)
        f.add(defect, "b")
        assert f.is_duplicate(defect.copy()) and f.find(defect.copy()) == "b"

    def test_hash_shortcut_only_for_tolerances_above_its_precision(self, defect):
        """Two structures 0.005 Å apart (one atom) can share a structure_hash: with a
        0.001 Å tolerance they are not duplicates, with 0.1 Å they are."""
        from vacancy_generator.structure_hash import structure_hash
        from vacancy_generator.symmetry import StructureDuplicateFilter
        for site in range(len(defect)):   # an atom whose shift stays in its hash cell
            moved = defect.copy()
            moved.translate_sites([site], [0.005, 0.0, 0.0], frac_coords=False,
                                  to_unit_cell=False)
            if structure_hash(moved) == structure_hash(defect):
                break
        assert structure_hash(moved) == structure_hash(defect)
        tight, loose = StructureDuplicateFilter(0.001), StructureDuplicateFilter(0.1)
        tight.add(defect, "b")
        loose.add(defect, "b")
        assert not tight.is_duplicate(moved)
        assert loose.is_duplicate(moved)

    def test_duplicate_filter_tolerance(self, poscar_structure, defect):
        """The bumped image 2/7 and its mirror partner 5/7 (same side) differ by
        ~0.06 Å: duplicates with 0.1 Å, not with 0.01 Å."""
        from vacancy_generator.symmetry import StructureDuplicateFilter
        a = self._image(poscar_structure, defect, (1,), 2 / 7, 0.15)
        b = self._image(poscar_structure, defect, (1,), 5 / 7, 0.15)
        loose, tight = StructureDuplicateFilter(0.1), StructureDuplicateFilter(0.01)
        loose.add(a, "a")
        tight.add(a, "a")
        assert loose.is_duplicate(b) and not tight.is_duplicate(b)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="finite and > 0"):
                StructureDuplicateFilter(bad)

    # -- config ----------------------------------------------------------------

    @staticmethod
    def _config(tmp_path, body):
        from vacancy_generator.config import MigrationRunConfig
        path = tmp_path / "a.inp"
        path.write_text(f"[defect]\nrecipe = Mg:1\n[migration]\n{body}")
        return MigrationRunConfig.from_inp_file(str(path))

    @pytest.mark.parametrize("line, expected", [
        ("", False), ("symmetry_reduction = true\n", True),
        ("symmetry_reduction = false   # comment\n", False), ("symmetry_reduction = yes\n", True),
    ])
    def test_config_option(self, tmp_path, line, expected):
        assert self._config(tmp_path, line).symmetry_reduction is expected

    def test_config_option_invalid(self, tmp_path):
        with pytest.raises(ValueError, match=r"symmetry_reduction must be true or false.*'maybe'"):
            self._config(tmp_path, "symmetry_reduction = maybe\n")

    @pytest.mark.parametrize("line, expected", [
        ("", 0.1), ("symmetry_tolerance_A = 0.02\n", 0.02), ("symmetry_tolerance_a = 0.3\n", 0.3),
    ])
    def test_config_tolerance(self, tmp_path, line, expected):
        assert self._config(tmp_path, line).symmetry_tolerance_a == expected

    @pytest.mark.parametrize("value", ["0", "-0.1", "abc", "nan", "inf", "-inf"])
    def test_config_tolerance_invalid(self, tmp_path, value):
        with pytest.raises(ValueError, match="symmetry_tolerance_A must be"):
            self._config(tmp_path, f"symmetry_tolerance_A = {value}\n")

    def test_example_inp_enables_option(self):
        from vacancy_generator.config import MigrationRunConfig
        inp = REPO / "generate_migration_images.inp"
        config = MigrationRunConfig.from_inp_file(str(inp))
        assert config.symmetry_reduction is True and config.symmetry_tolerance_a == 0.1

    # -- runner ----------------------------------------------------------------

    @staticmethod
    def _run(tmp_path, name, option, *, shift=0.15, images=8, seeds=2, cap=5,
             **extra) -> RunResult:
        """Mg:1, direct, hop_cutoff 4.0 (the 4 nearest hops); option None: no
        symmetry_reduction line."""
        return run_migration(tmp_path, name, {
            "target_family": "direct", "hop_cutoff": 4.0, "max_assignments": cap,
            "path_images": images, "saddle_shift": shift, "seeds_per_image": seeds,
            "min_rattle": 0.05, "max_rattle": 0.3, "symmetry_reduction": option, **extra})

    @staticmethod
    def _multiplicities(metadata):
        return {(r["record_type"], r.get("image_index")): r.get("symmetry_multiplicity")
                for r in metadata}

    @pytest.fixture(scope="class")
    def off_run(self, tmp_path_factory):
        return self._run(tmp_path_factory.mktemp("off"), "off", None)

    def test_option_false_is_unchanged(self, tmp_path, off_run):
        folders, summary, metadata, _ = self._run(tmp_path, "false", "false")
        assert folders == off_run[0]
        assert len(folders) == 1 + 4 * 8 * 3
        assert summary["migration_symmetry_reduction"] is False
        assert summary["migration_symmetry_tolerance_A"] is None
        assert summary["migration_path_t_max"] == []
        assert all(r.get("symmetry_multiplicity") is None and r.get("path_t_max") is None
                   and r.get("notes") is None for r in metadata)
        for key in ("migration_symmetry_paths_removed", "migration_paths_reduced",
                    "migration_path_reductions_unverified", "migration_start_images_noted",
                    "migration_end_images_removed", "migration_end_images_kept",
                    "migration_seed_structures_skipped_by_symmetry"):
            assert summary[key] == 0
        assert summary["migration_assignments_kept"] == 4

    _BASE_NOTE = ("also the start image (fraction 0) of migration path(s) direct:1 of "
                  "this combination; no separate folder")

    def test_option_true_straight_hops(self, tmp_path):
        """saddle_shift 0: base + images 1-7 (t = k/14) with 2 seeds each + 2 start
        seeds; the start seeds are byte-identical to the run without the option."""
        folders, summary, metadata, _ = self._run(tmp_path, "on", "true", shift=0.0)
        # The kept path is hop 1 (assignment (1,)), which is path 1 also with cap 1:
        # its start seeds are the same as in the full run without the option.
        off_folders = self._run(tmp_path, "off0", None, shift=0.0, cap=1).folders
        assert len(folders) == 1 + 7 * 3 + 2
        starts = [r["poscar_file"].split("/")[0] for r in metadata
                  if r["record_type"] == "path_start_seed"]
        assert len(starts) == 2 and all(off_folders[n] == folders[n] for n in starts)
        assert summary["migration_symmetry_reduction"] is True
        assert summary["migration_symmetry_tolerance_A"] == 0.1
        assert summary["migration_min_adjacent_image_shift_A"] == pytest.approx(0.343, abs=1e-3)
        assert (summary["migration_symmetry_paths_removed"], summary["migration_paths_reduced"],
                summary["migration_path_reductions_unverified"],
                summary["migration_start_images_noted"],
                summary["migration_end_images_removed"], summary["migration_end_images_kept"],
                summary["migration_assignments_kept"]) == (3, 1, 0, 1, 0, 0, 1)
        assert summary["migration_path_t_max"] == [0.5]
        assert summary["migration_seed_structures_skipped_by_symmetry"] == 2 * 3 * 8
        assert summary["base_structures_written"] + summary["migration_path_images_written"] \
            + summary["migration_seed_structures_written"] == len(folders)
        mult = self._multiplicities(metadata)
        assert mult == {("base", None): None, ("path_saddle", 7): 4,
                        ("path_saddle_seed", 7): 4, ("path_start_seed", 0): 8,
                        **{(kind, i): 8 for i in range(1, 7)
                           for kind in ("path_image", "path_image_seed")}}
        fractions = sorted({r["path_fraction"] for r in metadata if r.get("path_fraction")})
        assert np.allclose(fractions, np.arange(1, 8) / 14)
        assert {r.get("path_t_max") for r in metadata if r["record_type"] != "base"} == {0.5}
        base = next(r for r in metadata if r["record_type"] == "base")
        assert base["notes"] == self._BASE_NOTE
        sub = base["poscar_file"].split("/")[0]
        assert json.loads((tmp_path / "on" / sub / f"{sub}.json").read_text())["notes"] \
            == self._BASE_NOTE

    def test_option_true_bumped_hops(self, tmp_path, off_run):
        """saddle_shift 0.15 (the example): no reduction within the path (one-sided
        bump); one hop with today's bump, byte-identical to the run without the
        option: images 1-6 (multiplicity 4), the end image skipped as the start."""
        folders, summary, metadata, _ = self._run(tmp_path, "on", "true")
        assert all(off_run[0][n] == data for n, data in folders.items())
        assert len(folders) == 1 + 6 * 3 + 2
        assert summary["migration_paths_reduced"] == 0
        assert summary["migration_path_t_max"] == [1.0]
        assert (summary["migration_end_images_removed"],
                summary["migration_end_images_kept"]) == (1, 0)
        assert summary["migration_seed_structures_skipped_by_symmetry"] == 2 * (3 * 8 + 1)
        mult = self._multiplicities(metadata)
        assert mult[("path_start_seed", 0)] == 8          # starts and ends of 4 hops
        assert {mult[(kind, i)] for i in range(1, 7)
                for kind in ("path_image", "path_image_seed")} == {4}

    def test_reduction_not_verified_writes_full_path(self, tmp_path, monkeypatch):
        """If the structure check does not confirm the reduction within the path, the
        whole path is written (t_max = 1)."""
        main_module = importlib.import_module("vacancy_generator.main")
        monkeypatch.setattr(main_module, "_same_sites", lambda a, b, tol: False)
        folders, summary, metadata, _ = self._run(tmp_path, "nv", "true", shift=0.0)
        assert summary["migration_path_reductions_unverified"] == 1
        assert summary["migration_paths_reduced"] == 0
        assert summary["migration_path_t_max"] == [1.0]
        assert len(folders) == 1 + 6 * 3 + 2
        assert {r["symmetry_multiplicity"] for r in metadata
                if r["record_type"].startswith("path_image")} == {4}

    def test_endpoints_written_when_not_verified(self, tmp_path, monkeypatch):
        """If the structure check does not confirm start = base and end = start, both
        are written like any other image (with their seeds), standing for 4 hops."""
        main_module = importlib.import_module("vacancy_generator.main")
        from vacancy_generator.symmetry import StructureDuplicateFilter

        class NeverDuplicate(StructureDuplicateFilter):
            def _find_index(self, structure):
                return None

        monkeypatch.setattr(main_module, "StructureDuplicateFilter", NeverDuplicate)
        folders, summary, metadata, _ = self._run(tmp_path, "nv", "true")
        assert (summary["migration_start_images_noted"], summary["migration_end_images_removed"],
                summary["migration_end_images_kept"]) == (0, 0, 1)
        mult = self._multiplicities(metadata)
        assert mult[("path_start", 0)] == mult[("path_end", 7)] == 4
        assert mult[("path_end_seed", 7)] == mult[("path_start_seed", 0)] == 4
        assert len(folders) == 1 + 8 * 3
        assert all(r.get("notes") is None for r in metadata)

    def test_tolerance_warning(self, tmp_path):
        out = self._run(tmp_path, "warn", "true", seeds=0, images=4,
                        symmetry_tolerance_A=0.9).stdout
        lines = [ln for ln in out.splitlines() if "symmetry_tolerance_A" in ln]
        assert len(lines) == 1 and lines[0].startswith("WARNING: symmetry_tolerance_A = 0.9")
        out = self._run(tmp_path, "nowarn", "true", seeds=0, images=4).stdout
        assert "symmetry_tolerance_A" not in out

    @staticmethod
    def _compare_with_off(tmp_path, name, *, poscar=POSCAR_PATH, recipe="Mg:1",
                          bases=True, seeds=1, hop_cutoff=4.0, **migration):
        """Run with and without the option; return (on, off) after the invariants:
        the POSCARs of unreduced paths (t_max = 1) and of start seeds are
        byte-identical to the run without the option, folder count = summary
        counters, seeds carry their image's multiplicity, each written path's t_max
        is in summary.json."""
        def run(suffix, option):
            return run_migration(
                tmp_path, f"{name}_{suffix}",
                {"hop_cutoff": hop_cutoff, "seeds_per_image": seeds, **migration,
                 "symmetry_reduction": option},
                poscar=poscar, recipe=recipe,
                output={"write_base_structures": str(bases).lower()})

        on, off = run("on", "true"), run("off", None)
        assert on[0]
        for r in on[2]:
            if r["poscar_file"] and (r.get("path_t_max") in (None, 1.0)
                                     or r.get("image_index") == 0):
                sub = r["poscar_file"].split("/")[0]
                assert off[0][sub] == on[0][sub], sub
        summary = on[1]
        assert summary["base_structures_written"] + summary["migration_path_images_written"] \
            + summary["migration_seed_structures_written"] == len(on[0])
        images = {(r["combo_index"], r["migration_target_family"], r["path_index"],
                   r["image_index"]): r["symmetry_multiplicity"]
                  for r in on[2] if r["record_type"].startswith("path_")
                  and r.get("seed_index") is None}
        for r in on[2]:
            key = (r["combo_index"], r.get("migration_target_family"), r.get("path_index"),
                   r.get("image_index"))
            if r.get("seed_index") is not None and r["image_index"] != 0 and key in images:
                assert r["symmetry_multiplicity"] == images[key], key
        paths = {(r["combo_index"], r["migration_target_family"], r["path_index"]):
                 r["path_t_max"] for r in on[2] if r.get("path_index") is not None}
        assert sorted(paths.values()) == sorted(summary["migration_path_t_max"])
        return on, off

    def test_runner_all_families(self, tmp_path):
        """target_family = all, saddle_shift 0: one hop orbit per family; the direct
        path is reduced by its reversal, the pocket paths are not."""
        on, off = self._compare_with_off(
            tmp_path, "all", target_family="all", path_images=4, saddle_shift=0.0)
        assert on[1]["migration_path_families_written"] == 3
        assert on[1]["migration_symmetry_paths_removed"] == 3 * 3
        t_max = {r["migration_target_family"]: r["path_t_max"] for r in on[2]
                 if r.get("path_t_max") is not None}
        assert t_max == {"direct": 0.5, "tetrahedral": 1.0, "octahedral": 1.0}
        # without the option: 3 families x 4 hops x 4 images (+ 1 seed each; a seed
        # or image rejected by the distance filter has no folder). The octahedral
        # path of hop 1 passes 1.32 Å from a Se at t = 2/3: that image is rejected.
        assert off[1]["migration_path_images_written"] \
            + off[1]["migration_path_images_rejected_by_distance_filter"] == 3 * 4 * 4
        assert off[1]["migration_path_images_rejected_by_distance_filter"] == 1

    def test_runner_both_saddle_sides(self, tmp_path):
        """both_saddle_sides, saddle_shift 0.15: the - path is the reversed + path, so
        path 1 alone is written; it stands for 4 hops x 2 sides."""
        on, _ = self._compare_with_off(
            tmp_path, "both", target_family="direct", path_images=4, saddle_shift=0.15,
            both_saddle_sides="true")
        assert {r["path_index"] for r in on[2] if r.get("path_index") is not None} == {1}
        assert {r["symmetry_multiplicity"] for r in on[2]
                if r["record_type"].startswith("path_image")} == {8}
        assert on[1]["migration_symmetry_paths_removed"] == 7

    def test_runner_mg2_multiplicities(self, tmp_path):
        """Mg:2 (2 combinations; classes 3+6 and 4+8; both representatives of each
        reduced by a reversal): 3 images on [0, 0.5]."""
        on, _ = self._compare_with_off(
            tmp_path, "mg2", recipe="Mg:2",
            target_family="direct", path_images=3, saddle_shift=0.0, max_assignments=20)
        assert on[1]["migration_assignments_enumerated"] == 9 + 12
        assert on[1]["migration_path_t_max"] == [0.5] * 4
        by_kind = sorted((r["combo_index"], r["path_index"], r["record_type"],
                          r["symmetry_multiplicity"]) for r in on[2]
                         if r["record_type"] in ("path_start_seed", "path_saddle"))
        assert by_kind == [(1, 1, "path_saddle", 3), (1, 1, "path_start_seed", 6),
                           (1, 2, "path_saddle", 6), (1, 2, "path_start_seed", 12),
                           (2, 1, "path_saddle", 4), (2, 1, "path_start_seed", 8),
                           (2, 2, "path_saddle", 8), (2, 2, "path_start_seed", 16)]

    def test_runner_start_written_once_without_bases(self, tmp_path):
        """write_base_structures = false (no seeds, so unrattled images are written):
        the start image of a combination is written once, for all its paths, with a
        note listing them and the multiplicity of all their starts (and ends)."""
        on, _ = self._compare_with_off(
            tmp_path, "nb", recipe="Mg:2", bases=False, seeds=0,
            target_family="direct", path_images=3, saddle_shift=0.0, max_assignments=20)
        starts = sorted((r["combo_index"], r["path_index"], r["symmetry_multiplicity"],
                         r["notes"]) for r in on[2] if r["record_type"] == "path_start")
        note = ("start image (fraction 0) of migration path(s) direct:1, direct:2 of this "
                "combination (the same structure); written once")
        assert starts == [(1, 1, 6 + 12, note), (2, 1, 8 + 16, note)]
        assert on[1]["base_structures_written"] == 0
        assert on[1]["migration_start_images_noted"] == 2

    def test_runner_cap_below_orbits(self, tmp_path):
        """max_assignments = 1 with 2 classes per Mg:2 combination: only the first is
        written, its multiplicity counts the whole class."""
        on, _ = self._compare_with_off(
            tmp_path, "cap", recipe="Mg:2",
            target_family="direct", path_images=3, saddle_shift=0.0, max_assignments=1)
        assert {r["path_index"] for r in on[2] if r.get("path_index") is not None} == {1}
        assert on[1]["migration_assignments_kept"] == 2
        assert sorted(r["symmetry_multiplicity"] for r in on[2]
                      if r["record_type"] == "path_saddle") == [3, 4]

    def test_runner_inequivalent_endpoints(self, tmp_path):
        """P4mm cell (Mg on 1a and 1b), saddle_shift 0: no reversal operation, so no
        reduction, and the end image (vacancy on the other site) is not the start:
        it is written with its seed. (The hop A -> B at t equals B -> A at 1 - t of
        the other combination: not detected, the checks work per combination.)"""
        poscar = tmp_path / "POSCAR"
        self._p4mm_cell().to(filename=str(poscar), fmt="poscar")
        on, _ = self._compare_with_off(
            tmp_path, "two", poscar=poscar,
            target_family="direct", path_images=4, saddle_shift=0.0)
        summary = on[1]
        assert summary["unique_combinations"] == 2
        assert summary["migration_path_t_max"] == [1.0, 1.0]
        assert (summary["migration_end_images_removed"],
                summary["migration_end_images_kept"]) == (0, 2)
        # 2 bases; per combination images 1-3 with a seed each and the start seed
        assert len(on[0]) == 2 + 2 * (3 * 2 + 1)

    def test_runner_equivalent_endpoints_without_reversal(self, tmp_path):
        """P4_1 cell, hop_cutoff 3.0 (hops 2 -> 0 and 3 -> 0), saddle_shift 0: the
        endpoints are equivalent (end skipped as the start) but no operation reverses
        a hop onto itself: no reduction within the path. The two hops are one path
        (reverse of each other), so one path is kept, standing for 2; its start seeds
        stand for the starts and ends of both (2 + 2)."""
        poscar = tmp_path / "POSCAR"
        self._p41_cell().to(filename=str(poscar), fmt="poscar")
        on, _ = self._compare_with_off(
            tmp_path, "p41", poscar=poscar, hop_cutoff=3.0,
            target_family="direct", path_images=4, saddle_shift=0.0)
        summary = on[1]
        assert summary["migration_paths_reduced"] == 0
        assert summary["migration_path_t_max"] == [1.0]
        assert summary["migration_symmetry_paths_removed"] == 1
        assert (summary["migration_end_images_removed"],
                summary["migration_end_images_kept"]) == (1, 0)
        assert {r["path_index"] for r in on[2] if r.get("path_index") is not None} == {1}
        assert {r["symmetry_multiplicity"] for r in on[2]
                if r["record_type"] == "path_start_seed"} == {4}
        assert {r["symmetry_multiplicity"] for r in on[2]
                if r["record_type"] in ("path_image", "path_image_seed")} == {2}

    def test_runner_cap_counts_reversed_orbits_once(self, tmp_path):
        """P4_1 cell, hop_cutoff 4.0 (3 hops; 2 -> 0 and 3 -> 0 one path), cap 1: the
        kept path stands for both hops."""
        poscar = tmp_path / "POSCAR"
        self._p41_cell().to(filename=str(poscar), fmt="poscar")
        on, _ = self._compare_with_off(
            tmp_path, "p41cap", poscar=poscar,
            target_family="direct", path_images=4, saddle_shift=0.0, max_assignments=1)
        assert on[1]["migration_assignments_enumerated"] == 3
        assert on[1]["migration_assignments_kept"] == 1
        assert on[1]["migration_symmetry_paths_removed"] == 1
        assert {r["symmetry_multiplicity"] for r in on[2]
                if r["record_type"] == "path_image"} == {2}

    def test_example_counts(self, tmp_path):
        """The example settings (path_images 8, seeds 8, saddle_shift 0.15; one-sided
        bump, no reduction): 1 + 6 x 9 + 8 = 63. (saddle_shift 0, reduced to [0, 0.5]:
        1 + 7 x (1 + seeds) + seeds, test_option_true_straight_hops.)"""
        assert len(self._run(tmp_path, "ex", "true", seeds=8).folders) == 63


class TestPathImageDistanceFilter:
    """Unrattled structures go through the min-distance filter (bug 3): a failing
    path image or base structure is not written (rejected record, one warning), its
    rattled copies are skipped, the rest stays. saddle_shift 1.5 Å pushes image 2 of
    hop 1 (t = 2/7) of the example to 1.381 Å from a Se (allowed 1.458 Å); every
    other image passes. distance_scale 0.5 lowers the allowed distance to 1.325 Å, so
    the same run rejects nothing. distance_floor 2.6 Å rejects the vacancy structure
    itself (closest contact 2.555 Å)."""

    @staticmethod
    def _run(tmp_path, name, option, *, shift=1.5, seeds=2, cap=1, images=8,
             bases=True, **extra) -> RunResult:
        return run_migration(tmp_path, name, {
            "target_family": "direct", "hop_cutoff": 4.0, "max_assignments": cap,
            "path_images": images, "saddle_shift": shift, "seeds_per_image": seeds,
            "symmetry_reduction": option, **extra},
            output={"write_base_structures": str(bases).lower()})

    @staticmethod
    def _warnings(out):
        return [ln for ln in out.splitlines() if ln.startswith("WARNING: path image")
                or ln.startswith("WARNING: base structure")]

    @staticmethod
    def _check_image2_rejected(folders, summary, metadata, out, seeds):
        warnings = TestPathImageDistanceFilter._warnings(out)
        assert len(warnings) == 1
        assert "pimg002" in warnings[0] and "the DFT calculation may crash" in warnings[0]
        assert "(Mg)" in warnings[0] and "1.381" in warnings[0]
        assert "(0-based atom indices)" in warnings[0]
        rejected = [r for r in metadata if r["record_type"].startswith("rejected_path")]
        assert len(rejected) == 1
        record = rejected[0]
        assert record["record_type"] == "rejected_path_image" and record["image_index"] == 2
        assert record["poscar_file"] == "" and record["distance_filter_passed"] is False
        reason = json.loads(record["distance_filter_reason"])
        assert reason["distance"] == pytest.approx(1.381, abs=1e-3)
        assert reason["distance"] < reason["minimum_allowed"]
        assert not any("pimg002" in name for name in folders)
        assert not any(r.get("image_index") == 2 and r.get("seed_index") is not None
                       for r in metadata)
        assert summary["migration_path_images_rejected_by_distance_filter"] == 1
        assert summary["migration_seed_structures_skipped_by_distance_filter"] == seeds
        assert summary["base_structures_written"] + summary["migration_path_images_written"] \
            + summary["migration_seed_structures_written"] == len(folders)

    @pytest.mark.parametrize("option", ["false", "true"])
    def test_rejected_image_rest_byte_identical(self, tmp_path, option):
        """The run with the rejected image 2 equals the run that rejects nothing
        (distance_scale 0.5) minus image 2 and its seeds, byte for byte; the latter
        records image 2 as passed."""
        folders, summary, metadata, out = self._run(tmp_path, "rej", option)
        self._check_image2_rejected(folders, summary, metadata, out, 2)
        ok_folders, ok_summary, ok_metadata, ok_out = self._run(
            tmp_path, "ok", option, distance_scale=0.5)
        assert ok_summary["migration_path_images_rejected_by_distance_filter"] == 0
        assert not self._warnings(ok_out)
        assert all(ok_folders[name] == data for name, data in folders.items())
        missing = set(ok_folders) - set(folders)
        assert missing and all("pimg002" in name for name in missing)
        image2 = next(r for r in ok_metadata
                      if r["record_type"] == "path_image" and r["image_index"] == 2)
        assert image2["distance_filter_passed"] is True
        assert image2["distance_filter_reason"] == ""
        expected = 1 + 7 * 3 if option == "false" else 1 + 5 * 3 + 2
        assert len(folders) == expected
        if option == "true":
            rejected = next(r for r in metadata if r["record_type"] == "rejected_path_image")
            assert rejected["symmetry_multiplicity"] is None

    def test_without_bases_wording(self, tmp_path):
        """write_base_structures = false with seeds (unrattled images are not written
        anyway): the warning says the image is rejected and its copies skipped."""
        folders, summary, metadata, out = self._run(tmp_path, "nb", "false", bases=False)
        warnings = self._warnings(out)
        assert len(warnings) == 1
        assert "pimg002 rejected (" in warnings[0]
        assert "too close, the DFT calculation may crash); its 2 rattled copies are skipped" \
            in warnings[0]
        assert summary["migration_path_images_rejected_by_distance_filter"] == 1
        assert summary["migration_seed_structures_skipped_by_distance_filter"] == 2
        assert any(r["record_type"] == "rejected_path_image" for r in metadata)
        assert not any("pimg002" in name for name in folders)

    def test_rejected_base_and_start(self, tmp_path):
        """distance_floor 2.6 Å: the vacancy structure fails. The base is a rejected
        record (one warning), the start images of the 4 paths are rejected without
        further warnings and their seeds skipped; nothing is noted on the base."""
        folders, summary, metadata, out = self._run(
            tmp_path, "base", "false", shift=0.0, seeds=1, cap=5, images=3,
            distance_floor=2.6)
        base_warnings = [w for w in self._warnings(out) if "base structure" in w]
        start_warnings = [w for w in self._warnings(out) if "pimg000" in w]
        assert len(base_warnings) == 1 and not start_warnings
        assert "Mg1_base0001 not written" in base_warnings[0]
        assert summary["base_structures_written"] == 0
        assert summary["base_structures_rejected_by_distance_filter"] == 1
        base = [r for r in metadata if r["record_type"].endswith("base")]
        assert [r["record_type"] for r in base] == ["rejected_base"]
        assert base[0]["poscar_file"] == "" and base[0]["distance_filter_passed"] is False
        assert json.loads(base[0]["distance_filter_reason"])["distance"] < 2.6
        starts = [r for r in metadata if r.get("image_index") == 0]
        assert len(starts) == 4 and {r["record_type"] for r in starts} == {"rejected_path_start"}
        assert not any("pimg000" in name for name in folders)
        assert all(r.get("notes") is None for r in metadata)

    def test_rejected_start_without_bases_warned_once(self, tmp_path):
        """write_base_structures = false: the start geometry of the combination fails;
        one warning, although each of the 4 paths has a start image."""
        folders, summary, metadata, out = self._run(
            tmp_path, "start", "false", shift=0.0, seeds=1, images=3, bases=False, cap=5,
            distance_floor=2.6)
        start_warnings = [w for w in self._warnings(out) if "pimg000" in w]
        assert len(start_warnings) == 1
        assert "rejected (" in start_warnings[0]
        starts = [r for r in metadata if r.get("image_index") == 0]
        assert len(starts) == 4 and {r["record_type"] for r in starts} == {"rejected_path_start"}
        assert not any(r["record_type"] == "path_start_seed" for r in metadata)

    def test_interactive_seeded_mode_rejects_base(self, poscar_structure, tmp_path):
        """Non-migration modes use the same base check: a rejected base has no folder
        and its rattled copies are skipped."""
        out = _io.StringIO()
        with contextlib.redirect_stdout(out):
            records, summary = write_structures(
                poscar_structure, tmp_path, (0,), seeds_per_base=3, max_rattle=0.1,
                distance_floor=2.6)
        assert [r.record_type for r in records] == ["rejected_base"]
        assert records[0].distance_filter_passed is False
        assert summary["base_structures_written"] == 0
        assert summary["base_structures_rejected_by_distance_filter"] == 1
        assert summary["seed_structures_skipped_by_distance_filter"] == 3
        assert not list(tmp_path.iterdir())
        assert "WARNING: base structure Mg1_base0001 not written" in out.getvalue()

    def test_example_images_all_pass(self, tmp_path):
        folders, summary, _, out = self._run(tmp_path, "ex", "false", shift=0.15,
                                             seeds=0, cap=5)
        assert summary["migration_path_images_rejected_by_distance_filter"] == 0
        assert summary["migration_seed_structures_skipped_by_distance_filter"] == 0
        assert summary["base_structures_rejected_by_distance_filter"] == 0
        assert not self._warnings(out)
        assert len(folders) == 1 + 4 * 8


# ---------------------------------------------------------------------------
# Shared helpers of the simplification pass (behaviour unchanged)
# ---------------------------------------------------------------------------

class TestSharedHelpers:
    def test_enumerate_paths_numbering(self):
        from vacancy_generator.migration_symmetry import MigrationPath, enumerate_paths
        paths = enumerate_paths([(3,), (5,)], [1, -1])
        assert paths == [MigrationPath(1, (3,), 1), MigrationPath(2, (3,), -1),
                         MigrationPath(3, (5,), 1), MigrationPath(4, (5,), -1)]
        assert enumerate_paths([], [1]) == []

    def test_kept_path_fractions(self):
        from vacancy_generator.migration_symmetry import (
            KeptPath, MigrationPath, TimeMap, close_time_group)
        path = MigrationPath(1, (3,), 1)
        np.testing.assert_array_equal(KeptPath(path, 1).fractions(5),
                                      np.linspace(0.0, 1.0, 5))
        halved = KeptPath(path, 4, tuple(close_time_group([TimeMap(-1, 1.0)])))
        assert halved.t_max == 0.5
        np.testing.assert_array_equal(halved.fractions(3), [0.0, 0.25, 0.5])
        assert halved.multiplicity(0.0) == 8 and halved.multiplicity(0.5) == 4

    def test_minimum_image_distance_is_vector_norm(self):
        from vacancy_generator.structure_utils import (
            minimum_image_cartesian_distance, minimum_image_cartesian_vector)
        rng = np.random.default_rng(0)
        for _ in range(200):
            lattice = rng.normal(size=(3, 3)) * 5
            a, b = rng.uniform(-1, 2, 3), rng.uniform(-1, 2, 3)
            assert minimum_image_cartesian_distance(lattice, a, b) == float(
                np.linalg.norm(minimum_image_cartesian_vector(lattice, a, b)))

    def test_classify_vacancy_topology_mixed(self):
        from vacancy_generator.structure_ops import classify_vacancy_topology
        lattice = Lattice.cubic(20.0)
        coords = [[0, 0, 0], [0.1, 0, 0], [0.5, 0.5, 0.5], [0.95, 0, 0]]
        structure = Structure(lattice, ["Fe"] * 4, coords)
        # 0-1 and 0-3 are 2 Å / 1 Å apart: with factor 1.15 only 0-3 joins
        assert classify_vacancy_topology(structure, (0, 2, 3)) == "cluster_2+1"
        assert classify_vacancy_topology(structure, (0, 1, 3), 2.5) == "cluster_3"

    def test_image_spec_record_type_from_fraction(self):
        from vacancy_generator.main import _ImageSpec
        types = [_ImageSpec(1, (0,), "direct", 1, i, f, (1,), 1, []).record_type
                 for i, f in enumerate((0.0, 0.25, 0.5, 1.0))]
        assert types == ["path_start", "path_image", "path_saddle", "path_end"]

    def test_build_base_combos_modes(self, poscar_structure, monkeypatch):
        main_mod = importlib.import_module("vacancy_generator.main")
        raw = [(0,), (1,)]
        unique = [(0,)]
        args = (raw, unique, None, poscar_structure, {"Mg": 1}, (1, 1, 1), 1e-3, 1e-4)
        hashes, canon = {}, {}
        assert main_mod._build_base_combos(*args, "unique", hashes, canon) == unique
        assert hashes == {}
        assert main_mod._build_base_combos(*args, "raw", hashes, canon) == raw
        assert set(hashes) == set(raw) and hashes[(0,)] == hashes[(1,)]
        monkeypatch.setattr(main_mod, "ask_choice", lambda *a, **k: "unique")
        assert main_mod._build_base_combos(*args, "mlip", {}, {}) == unique

    def test_write_run_outputs(self, tmp_path):
        from vacancy_generator.records import BaseRecord
        from vacancy_generator.reporting import empty_soap_stats, write_run_outputs
        record = BaseRecord(
            record_type="base", defect_class="Mg1", combo_index=1, canonical_hash="h",
            poscar_file="a/POSCAR", extxyz_file="", removed_indices=[0],
            canonical_removed_indices=[0], removed_species=["Mg"],
            removed_frac_coords=[[0, 0, 0]], vacancy_topology="single",
            n_removed_total=1, supercell_scaling=[1, 1, 1],
            distance_filter_passed=True, distance_filter_reason="")
        paths = write_run_outputs([record], {"mode": "raw"}, str(tmp_path))
        assert sorted(os.listdir(tmp_path)) == [
            "metadata.csv", "metadata.json", "report.json", "summary.json"]
        report = json.loads(pathlib.Path(paths["report.json"]).read_text())
        assert report["written_records"] == 1 and "soap_distance_pairs" not in report
        write_run_outputs([record], {"mode": "mlip"}, str(tmp_path),
                          extra_report=empty_soap_stats(),
                          soap_rows=[{"index_i": 0, "index_j": 1}])
        report = json.loads(pathlib.Path(paths["report.json"]).read_text())
        assert report["soap_distance_pairs"] == 0
        assert (tmp_path / "soap_distances.csv").read_text().startswith("index_i,index_j")

    def test_defect_local_soap_vectors_with_stub(self, poscar_structure, monkeypatch):
        # DScribe is optional: a stub descriptor checks the shared loop
        from vacancy_generator import diversity
        from vacancy_generator._compat import ASE_ADAPTOR_AVAILABLE
        if not ASE_ADAPTOR_AVAILABLE:
            pytest.skip("needs ASE")

        class StubSoap:
            def create(self, atoms, centers):
                return np.array([[len(atoms), c[0] + 1.0] for c in centers])

        monkeypatch.setattr(diversity, "build_soap_descriptor", lambda *a, **k: StubSoap())
        from vacancy_generator.structure_ops import remove_sites_from_structure
        combos = [(0,), (1, 2)]
        defects = [remove_sites_from_structure(poscar_structure, c) for c in combos]
        vectors = diversity.defect_local_soap_vectors(
            defects, poscar_structure, combos, ["Mg"], r_cut=5.0, n_max=2, l_max=1,
            sigma=0.5)
        expected = [diversity.defect_local_soap_vector(d, poscar_structure, c, StubSoap())
                    for d, c in zip(defects, combos)]
        assert len(vectors) == 2
        for v, e in zip(vectors, expected):
            np.testing.assert_array_equal(v, e)
