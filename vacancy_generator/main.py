"""Interactive vacancy-generation workflow — orchestration and CLI entry point."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.random import SeedSequence
from pymatgen.core import Structure

from ._compat import ASE_ADAPTOR_AVAILABLE, ASE_IO_AVAILABLE, DSCRIBE_AVAILABLE
from .config import DEFAULT_SAMPLING_SEED, DEFAULT_SYMMETRY_TOLERANCE_A
from .diversity import (
    cap_items_randomly,
    select_diverse_structures_by_soap,
)
from .input_helpers import ask_choice, ask_float, ask_int, ask_string, ask_yes_no
from .io import (
    build_base_record,
    build_migration_record,
    build_migration_seed_record,
    build_seed_record,
    ensure_directory,
    maybe_write_extxyz,
    migration_filename,
    save_json,
    structure_filename,
    write_poscar,
)
from .migration import (
    build_migration_image,
    enumerate_migration_assignments,
    estimate_interstitial_target_point,
    expand_migration_target_families,
)
from .migration_symmetry import (
    KeptPath,
    MigrationPath,
    ReducedPaths,
    enumerate_paths,
    reduce_migration_paths,
)
from .records import ComboContext, MetadataRecord
from .recipe import (
    ask_removal_recipe,
    defect_class_label,
    generate_raw_removal_combinations,
)
from .reporting import (
    build_soap_distance_report,
    describe_output_summary,
    empty_soap_stats,
    write_run_outputs,
)
from .structure_ops import (
    classify_vacancy_topology,
    make_rattled_copy_near_vacancies,
    remove_sites_from_structure,
    structure_passes_min_distance_filter,
)
from .structure_utils import (
    get_species_counts,
    maybe_build_supercell,
    print_equivalent_site_groups,
    print_space_group_info,
    print_species_counts,
)
from .symmetry import (
    ParentSymmetry,
    StructureDuplicateFilter,
    build_parent_symmetry,
    build_parent_symmetry_maps,
    canonicalize_combo,
    keep_only_unique_combinations_by_hash,
    make_combo_hash,
)


# ---------------------------------------------------------------------------
# Internal orchestration helpers
# ---------------------------------------------------------------------------

# Key of the base (start) structure in the structure checks of _write_migration_paths.
_BASE_KEY = ("base",)
# summary.json counters of the migration symmetry reduction (0 without it).
_SYMMETRY_SUMMARY_COUNTERS = (
    "migration_symmetry_paths_removed",
    "migration_paths_reduced",
    "migration_path_reductions_unverified",
    "migration_start_images_noted",
    "migration_end_images_removed",
    "migration_end_images_kept",
    "migration_seed_structures_skipped_by_symmetry",
    "migration_assignments_kept",
)
# summary.json counters of the min-distance filter on unrattled path images.
_DISTANCE_FILTER_COUNTERS = (
    "migration_path_images_rejected_by_distance_filter",
    "migration_seed_structures_skipped_by_distance_filter",
)


def _write_structure_to_subfolder(
    structure: Structure,
    sub_folder: str,
    output_dir: str,
    write_extxyz: bool,
    extxyz_filename: str,
) -> Tuple[str, str, Optional[str]]:
    """Write POSCAR (and optionally extxyz) for one structure into its own subfolder.

    Returns (structure_dir, poscar_name, extxyz_name) where the name fields are
    paths relative to output_dir, suitable for storing in metadata records.
    """
    structure_dir = os.path.join(output_dir, sub_folder)
    ensure_directory(structure_dir)

    poscar_path = os.path.join(structure_dir, "POSCAR")
    write_poscar(structure, poscar_path)
    poscar_name = f"{sub_folder}/POSCAR"

    extxyz_name = None
    if write_extxyz:
        extxyz_path = os.path.join(structure_dir, extxyz_filename)
        if maybe_write_extxyz(structure, extxyz_path):
            extxyz_name = f"{sub_folder}/{extxyz_filename}"

    return structure_dir, poscar_name, extxyz_name


def _write_record(
    structure: Structure,
    sub_folder: str,
    extxyz_filename: str,
    output_dir: str,
    write_extxyz: bool,
    records: List[MetadataRecord],
    make_record: Callable[[str, Optional[str]], MetadataRecord],
) -> Tuple[MetadataRecord, str]:
    """Write one structure into its subfolder, build its record with
    ``make_record(poscar_name, extxyz_name)``, append it to ``records`` and save it as
    the folder's sidecar ``<sub_folder>.json``. Returns (record, sidecar path)."""
    structure_dir, poscar_name, extxyz_name = _write_structure_to_subfolder(
        structure, sub_folder, output_dir, write_extxyz, extxyz_filename
    )
    record = make_record(poscar_name, extxyz_name)
    records.append(record)
    sidecar = os.path.join(structure_dir, f"{sub_folder}.json")
    save_json(record, sidecar)
    return record, sidecar


def _structure_names(base_name: str, class_label: str, combo_index: int,
                     seed_index: Optional[int]) -> Tuple[str, str]:
    """(subfolder name, extxyz file name) of a base structure or one of its seeds."""
    return (structure_filename(base_name, class_label, combo_index, seed_index, "",
                               include_base_name=False),
            structure_filename(base_name, class_label, combo_index, seed_index, ".extxyz"))


def _write_base_structure(ctx: ComboContext, structure: Structure, base_name: str,
                          output_dir: str, write_extxyz: bool,
                          records: List[MetadataRecord]) -> Tuple[MetadataRecord, str]:
    """Write the (unrattled) base structure of a combination; (record, sidecar path)."""
    sub_folder, extxyz_filename = _structure_names(base_name, ctx.class_label,
                                                   ctx.combo_index, None)
    return _write_record(structure, sub_folder, extxyz_filename, output_dir, write_extxyz,
                         records, lambda poscar, extxyz: build_base_record(ctx, poscar, extxyz))


def _make_combo_context(
    working_structure: Structure,
    combo_index: int,
    combo: Tuple[int, ...],
    *,
    class_label: str,
    combo_to_hash: Dict[Tuple[int, ...], str],
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]],
    scaling: Tuple[int, int, int],
    sampling_seed: int,
) -> ComboContext:
    """The per-combination values shared by every record of one combination."""
    return ComboContext(
        class_label=class_label,
        combo_index=combo_index,
        combo=combo,
        canonical_combo=combo_to_canonical.get(combo, combo),
        combo_hash=combo_to_hash.get(combo, ""),
        removed_species=[working_structure[i].specie.symbol for i in combo],
        removed_frac_coords=[
            np.round(working_structure[i].frac_coords, 8).tolist() for i in combo
        ],
        vacancy_topology=classify_vacancy_topology(working_structure, combo),
        scaling=scaling,
        sampling_seed=sampling_seed,
    )


def _fill_raw_combo_maps(
    combos: List[Tuple[int, ...]],
    structure: Structure,
    recipe: Dict[str, int],
    scaling: Tuple[int, int, int],
    symprec: float,
    match_tol: float,
    symmetry_maps: Optional[List[Dict[int, int]]],
    combo_to_hash: Dict[Tuple[int, ...], str],
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]],
) -> List[Dict[int, int]]:
    """Populate hash and canonical-combo look-up tables for a list of combos."""
    if symmetry_maps is None:
        symmetry_maps = build_parent_symmetry_maps(structure, symprec, match_tol)
    for combo in combos:
        canonical = canonicalize_combo(combo, symmetry_maps)
        combo_to_hash[combo] = make_combo_hash(structure, recipe, canonical, scaling)
        combo_to_canonical[combo] = canonical
    return symmetry_maps


def _build_base_combos(
    raw_combos: List[Tuple[int, ...]],
    unique_combos: List[Tuple[int, ...]],
    symmetry_maps: Optional[List[Dict[int, int]]],
    working_structure: Structure,
    recipe: Dict[str, int],
    scaling: Tuple[int, int, int],
    symprec: float,
    match_tol: float,
    mode: str,
    combo_to_hash: Dict[Tuple[int, ...], str],
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]],
) -> List[Tuple[int, ...]]:
    """Select the base set of combinations depending on the chosen mode (mlip asks)."""
    use_raw = mode == "raw"
    if mode not in {"raw", "unique", "seeded", "migration"}:
        use_raw = ask_choice(
            "For mlip mode, use raw or unique base defects",
            choices=["raw", "unique"],
            default="unique",
        ) == "raw"
    if not use_raw:
        return list(unique_combos)

    base_combos = list(raw_combos)
    _fill_raw_combo_maps(
        base_combos, working_structure, recipe, scaling, symprec, match_tol,
        symmetry_maps, combo_to_hash, combo_to_canonical,
    )
    return base_combos


def _apply_diversity_pruning(
    base_combos: List[Tuple[int, ...]],
    working_structure: Structure,
    mode: str,
    python_rng: random.Random,
) -> Tuple[List[Tuple[int, ...]], Optional[int], str, bool, dict]:
    """Optionally cap and/or SOAP-prune the base combo list."""
    soap_config: dict = {
        "r_cut": 5.0,
        "n_max": 8,
        "l_max": 6,
        "sigma": 0.5,
    }

    apply_cap = ask_yes_no(
        "Apply a balancing cap to the number of base defect structures?", default=True
    )
    if not apply_cap:
        return base_combos, None, "none", False, soap_config

    max_per_class = ask_int(
        "Maximum number of base defect structures for this defect class",
        50,
        min_value=1,
    )

    if len(base_combos) <= max_per_class:
        return base_combos, max_per_class, "cap_not_needed", False, soap_config

    use_soap_pruning = False
    if DSCRIBE_AVAILABLE and ASE_ADAPTOR_AVAILABLE:
        use_soap_pruning = ask_yes_no(
            "Use defect-local SOAP to keep a diverse subset of generated unrelaxed "
            "base defects instead of random down-selection?",
            default=(mode == "mlip"),
        )
    else:
        print("SOAP pruning is unavailable because DScribe and/or ASE support is missing.")

    if use_soap_pruning:
        soap_config["r_cut"] = ask_float("Defect-local SOAP cutoff r_cut in Å", 5.0)
        soap_config["n_max"] = ask_int("SOAP n_max", 8, min_value=1)
        soap_config["l_max"] = ask_int("SOAP l_max", 6, min_value=0)
        soap_config["sigma"] = ask_float("SOAP Gaussian width sigma in Å", 0.5)

        print("Computing defect-local SOAP descriptors for diversity pruning…")
        candidate_structures = [
            remove_sites_from_structure(working_structure, combo)
            for combo in base_combos
        ]
        all_species = sorted(get_species_counts(working_structure).keys())
        selected_indices = select_diverse_structures_by_soap(
            candidate_structures,
            parent_structure=working_structure,
            removed_combos=base_combos,
            max_count=max_per_class,
            species=all_species,
            r_cut=soap_config["r_cut"],
            n_max=soap_config["n_max"],
            l_max=soap_config["l_max"],
            sigma=soap_config["sigma"],
        )
        uncapped_count = len(base_combos)
        base_combos = [base_combos[i] for i in selected_indices]
        print(f"SOAP-pruned base defects: {uncapped_count} -> {len(base_combos)}")
        return base_combos, max_per_class, "defect_local_soap_diversity", True, soap_config

    uncapped_count = len(base_combos)
    # len(base_combos) > max_per_class here, so the cap always removes some
    base_combos = cap_items_randomly(base_combos, max_per_class, python_rng)
    print(f"Randomly capped base defects: {uncapped_count} -> {len(base_combos)}")
    return base_combos, max_per_class, "random_cap", False, soap_config


def _distance_warning(what: str, name: str, reason: dict, written_otherwise: bool,
                      n_seeds: int) -> None:
    """One warning line for an unrattled structure rejected by the min-distance filter."""
    i, j = reason["pair"]
    atoms = (f"atoms {i} ({reason['species'][0]}) and {j} ({reason['species'][1]}) "
             f"(0-based atom indices) are {reason['distance']:.3f} Å apart, allowed "
             f"{reason['minimum_allowed']:.3f} Å")
    if written_otherwise:
        print(f"\nWARNING: {what} {name} not written: {atoms}; the DFT calculation may "
              f"crash. Its {n_seeds} rattled copies are skipped too.")
    else:
        print(f"\nWARNING: {what} {name} rejected ({atoms}: too close, the DFT "
              f"calculation may crash); its {n_seeds} rattled copies are skipped.")


def _check_base_structure(ctx: ComboContext, structure: Structure, sub_folder: str, *,
                          distance_scale: float, distance_floor: float, n_seeds: int,
                          summary: dict, records: List[MetadataRecord]) -> Optional[dict]:
    """Min-distance filter of a base structure that is to be written; None if it
    passes, else the reason (warning printed, ``rejected_base`` record kept)."""
    passed, reason = structure_passes_min_distance_filter(
        structure, radius_scale=distance_scale, absolute_floor=distance_floor)
    if passed:
        return None
    _distance_warning("base structure", sub_folder, reason, True, n_seeds)
    records.append(build_base_record(ctx, "", None, passed=False, reason=reason))
    summary["base_structures_rejected_by_distance_filter"] += 1
    return reason


def _write_structures(
    base_combos: List[Tuple[int, ...]],
    working_structure: Structure,
    combo_to_hash: Dict[Tuple[int, ...], str],
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]],
    class_label: str,
    base_name: str,
    output_dir: str,
    scaling: Tuple[int, int, int],
    mode: str,
    write_base_structures: bool,
    write_extxyz: bool,
    seeds_per_base: int,
    perturb_radius: float,
    min_rattle: float,
    max_rattle: float,
    distance_scale: float,
    distance_floor: float,
    sampling_seed: int,
    summary: dict,
    rattle_all: bool = True,
) -> List[MetadataRecord]:
    """Write all POSCAR (and optionally extxyz) files and collect metadata."""
    metadata_records: List[MetadataRecord] = []
    n_total = len(base_combos)
    summary.setdefault("base_structures_rejected_by_distance_filter", 0)
    summary.setdefault("seed_structures_skipped_by_distance_filter", 0)

    ss = SeedSequence(sampling_seed)
    combo_sequences = ss.spawn(n_total)

    for combo_index, combo in enumerate(base_combos, start=1):
        print(f"  Writing structure {combo_index}/{n_total} …", end="\r", flush=True)

        defect_structure = remove_sites_from_structure(working_structure, combo)
        ctx = _make_combo_context(
            working_structure, combo_index, combo, class_label=class_label,
            combo_to_hash=combo_to_hash, combo_to_canonical=combo_to_canonical,
            scaling=scaling, sampling_seed=sampling_seed,
        )

        n_seeds = seeds_per_base if mode in {"seeded", "mlip"} else 0
        base_rejected = False
        if write_base_structures:
            sub_folder, _ = _structure_names(base_name, class_label, combo_index, None)
            base_rejected = _check_base_structure(
                ctx, defect_structure, sub_folder, distance_scale=distance_scale,
                distance_floor=distance_floor, n_seeds=n_seeds, summary=summary,
                records=metadata_records) is not None
        if base_rejected:
            # its rattled copies start from the same too-close geometry
            summary["seed_structures_skipped_by_distance_filter"] += n_seeds
            continue
        if write_base_structures:
            _write_base_structure(ctx, defect_structure, base_name, output_dir,
                                  write_extxyz, metadata_records)
            summary["base_structures_written"] += 1

        if mode in {"seeded", "mlip"} and seeds_per_base > 0:
            amplitudes = np.linspace(min_rattle, max_rattle, seeds_per_base)
            seed_sequences = combo_sequences[combo_index - 1].spawn(seeds_per_base)

            for seed_offset, (amplitude, seed_seq) in enumerate(
                zip(amplitudes, seed_sequences), start=1
            ):
                np_rng = np.random.default_rng(seed_seq)

                rattled_structure, perturbed_indices = make_rattled_copy_near_vacancies(
                    defect_structure,
                    working_structure,
                    combo,
                    perturb_radius,
                    float(amplitude),
                    np_rng,
                    rattle_all=rattle_all,
                )

                passed, reason = structure_passes_min_distance_filter(
                    rattled_structure,
                    radius_scale=distance_scale,
                    absolute_floor=distance_floor,
                )

                if not passed:
                    summary["seed_structures_rejected_by_distance_filter"] += 1
                    metadata_records.append(
                        build_seed_record(
                            ctx, seed_offset, perturb_radius, amplitude,
                            perturbed_indices, False, reason, "", None,
                        )
                    )
                    continue

                sub_folder, extxyz_filename = _structure_names(
                    base_name, class_label, combo_index, seed_offset)
                _write_record(
                    rattled_structure, sub_folder, extxyz_filename, output_dir,
                    write_extxyz, metadata_records,
                    # called at once by _write_record, so the loop variables are current
                    lambda poscar, extxyz: build_seed_record(
                        ctx, seed_offset, perturb_radius, amplitude,
                        perturbed_indices, True, None, poscar, extxyz,
                    ),
                )
                summary["seed_structures_written"] += 1

    print(" " * 60, end="\r")
    return metadata_records


def _record_type(fraction: float) -> str:
    if fraction < 1e-12:
        return "path_start"
    if fraction > 1.0 - 1e-12:
        return "path_end"
    if abs(fraction - 0.5) < 1e-9:
        return "path_saddle"
    return "path_image"


@dataclass(frozen=True)
class _ImageSpec:
    """Identity of one migration-path image (names, record fields, rattling seed)."""

    combo_index: int
    combo: Tuple[int, ...]
    target_family: str
    path_index: int
    image_index: int
    fraction: float
    assignment: Tuple[int, ...]
    saddle_sign: int
    target_points: List[np.ndarray]
    path_t_max: Optional[float] = None

    @property
    def record_type(self) -> str:
        return _record_type(self.fraction)


@dataclass
class _MigrationWriter:
    """Writes migration images and their rattled copies (folders, sidecars, records)."""

    working_structure: Structure
    output_dir: str
    base_name: str
    class_label: str
    write_extxyz: bool
    seeds_per_image: int
    perturb_radius: float
    min_rattle: float
    max_rattle: float
    distance_scale: float
    distance_floor: float
    rattle_all: bool
    sampling_seed: int
    summary: dict
    records: List[MetadataRecord]
    # unrattled path images are written (with base structures or without seeds)
    write_unrattled: bool = True
    # combo_index -> reason, for combinations whose start geometry (= vacancy
    # structure) failed the filter: warned once, later start images reject silently
    rejected_starts: Dict[int, dict] = field(default_factory=dict)

    def _names(self, spec: _ImageSpec, seed_index: Optional[int] = None) -> Tuple[str, str]:
        args = (self.base_name, self.class_label, spec.combo_index, spec.target_family,
                spec.path_index, spec.image_index, spec.saddle_sign)
        return (migration_filename(*args, "", seed_index=seed_index, include_base_name=False),
                migration_filename(*args, ".extxyz", seed_index=seed_index))

    def _record_fields(self, spec: _ImageSpec) -> dict:
        return {
            "path_index": spec.path_index, "image_index": spec.image_index,
            "path_fraction": spec.fraction, "source_indices": spec.assignment,
            "vacancy_indices": spec.combo, "target_family": spec.target_family,
            "target_points": spec.target_points, "saddle_sign": spec.saddle_sign,
            "path_t_max": spec.path_t_max,
        }

    def passes_distance_filter(self, ctx: ComboContext, spec: _ImageSpec,
                               structure: Structure) -> bool:
        """Min-distance filter of an unrattled image (same scale/floor as the seeds).

        A failing image is not written: a ``rejected_<type>`` record (no folder) is
        kept, a warning is printed, and its rattled copies are skipped (they start
        from the same too-close geometry)."""
        is_start = spec.fraction < 1e-12
        if is_start and spec.combo_index in self.rejected_starts:
            reason = self.rejected_starts[spec.combo_index]     # warned already
        else:
            passed, reason = structure_passes_min_distance_filter(
                structure, radius_scale=self.distance_scale,
                absolute_floor=self.distance_floor,
            )
            if passed:
                return True
            sub_folder, _ = self._names(spec)
            _distance_warning("path image", sub_folder, reason, self.write_unrattled,
                              self.seeds_per_image)
            if is_start:
                self.rejected_starts[spec.combo_index] = reason
        self.records.append(build_migration_record(
            ctx, poscar_name="", extxyz_name=None, record_type=spec.record_type,
            passed=False, reason=reason, **self._record_fields(spec),
        ))
        self.summary["migration_path_images_rejected_by_distance_filter"] += 1
        self.summary["migration_seed_structures_skipped_by_distance_filter"] += (
            self.seeds_per_image)
        return False

    def write_image(self, ctx: ComboContext, spec: _ImageSpec, structure: Structure,
                    multiplicity: Optional[int]) -> Tuple[MetadataRecord, str]:
        """Write the unrattled image; returns (record, sidecar path)."""
        sub_folder, extxyz_filename = self._names(spec)
        written = _write_record(
            structure, sub_folder, extxyz_filename, self.output_dir, self.write_extxyz,
            self.records,
            lambda poscar, extxyz: build_migration_record(
                ctx, poscar_name=poscar, extxyz_name=extxyz,
                record_type=spec.record_type, symmetry_multiplicity=multiplicity,
                **self._record_fields(spec),
            ),
        )
        self.summary["migration_path_images_written"] += 1
        return written

    def write_seeds(self, ctx: ComboContext, spec: _ImageSpec, structure: Structure,
                    multiplicity: Optional[int]) -> List[Tuple[MetadataRecord, Optional[str]]]:
        """Rattle the image seeds_per_image times; returns (record, sidecar or None)."""
        written: List[Tuple[MetadataRecord, Optional[str]]] = []
        if self.seeds_per_image <= 0:
            return written
        amplitudes = np.linspace(self.min_rattle, self.max_rattle, self.seeds_per_image)
        for seed_offset, amplitude in enumerate(amplitudes, start=1):
            np_rng = np.random.default_rng(SeedSequence(
                [self.sampling_seed, spec.combo_index, spec.path_index, spec.image_index,
                 seed_offset]))
            rattled, perturbed_indices = make_rattled_copy_near_vacancies(
                structure, self.working_structure, spec.combo, self.perturb_radius,
                float(amplitude), np_rng, rattle_all=self.rattle_all,
            )
            passed, reason = structure_passes_min_distance_filter(
                rattled, radius_scale=self.distance_scale, absolute_floor=self.distance_floor,
            )
            common = dict(
                seed_offset=seed_offset, base_record_type=spec.record_type,
                perturb_radius=self.perturb_radius, amplitude=float(amplitude),
                perturbed_indices=perturbed_indices, passed=passed,
                reason=None if passed else reason, symmetry_multiplicity=multiplicity,
                **self._record_fields(spec),
            )
            if not passed:
                self.summary["migration_seed_structures_rejected"] += 1
                rejected = build_migration_seed_record(
                    ctx, poscar_name="", extxyz_name=None, **common)
                self.records.append(rejected)
                written.append((rejected, None))
                continue
            sub_folder, extxyz_filename = self._names(spec, seed_offset)
            written.append(_write_record(
                rattled, sub_folder, extxyz_filename, self.output_dir, self.write_extxyz,
                self.records,
                lambda poscar, extxyz, common=common: build_migration_seed_record(
                    ctx, poscar_name=poscar, extxyz_name=extxyz, **common),
            ))
            self.summary["migration_seed_structures_written"] += 1
        return written


def _same_sites(a: Structure, b: Structure, tolerance_a: float) -> bool:
    """True if every site of ``a`` has a site of ``b`` (same species, same index set
    size) within ``tolerance_a`` Å, periodically, with a one-to-one assignment. No
    re-orientation or translation: used for an operation image against a built image."""
    if len(a) != len(b) or a.composition != b.composition:
        return False
    lattice = b.lattice
    for species in a.composition.elements:
        ia = [i for i, site in enumerate(a) if site.specie == species]
        ib = [i for i, site in enumerate(b) if site.specie == species]
        distances = lattice.get_all_distances(a.frac_coords[ia], b.frac_coords[ib])
        nearest = np.argmin(distances, axis=1)
        if len(set(nearest.tolist())) != len(ia):
            return False
        if float(np.max(distances[np.arange(len(ia)), nearest])) > tolerance_a:
            return False
    return True


def _verify_time_group(kept: KeptPath, build: Callable[[float], Structure],
                       fractions: np.ndarray, tolerance_a: float) -> bool:
    """Structure check of a reduction within a path: for every operation of the time
    group, the operation image of the built (unrelaxed) image at t must be the built
    image at g(t), for every image t of the reduced path."""
    for g in kept.time_group:
        if g.is_identity or g.op is None:     # composed maps follow from the verified ones
            continue
        for t in fractions:
            image = build(float(t))
            # the parent's operation in fractional coordinates, same lattice
            mapped = Structure(image.lattice, image.species,
                               g.op.operate_multi(image.frac_coords))
            if not _same_sites(mapped, build(float(g(float(t)))), tolerance_a):
                return False
    return True


class _PlannedPath(NamedTuple):
    """A path to write; ``kept`` is None without symmetry_reduction."""

    path: MigrationPath
    kept: Optional[KeptPath]


class _PlannedFamily(NamedTuple):
    target_family: str
    reduced: Optional[ReducedPaths]     # None without symmetry_reduction
    paths: List[_PlannedPath]


@dataclass
class _ComboPlan:
    """Pre-pass result for one vacancy combination."""

    combo_index: int
    combo: Tuple[int, ...]
    defect_structure: Structure
    families: List[_PlannedFamily]


def _plan_migration_paths(
    base_combos: List[Tuple[int, ...]],
    working_structure: Structure,
    *,
    target_families: List[str],
    saddle_signs: List[int],
    hop_cutoff: float,
    max_candidates_per_vacancy: int,
    max_assignments_per_combo: int,
    path_images: int,
    saddle_shift: float,
    symmetry_reduction: bool,
    parent_symmetry: Optional[ParentSymmetry],
    fallbacks: List[Tuple[int, float]],
    summary: dict,
) -> List[_ComboPlan]:
    """Enumerate (and with symmetry_reduction reduce) the paths of every combination,
    before any structure folder is written: a too large enumeration fails without
    structure folders (output_dir and base_structure.vasp may already exist)."""
    plans: List[_ComboPlan] = []
    n_total = len(base_combos)
    for combo_index, combo in enumerate(base_combos, start=1):
        if symmetry_reduction:
            print(f"  Planning migration paths {combo_index}/{n_total} …", end="\r", flush=True)
        defect_structure = remove_sites_from_structure(working_structure, combo)
        assignments = enumerate_migration_assignments(
            working_structure,
            combo,
            max_candidates_per_vacancy=max_candidates_per_vacancy,
            cutoff=hop_cutoff,
            # With the reduction all assignments are enumerated; max_assignments
            # then caps the symmetry-inequivalent ones (migration_symmetry.py).
            max_assignments=None if symmetry_reduction else max_assignments_per_combo,
            fallbacks=fallbacks,
        )
        summary["migration_assignments_enumerated"] += len(assignments)
        families: List[_PlannedFamily] = []
        if assignments:
            for target_family in target_families:
                if symmetry_reduction:
                    reduced = reduce_migration_paths(
                        parent_structure=working_structure,
                        defect_structure=defect_structure,
                        combo=combo,
                        assignments=assignments,
                        saddle_signs=saddle_signs,
                        target_family=target_family,
                        path_images=path_images,
                        saddle_shift=saddle_shift,
                        parent_symmetry=parent_symmetry,
                        max_assignments=max_assignments_per_combo,
                    )
                    families.append(_PlannedFamily(
                        target_family, reduced,
                        [_PlannedPath(k.path, k) for k in reduced.paths]))
                else:
                    families.append(_PlannedFamily(
                        target_family, None,
                        [_PlannedPath(p, None)
                         for p in enumerate_paths(assignments, saddle_signs)]))
        plans.append(_ComboPlan(combo_index, combo, defect_structure, families))
    return plans


def _paths_label(paths: List[Tuple[str, int]]) -> str:
    return ", ".join(f"{family}:{index}" for family, index in paths)


def _write_migration_paths(
    base_combos: List[Tuple[int, ...]],
    working_structure: Structure,
    combo_to_hash: Dict[Tuple[int, ...], str],
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]],
    class_label: str,
    base_name: str,
    output_dir: str,
    scaling: Tuple[int, int, int],
    write_base_structures: bool,
    write_extxyz: bool,
    path_images: int,
    saddle_shift: float,
    write_both_saddle_sides: bool,
    target_family_mode: str,
    hop_cutoff: float,
    max_candidates_per_vacancy: int,
    max_assignments_per_combo: int,
    seeds_per_image: int,
    perturb_radius: float,
    min_rattle: float,
    max_rattle: float,
    distance_scale: float,
    distance_floor: float,
    sampling_seed: int,
    summary: dict,
    rattle_all: bool = True,
    symmetry_reduction: bool = False,
    parent_symmetry: Optional[ParentSymmetry] = None,
    symmetry_tolerance_a: float = DEFAULT_SYMMETRY_TOLERANCE_A,
) -> List[MetadataRecord]:
    """Write migration-path images for each vacancy combination.

    With ``symmetry_reduction`` (needs ``parent_symmetry``; see
    ``migration_symmetry.py``) only one path of each set of symmetry-equivalent paths
    is written, spread over its fundamental segment ``[0, t_max]``. Structure checks
    with ``symmetry_tolerance_a`` (largest per-site distance, Å) only verify:

    * the start image (t = 0) is the base structure: then it gets no folder of its
      own and the base record notes it (without base structures, the start image is
      written once per combination and notes the paths it starts); its rattled
      copies are written for every kept path;
    * the end image (t = 1, only on unreduced paths) is the start image up to
      symmetry: then it and its rattled copies are skipped;
    * a reduced path maps onto the rest of the path (``_verify_time_group``); if not,
      the whole path is written (t_max = 1).

    Folder names, ``path_index``/``image_index`` and the rattling seeds are those of
    a run without the reduction; an unreduced kept path is byte-identical to the same
    path written without it (a reduced path has other fractions). All paths are
    enumerated (and reduced) before the first folder is written.
    """
    if path_images < 2:
        raise ValueError("path_images must be at least 2")
    if symmetry_reduction and parent_symmetry is None:
        raise ValueError("symmetry_reduction needs parent_symmetry")
    for key in _SYMMETRY_SUMMARY_COUNTERS + _DISTANCE_FILTER_COUNTERS + (
            "base_structures_rejected_by_distance_filter",):
        summary.setdefault(key, 0)
    summary["migration_symmetry_reduction"] = symmetry_reduction
    summary["migration_symmetry_tolerance_A"] = (
        symmetry_tolerance_a if symmetry_reduction else None)
    summary.setdefault("migration_path_t_max", [])

    target_families = expand_migration_target_families(target_family_mode)
    saddle_signs = [1, -1] if write_both_saddle_sides else [1]
    # (vacancy_index, nearest distance) for every vacancy whose hop_cutoff
    # caught no same-species atom (nearest-shell fallback, see migration.py).
    fallbacks: List[Tuple[int, float]] = []
    combo_plans = _plan_migration_paths(
        base_combos, working_structure,
        target_families=target_families, saddle_signs=saddle_signs,
        hop_cutoff=hop_cutoff, max_candidates_per_vacancy=max_candidates_per_vacancy,
        max_assignments_per_combo=max_assignments_per_combo, path_images=path_images,
        saddle_shift=saddle_shift, symmetry_reduction=symmetry_reduction,
        parent_symmetry=parent_symmetry, fallbacks=fallbacks, summary=summary,
    )
    # Combinations for which no injective source->vacancy assignment exists
    # (e.g. two vacancies whose only candidate is the same atom): no paths.
    combos_without_paths = sum(1 for plan in combo_plans if not plan.families)
    shifts = [reduced.min_adjacent_shift_A for plan in combo_plans
              for _, reduced, _ in plan.families
              if reduced is not None and reduced.min_adjacent_shift_A is not None]
    min_adjacent_shift = min(shifts) if shifts else None
    summary["migration_min_adjacent_image_shift_A"] = min_adjacent_shift
    if symmetry_reduction:
        print(" " * 60, end="\r")
        if min_adjacent_shift is not None and symmetry_tolerance_a > 0.5 * min_adjacent_shift:
            print(
                f"WARNING: symmetry_tolerance_A = {symmetry_tolerance_a} Å is more than half "
                f"the smallest step of the moving atom between neighbouring path images "
                f"({min_adjacent_shift:.3f} Å): the structure checks cannot tell "
                f"neighbouring images apart. Lower symmetry_tolerance_A or path_images."
            )

    metadata_records: List[MetadataRecord] = []
    writer = _MigrationWriter(
        working_structure=working_structure, output_dir=output_dir, base_name=base_name,
        class_label=class_label, write_extxyz=write_extxyz, seeds_per_image=seeds_per_image,
        perturb_radius=perturb_radius, min_rattle=min_rattle, max_rattle=max_rattle,
        distance_scale=distance_scale, distance_floor=distance_floor, rattle_all=rattle_all,
        sampling_seed=sampling_seed, summary=summary, records=metadata_records,
        # Unrattled path images are written with base structures, or when there are
        # no rattled copies (as without the reduction).
        write_unrattled=write_base_structures or seeds_per_image == 0,
    )
    full_fractions = np.linspace(0.0, 1.0, path_images)
    n_total = len(base_combos)

    for combo_plan in combo_plans:
        combo_index, combo = combo_plan.combo_index, combo_plan.combo
        defect_structure = combo_plan.defect_structure
        print(f"  Writing migration paths {combo_index}/{n_total} …", end="\r", flush=True)

        ctx = _make_combo_context(
            working_structure, combo_index, combo, class_label=class_label,
            combo_to_hash=combo_to_hash, combo_to_canonical=combo_to_canonical,
            scaling=scaling, sampling_seed=sampling_seed,
        )

        # The record that stands for the start image of the paths of this
        # combination: the base structure, or (without base structures) the first
        # written start image; its filter holds that structure.
        start_holder: Optional[Tuple[MetadataRecord, str]] = None
        start_filter = StructureDuplicateFilter(symmetry_tolerance_a)
        noted_paths: List[Tuple[str, int]] = []
        noted_multiplicity = 0
        base_reason = None
        if write_base_structures:
            sub_folder, _ = _structure_names(base_name, class_label, combo_index, None)
            base_reason = _check_base_structure(
                ctx, defect_structure, sub_folder, distance_scale=distance_scale,
                distance_floor=distance_floor, n_seeds=0, summary=summary,
                records=metadata_records)
            if base_reason is not None:
                # the start images are this geometry: rejected too, without new warnings
                writer.rejected_starts[combo_index] = base_reason
        if write_base_structures and base_reason is None:
            start_holder = _write_base_structure(ctx, defect_structure, base_name,
                                                 output_dir, write_extxyz, metadata_records)
            summary["base_structures_written"] += 1
            start_filter.add(defect_structure, _BASE_KEY)
        # End images are compared with the start structure (the vacancy structure).
        end_filter = StructureDuplicateFilter(symmetry_tolerance_a)
        end_filter.add(defect_structure, _BASE_KEY)
        # Cross-combination duplicates are not checked: a hop V -> V' of one
        # combination can be the reverse of V' -> V of another, inequivalent
        # combination (two or more vacancies, or inequivalent sites of the removed
        # species; not Mg:1 in the example).
        kept_assignments: set = set()

        for target_family, reduced, path_specs in combo_plan.families:
            if reduced is not None:
                summary["migration_symmetry_paths_removed"] += reduced.paths_removed
                # An upper bound, not a difference to a run without the option: it
                # counts every seed of every equivalent path (also of paths that the
                # max_assignments cap would cut there) and seeds the distance filter
                # would reject; plus the seeds of skipped end images below.
                summary["migration_seed_structures_skipped_by_symmetry"] += (
                    reduced.paths_removed * path_images * seeds_per_image
                )
            for planned in path_specs:
                path_index = planned.path.path_index
                assignment, saddle_sign = planned.path.assignment, planned.path.saddle_sign
                kept = planned.kept
                kept_assignments.add(assignment)
                target_points: List[np.ndarray] = []
                if target_family != "direct":
                    for vacancy_index, source_index in zip(combo, assignment):
                        target_point = estimate_interstitial_target_point(
                            working_structure,
                            vacancy_index=vacancy_index,
                            source_index=source_index,
                            target_family=target_family,
                        )
                        if target_point is not None:
                            target_points.append(target_point)

                def build(t: float, assignment=assignment, saddle_sign=saddle_sign,
                          target_family=target_family, combo=combo,
                          defect_structure=defect_structure) -> Structure:
                    return build_migration_image(
                        defect_structure=defect_structure,
                        parent_structure=working_structure,
                        vacancy_indices=combo,
                        source_indices=assignment,
                        image_fraction=float(t),
                        saddle_shift=saddle_shift,
                        saddle_sign=saddle_sign,
                        target_family=target_family,
                    )

                def spec_for(image_index: int, fraction: float,
                             t_max: Optional[float] = None, path_index=path_index,
                             assignment=assignment, saddle_sign=saddle_sign,
                             target_family=target_family, target_points=target_points,
                             combo=combo, combo_index=combo_index):
                    return _ImageSpec(combo_index, combo, target_family, path_index,
                                      image_index, fraction, assignment, saddle_sign,
                                      target_points, t_max)

                if kept is None:                        # without symmetry_reduction
                    for image_index, fraction in enumerate(full_fractions):
                        structure = build(float(fraction))
                        spec = spec_for(image_index, float(fraction))
                        if not writer.passes_distance_filter(ctx, spec, structure):
                            continue
                        if writer.write_unrattled:
                            writer.write_image(ctx, spec, structure, None)
                        writer.write_seeds(ctx, spec, structure, None)
                    continue

                fractions = kept.fractions(path_images)
                if kept.t_max < 1.0:
                    if _verify_time_group(kept, build, fractions, symmetry_tolerance_a):
                        summary["migration_paths_reduced"] += 1
                    else:
                        summary["migration_path_reductions_unverified"] += 1
                        kept = kept.unreduced()
                        fractions = kept.fractions(path_images)
                summary["migration_path_t_max"].append(round(kept.t_max, 9))
                # end image (unreduced path only): skipped if it is the start image
                end_skipped = False
                if kept.t_max >= 1.0:
                    end_skipped = end_filter.is_duplicate(build(1.0))
                    summary["migration_end_images_removed" if end_skipped
                            else "migration_end_images_kept"] += 1
                start_multiplicity = kept.multiplicity(0.0) + (
                    kept.class_size if end_skipped else 0)

                for image_index, fraction in enumerate(fractions):
                    fraction = float(fraction)
                    spec = spec_for(image_index, fraction, round(kept.t_max, 9))
                    if image_index == 0:
                        structure = build(0.0)
                        if not writer.passes_distance_filter(ctx, spec, structure):
                            continue
                        if start_filter.is_duplicate(structure):
                            noted_paths.append((target_family, path_index))
                            noted_multiplicity += start_multiplicity
                            summary["migration_start_images_noted"] += 1
                        elif writer.write_unrattled:
                            record, sidecar = writer.write_image(ctx, spec, structure,
                                                                 start_multiplicity)
                            if start_holder is None:
                                start_holder = (record, sidecar)
                                start_filter.add(structure, ("start",))
                                noted_paths.append((target_family, path_index))
                                noted_multiplicity += start_multiplicity
                        writer.write_seeds(ctx, spec, structure, start_multiplicity)
                        continue
                    if fraction > 1.0 - 1e-12 and end_skipped:
                        summary["migration_seed_structures_skipped_by_symmetry"] += (
                            seeds_per_image)
                        continue
                    structure = build(fraction)
                    if not writer.passes_distance_filter(ctx, spec, structure):
                        continue
                    multiplicity = kept.multiplicity(fraction)
                    if writer.write_unrattled:
                        writer.write_image(ctx, spec, structure, multiplicity)
                    writer.write_seeds(ctx, spec, structure, multiplicity)
            summary["migration_path_families_written"] += 1
        summary["migration_assignments_kept"] += len(kept_assignments)

        if symmetry_reduction and start_holder is not None and noted_paths:
            record, sidecar = start_holder
            if record.record_type == "base":
                record.notes = (
                    f"also the start image (fraction 0) of migration path(s) "
                    f"{_paths_label(noted_paths)} of this combination; no separate folder")
            else:
                record.notes = (
                    f"start image (fraction 0) of migration path(s) "
                    f"{_paths_label(noted_paths)} of this combination (the same "
                    f"structure); written once")
                record.symmetry_multiplicity = noted_multiplicity
            save_json(record, sidecar)

    print(" " * 60, end="\r")
    summary["migration_hop_cutoff_fallbacks"] = len(fallbacks)
    summary["migration_combos_without_paths"] = combos_without_paths
    if fallbacks:
        _warn_hop_cutoff_fallbacks(hop_cutoff, fallbacks)
    if combos_without_paths:
        # Leading "\n": start on its own line after the "\r" progress blank-out.
        print(
            f"\nWARNING: {combos_without_paths} of {n_total} vacancy combination(s) "
            f"have no source->vacancy assignment (no distinct candidate atom per "
            f"vacancy); no migration paths were written for them."
        )
    return metadata_records


def _warn_hop_cutoff_fallbacks(hop_cutoff: float,
                               fallbacks: List[Tuple[int, float]]) -> None:
    """Print one warning line for all vacancy cases that used the nearest-shell fallback.

    ``fallbacks`` holds one entry per (combination, vacancy) case, so a vacancy
    site that appears in several combinations is counted once per combination.
    """
    nearest = [d for _, d in fallbacks]
    d_lo, d_hi = min(nearest), max(nearest)
    if d_hi - d_lo < 0.005:
        nearest_text = f"nearest at {d_lo:.2f} Å"
    else:
        nearest_text = f"nearest at {d_lo:.2f}-{d_hi:.2f} Å"
    # Leading "\n": start on its own line after the "\r" progress blank-out.
    print(
        f"\nWARNING: hop_cutoff = {hop_cutoff} Å caught no same-species atom in "
        f"{len(fallbacks)} vacancy case(s) (counted per combination; {nearest_text}); "
        f"used only the nearest shell. Raise hop_cutoff to silence this."
    )


def _ask_rattle_parameters() -> Tuple[bool, float, float, float, float, float]:
    """Prompts for rattled copies: (rattle_all, perturb_radius, min_rattle, max_rattle,
    distance_scale, distance_floor); perturb_radius stays 0.0 with rattle_all."""
    perturb_radius = 0.0
    rattle_all = ask_yes_no("Rattle all atoms in the structure?", default=True)
    if not rattle_all:
        perturb_radius = ask_float(
            "Perturb atoms within this radius of each vacancy site (Å)", 4.0
        )
    min_rattle = ask_float(
        "Smallest maximum random displacement used for a seed (Å)", 0.02
    )
    max_rattle = ask_float(
        "Largest maximum random displacement used for a seed (Å)", 0.08
    )
    if max_rattle < min_rattle:
        raise ValueError("Largest displacement must be >= smallest displacement.")
    distance_scale = ask_float("Minimum-distance filter scale factor", 0.55)
    distance_floor = ask_float("Absolute minimum allowed interatomic distance (Å)", 0.80)
    return (rattle_all, perturb_radius, min_rattle, max_rattle, distance_scale,
            distance_floor)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the interactive vacancy-generation workflow."""
    print("Vacancy structure generator with exact hashes and defect-local SOAP pruning")
    print("-" * 78)

    input_filename = ask_string("Enter POSCAR filename", "POSCAR")
    parent_structure = Structure.from_file(input_filename)

    print_species_counts(parent_structure)
    working_structure, scaling = maybe_build_supercell(parent_structure)
    print_species_counts(working_structure)

    symprec = ask_float("Symmetry tolerance symprec", 1e-3)
    match_tol = ask_float("Site-matching tolerance in fractional coordinates", 1e-4)

    print_space_group_info(working_structure, symprec)
    print_equivalent_site_groups(working_structure, symprec)

    recipe = ask_removal_recipe(working_structure)
    class_label = defect_class_label(recipe)

    mode = ask_choice(
        "Choose mode",
        choices=["raw", "unique", "seeded", "mlip", "migration"],
        default="mlip",
    )

    raw_combos = generate_raw_removal_combinations(working_structure, recipe)
    print(f"\nDefect class: {class_label}")
    print(f"Total raw combinations: {len(raw_combos)}")

    symmetry_maps: Optional[List[Dict[int, int]]] = None
    parent_symmetry: Optional[ParentSymmetry] = None
    unique_combos: List[Tuple[int, ...]] = []
    combo_to_hash: Dict[Tuple[int, ...], str] = {}
    combo_to_canonical: Dict[Tuple[int, ...], Tuple[int, ...]] = {}

    if mode in {"unique", "seeded", "mlip", "migration"}:
        print("Building symmetry maps … (this may take a moment for large supercells)")
        parent_symmetry = build_parent_symmetry(working_structure, symprec, match_tol)
        symmetry_maps = list(parent_symmetry.maps)
        unique_combos, combo_to_hash, combo_to_canonical = (
            keep_only_unique_combinations_by_hash(
                raw_combos,
                structure=working_structure,
                recipe=recipe,
                symmetry_maps=symmetry_maps,
                scaling=scaling,
            )
        )
        print(
            f"Exact parent-symmetry-unique combinations (by canonical hash): "
            f"{len(unique_combos)}"
        )

    # combo_to_hash / combo_to_canonical hold every base combination (raw ones are
    # added by _build_base_combos)
    base_combos = _build_base_combos(
        raw_combos, unique_combos, symmetry_maps,
        working_structure, recipe, scaling,
        symprec, match_tol,
        mode,
        combo_to_hash, combo_to_canonical,
    )

    sampling_seed = ask_int("Random seed for down-selection and perturbations", DEFAULT_SAMPLING_SEED, min_value=0)
    python_rng = random.Random(sampling_seed)

    base_combos, max_per_class, base_selection_method, use_soap_pruning, soap_config = (
        _apply_diversity_pruning(
            base_combos, working_structure, mode, python_rng
        )
    )

    write_base_structures = True
    if mode in {"seeded", "mlip", "migration"}:
        write_base_structures = ask_yes_no(
            "Also write the unperturbed base defect structures?", default=True
        )

    seeds_per_base = 0
    perturb_radius = 0.0
    min_rattle = 0.0
    max_rattle = 0.0
    distance_scale = 0.55
    distance_floor = 0.80
    rattle_all = True

    migration_hop_cutoff = 0.0
    migration_max_candidates = 0
    migration_max_assignments = 0
    migration_path_images = 0
    migration_saddle_shift = 0.0
    migration_write_both_sides = True
    migration_target_family_mode = "all"
    migration_seeds_per_image = 0
    migration_symmetry_reduction = False
    migration_symmetry_tolerance = DEFAULT_SYMMETRY_TOLERANCE_A

    if mode in {"seeded", "mlip"}:
        seeds_per_base = ask_int("How many rattled seeds per base defect", 8, min_value=0)
        (rattle_all, perturb_radius, min_rattle, max_rattle, distance_scale,
         distance_floor) = _ask_rattle_parameters()
    elif mode == "migration":
        migration_target_family_mode = ask_choice(
            "Migration target family mode",
            choices=["all", "direct", "tetrahedral", "octahedral"],
            default="all",
        )
        migration_hop_cutoff = ask_float(
            "Maximum source-to-vacancy hop distance to consider (Å)", 4.0
        )
        migration_max_candidates = ask_int(
            "Maximum source candidates per vacancy", 6, min_value=1
        )
        migration_max_assignments = ask_int(
            "Maximum source-vacancy assignments per vacancy combo", 5, min_value=1
        )
        migration_path_images = ask_int(
            "Number of images along each migration path", 5, min_value=2
        )
        migration_saddle_shift = ask_float(
            "Perpendicular saddle-point shift amplitude (Å)", 0.15
        )
        migration_write_both_sides = ask_yes_no(
            "Write both + and - saddle-side images?", default=False
        )
        migration_symmetry_reduction = ask_yes_no(
            "Reduce migration paths by symmetry?", default=False
        )
        if migration_symmetry_reduction:
            migration_symmetry_tolerance = ask_float(
                "Largest per-site distance for two structures to count as the same (Å)",
                DEFAULT_SYMMETRY_TOLERANCE_A,
            )
            if not (math.isfinite(migration_symmetry_tolerance)
                    and migration_symmetry_tolerance > 0):
                raise ValueError("The symmetry tolerance must be a finite number > 0 (Å).")
        migration_seeds_per_image = ask_int(
            "How many rattled seeds per path image (0 = none)", 4, min_value=0
        )
        if migration_seeds_per_image > 0:
            (rattle_all, perturb_radius, min_rattle, max_rattle, distance_scale,
             distance_floor) = _ask_rattle_parameters()

    write_extxyz = ask_yes_no(
        "Also write extxyz files when ASE is available?",
        default=False,
    )
    if write_extxyz and not (ASE_ADAPTOR_AVAILABLE and ASE_IO_AVAILABLE):
        print("ASE or pymatgen-to-ASE support is not available. extxyz export will be skipped.")

    base_name = os.path.splitext(os.path.basename(input_filename))[0]
    output_dir = ask_string("Output directory", f"{base_name}_{class_label}_dataset")
    ensure_directory(output_dir)

    summary = {
        "input_file": input_filename,
        "supercell_scaling": scaling,
        "symprec": symprec,
        "site_match_tolerance": match_tol,
        "defect_recipe": recipe,
        "defect_class": class_label,
        "mode": mode,
        "sampling_seed": sampling_seed,
        "raw_combinations": len(raw_combos),
        "base_structures_written": 0,
        "seed_structures_written": 0,
        "seed_structures_rejected_by_distance_filter": 0,
        "balancing_cap_per_class": max_per_class,
        "base_selection_method": base_selection_method,
        "defect_local_soap_diversity_used": use_soap_pruning,
        "soap_settings": soap_config if use_soap_pruning else None,
        "migration_hop_cutoff_A": migration_hop_cutoff if mode == "migration" else None,
        "migration_max_candidates_per_vacancy": migration_max_candidates if mode == "migration" else None,
        "migration_max_assignments_per_combo": migration_max_assignments if mode == "migration" else None,
        "migration_path_images": migration_path_images if mode == "migration" else None,
        "migration_saddle_shift_A": migration_saddle_shift if mode == "migration" else None,
        "migration_write_both_sides": migration_write_both_sides if mode == "migration" else None,
        "migration_target_family_mode": migration_target_family_mode if mode == "migration" else None,
        "migration_assignments_enumerated": 0,
        "migration_path_images_written": 0,
        "migration_path_families_written": 0,
        "migration_seeds_per_image": migration_seeds_per_image if mode == "migration" else None,
        "migration_seed_structures_written": 0,
        "migration_seed_structures_rejected": 0,
        "migration_hop_cutoff_fallbacks": 0,
        "migration_combos_without_paths": 0,
    }
    # Rattling parameters (with sampling_seed enough to reproduce every rattled
    # structure); None when this run rattles nothing.
    any_rattling = seeds_per_base > 0 or migration_seeds_per_image > 0
    for key, value in (("rattle_all", rattle_all), ("perturb_radius_A", perturb_radius),
                       ("min_rattle_A", min_rattle), ("max_rattle_A", max_rattle),
                       ("distance_filter_scale", distance_scale),
                       ("distance_filter_floor_A", distance_floor)):
        summary[key] = value if any_rattling else None

    if mode == "migration":
        metadata_records = _write_migration_paths(
            base_combos=base_combos,
            working_structure=working_structure,
            combo_to_hash=combo_to_hash,
            combo_to_canonical=combo_to_canonical,
            class_label=class_label,
            base_name=base_name,
            output_dir=output_dir,
            scaling=scaling,
            write_base_structures=write_base_structures,
            write_extxyz=write_extxyz,
            path_images=migration_path_images,
            saddle_shift=migration_saddle_shift,
            write_both_saddle_sides=migration_write_both_sides,
            target_family_mode=migration_target_family_mode,
            hop_cutoff=migration_hop_cutoff,
            max_candidates_per_vacancy=migration_max_candidates,
            max_assignments_per_combo=migration_max_assignments,
            seeds_per_image=migration_seeds_per_image,
            perturb_radius=perturb_radius,
            min_rattle=min_rattle,
            max_rattle=max_rattle,
            distance_scale=distance_scale,
            distance_floor=distance_floor,
            sampling_seed=sampling_seed,
            summary=summary,
            rattle_all=rattle_all,
            symmetry_reduction=migration_symmetry_reduction,
            parent_symmetry=parent_symmetry,
            symmetry_tolerance_a=migration_symmetry_tolerance,
        )
    else:
        metadata_records = _write_structures(
            base_combos=base_combos,
            working_structure=working_structure,
            combo_to_hash=combo_to_hash,
            combo_to_canonical=combo_to_canonical,
            class_label=class_label,
            base_name=base_name,
            output_dir=output_dir,
            scaling=scaling,
            mode=mode,
            write_base_structures=write_base_structures,
            write_extxyz=write_extxyz,
            seeds_per_base=seeds_per_base,
            perturb_radius=perturb_radius,
            min_rattle=min_rattle,
            max_rattle=max_rattle,
            distance_scale=distance_scale,
            distance_floor=distance_floor,
            sampling_seed=sampling_seed,
            summary=summary,
            rattle_all=rattle_all,
        )

    soap_rows: List[dict] = []
    soap_stats = empty_soap_stats()
    if use_soap_pruning:     # only offered with DScribe and ASE
        soap_rows, soap_stats = build_soap_distance_report(
            working_structure=working_structure,
            base_combos=base_combos,
            combo_to_hash=combo_to_hash,
            species=sorted(get_species_counts(working_structure).keys()),
            soap_config=soap_config,
        )
    # report.json always holds the SOAP distance statistics (empty without SOAP)
    paths = write_run_outputs(metadata_records, summary, output_dir,
                              extra_report=soap_stats,
                              soap_rows=soap_rows if use_soap_pruning else None)

    soap_report_json_path = os.path.join(output_dir, "soap_report.json")
    if use_soap_pruning:
        soap_report_data = {
            "selected_base_defects": [list(combo) for combo in base_combos],
            "soap_distance_stats": soap_stats,
            "soap_pairwise_rows": soap_rows,
        }
        save_json(soap_report_data, soap_report_json_path)

    describe_output_summary(metadata_records)
    print(f"\nMetadata written to: {paths['metadata.csv']}")
    print(f"Summary written to:  {paths['summary.json']}")
    print(f"Report written to:    {paths['report.json']}")
    if soap_rows:
        print(f"SOAP distances written to: {paths['soap_distances.csv']}")
        print(f"SOAP report written to:    {soap_report_json_path}")


if __name__ == "__main__":
    main()
