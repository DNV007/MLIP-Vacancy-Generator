"""End-to-end smoke run of the real generation entry points for 3 cases.

Cases (all against vacancy_generator/POSCAR, each in its own temporary folder)
-----------------------------------------------------------------------------
1. Single Mg vacancy, unique mode: ``main._write_structures`` writes the base
   structure of every symmetry-unique combination.
2. Single Se vacancy, seeded mode: ``main._write_structures`` writes the base
   structure of the first unique combination and 4 rattled seeds of it.
3. Single Mg vacancy, migration mode: ``migration_runner.run_migration_from_config``
   on a generated .inp file (direct paths, 5 images, 3 rattled seeds per image).

Nothing of the generator loop is re-implemented here: the script calls the entry
points and then checks what they wrote (folders, POSCARs, sidecar JSONs,
metadata.csv/json, summary.json, report.json). It prints progress, ends with
"All 3 simulation cases completed successfully." and exits non-zero on failure.

Run with:
    /path/to/python tests/simulation.py
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

# ---------------------------------------------------------------------------
# Setup: make vacancy_generator importable regardless of install state
# ---------------------------------------------------------------------------
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pymatgen.core import Structure

from vacancy_generator.io import BASE_STRUCTURE_FILE
from vacancy_generator.main import _write_structures
from vacancy_generator.migration_runner import run_migration_from_config
from vacancy_generator.recipe import (
    defect_class_label,
    generate_raw_removal_combinations,
    parse_removal_recipe,
)
from vacancy_generator.reporting import write_run_outputs
from vacancy_generator.structure_utils import get_species_counts
from vacancy_generator.symmetry import (
    build_parent_symmetry,
    keep_only_unique_combinations_by_hash,
)

POSCAR_PATH = REPO_ROOT / "vacancy_generator" / "POSCAR"
SYMPREC = 1e-3
MATCH_TOL = 1e-4
SCALING = (1, 1, 1)
SAMPLING_SEED = 42
DISTANCE_SCALE = 0.55
DISTANCE_FLOOR = 0.80
PERTURB_RADIUS = 4.0
MIN_RATTLE = 0.02
MAX_RATTLE = 0.08
# POSCAR coordinates are written with limited precision
COORD_TOL_A = 1e-4
OUTPUT_FILES = ("metadata.csv", "metadata.json", "summary.json", "report.json")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class SimulationError(AssertionError):
    """A check of the simulation failed."""


def _require(condition: bool, message: str) -> None:
    """Like ``assert``, but also active under ``python -O``."""
    if not condition:
        raise SimulationError(message)


def _section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def _load_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _load_parent() -> Structure:
    structure = Structure.from_file(str(POSCAR_PATH))
    print(f"  Loaded {POSCAR_PATH.name}: {len(structure)} sites, "
          f"species={dict(get_species_counts(structure))}")
    return structure


def _unique_combos(structure: Structure, recipe_text: str):
    """Recipe, class label, unique combos and their hash/canonical maps, built the
    way ``main.main()`` builds them before calling ``_write_structures``."""
    recipe = parse_removal_recipe(recipe_text, get_species_counts(structure))
    class_label = defect_class_label(recipe)
    parent_symmetry = build_parent_symmetry(structure, SYMPREC, MATCH_TOL)
    raw = generate_raw_removal_combinations(structure, recipe)
    unique, combo_to_hash, combo_to_canonical = keep_only_unique_combinations_by_hash(
        raw, structure=structure, recipe=recipe,
        symmetry_maps=list(parent_symmetry.maps), scaling=SCALING,
    )
    print(f"  Recipe: {recipe} | class label: {class_label} | "
          f"{len(parent_symmetry.maps)} symmetry operations | "
          f"raw combos: {len(raw)} | symmetry-unique: {len(unique)}")
    return recipe, class_label, raw, unique, combo_to_hash, combo_to_canonical


def _interactive_summary(recipe: dict[str, int], class_label: str, mode: str,
                         n_raw: int) -> dict:
    """The counters ``main.main()`` initialises before ``_write_structures``."""
    return {
        "input_file": str(POSCAR_PATH),
        "supercell_scaling": SCALING,
        "defect_recipe": recipe,
        "defect_class": class_label,
        "mode": mode,
        "sampling_seed": SAMPLING_SEED,
        "raw_combinations": n_raw,
        "base_structures_written": 0,
        "seed_structures_written": 0,
        "seed_structures_rejected_by_distance_filter": 0,
        "defect_local_soap_diversity_used": False,
        "soap_settings": None,
    }


def _csv_cell(value) -> str:
    """How ``csv.DictWriter`` renders a metadata value."""
    return "" if value is None else str(value)


def _max_displacement(a: Structure, b: Structure) -> tuple[float, list[int]]:
    """Largest minimum-image displacement (Å) between equally ordered structures
    and the indices of the atoms that moved by more than ``COORD_TOL_A``."""
    _require(len(a) == len(b), "structures to compare differ in atom count")
    _require([s.specie.symbol for s in a] == [s.specie.symbol for s in b],
             "structures to compare differ in species order")
    delta = a.frac_coords - b.frac_coords
    delta -= np.round(delta)
    shifts = np.linalg.norm(a.lattice.get_cartesian_coords(delta), axis=1)
    return float(shifts.max()), [int(i) for i in np.flatnonzero(shifts > COORD_TOL_A)]


def _check_rattled(seed: Structure, reference: Structure, row: dict, what: str) -> float:
    """A rattled copy differs from its unrattled structure, but no atom moved more than
    the amplitude and only listed atoms moved. Returns the largest displacement."""
    amplitude = row["max_random_displacement_A"]
    largest, moved = _max_displacement(seed, reference)
    _require(largest > COORD_TOL_A, f"{what} is identical to its unrattled structure")
    _require(largest <= amplitude + COORD_TOL_A,
             f"{what}: an atom moved {largest:.4f} Å > amplitude {amplitude:.4f} Å")
    _require(set(moved) <= set(row["perturbed_atom_indices"]),
             f"{what}: atoms moved that are not in perturbed_atom_indices")
    return largest


def _check_output_tree(output_dir: str, parent: Structure,
                       returned_records: Sequence | None = None
                       ) -> tuple[list[dict], dict[str, Structure], dict]:
    """Checks every generation output must pass.

    - metadata.csv/json, summary.json and report.json exist;
    - metadata.json equals the records the entry point returned (if given), and
      metadata.csv holds the same rows cell by cell;
    - report.json counts (total, written, per record_type) match metadata.json;
    - the structure folders are exactly the folders of the written records, each
      with a POSCAR and a ``<folder>.json`` sidecar equal to its metadata row;
    - every POSCAR is readable and has the parent composition minus the vacancies;
    - every written record passed the distance filter and carries the sampling seed.

    Returns (metadata rows, POSCAR structures by folder, summary).
    """
    for name in OUTPUT_FILES:
        _require(os.path.isfile(os.path.join(output_dir, name)), f"{name} is missing")
    rows: list[dict] = _load_json(os.path.join(output_dir, "metadata.json"))
    summary = _load_json(os.path.join(output_dir, "summary.json"))
    report = _load_json(os.path.join(output_dir, "report.json"))
    _require(len(rows) > 0, "metadata.json holds no records")

    if returned_records is not None:
        expected = json.loads(json.dumps([r.to_dict() for r in returned_records]))
        _require(expected == rows, "metadata.json differs from the returned records")

    with open(os.path.join(output_dir, "metadata.csv"), newline="",
              encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    _require(len(csv_rows) == len(rows),
             f"metadata.csv has {len(csv_rows)} rows, metadata.json {len(rows)}")
    all_keys = {key for row in rows for key in row}
    for index, (csv_row, row) in enumerate(zip(csv_rows, rows)):
        # the CSV has the union of all record types' columns; a column a record
        # type does not have stays empty
        _require(set(csv_row) == all_keys, f"metadata.csv row {index}: other columns")
        for key in all_keys:
            _require(csv_row[key] == _csv_cell(row.get(key)),
                     f"metadata.csv row {index}, {key}: {csv_row[key]!r} != "
                     f"{row.get(key)!r}")

    type_counts = Counter(row["record_type"] for row in rows)
    written = [row for row in rows if not row["record_type"].startswith("rejected_")]
    _require(report["total_records"] == len(rows), "report.json total_records is off")
    _require(report["written_records"] == len(written), "report.json written_records is off")
    _require(report["record_type_counts"] == dict(type_counts),
             f"report.json record_type_counts {report['record_type_counts']} != "
             f"{dict(type_counts)}")
    for row in rows:
        if row not in written:
            _require(row["poscar_file"] == "", "a rejected record names a POSCAR")
            _require(row["distance_filter_passed"] is False,
                     "a rejected record passed the distance filter")

    folders = [row["poscar_file"].rsplit("/", 1)[0] for row in written]
    _require(all(row["poscar_file"] == f"{folder}/POSCAR"
                 for row, folder in zip(written, folders)),
             "a poscar_file is not <folder>/POSCAR")
    _require(len(set(folders)) == len(folders), "two records share a folder")
    on_disk = {entry for entry in os.listdir(output_dir)
               if os.path.isdir(os.path.join(output_dir, entry))}
    _require(on_disk == set(folders),
             f"folders without a record: {sorted(on_disk - set(folders))}, records "
             f"without a folder: {sorted(set(folders) - on_disk)}")

    parent_counts = Counter(get_species_counts(parent))
    structures: dict[str, Structure] = {}
    for row, folder in zip(written, folders):
        folder_path = os.path.join(output_dir, folder)
        sidecar = os.path.join(folder_path, f"{folder}.json")
        _require(os.path.isfile(os.path.join(folder_path, "POSCAR")),
                 f"{folder}: POSCAR is missing")
        _require(os.path.isfile(sidecar), f"{folder}: sidecar JSON is missing")
        _require(_load_json(sidecar) == row, f"{folder}: sidecar differs from metadata.json")
        structure = Structure.from_file(os.path.join(folder_path, "POSCAR"))
        expected_counts = parent_counts - Counter(row["removed_species"])
        _require(len(structure) == len(parent) - row["n_removed_total"],
                 f"{folder}: {len(structure)} atoms, expected "
                 f"{len(parent) - row['n_removed_total']}")
        _require(Counter(get_species_counts(structure)) == expected_counts,
                 f"{folder}: composition {dict(get_species_counts(structure))}")
        _require(row["distance_filter_passed"] is True,
                 f"{folder}: written although the distance filter failed")
        _require(row["sampling_seed"] == SAMPLING_SEED, f"{folder}: sampling_seed missing")
        structures[folder] = structure

    print(f"  Output checked: {len(rows)} records ({len(written)} written, "
          f"{len(folders)} folders), {dict(type_counts)}")
    return rows, structures, summary


def _folder(row: dict) -> str:
    return row["poscar_file"].rsplit("/", 1)[0]


# ---------------------------------------------------------------------------
# Case 1 — Single Mg vacancy, unique mode
# ---------------------------------------------------------------------------

def case_1_single_mg_vacancy_unique(output_dir: str) -> dict:
    _section("Case 1: Single Mg vacancy — unique mode (main._write_structures)")
    parent = _load_parent()
    recipe, class_label, raw, unique, combo_to_hash, combo_to_canonical = (
        _unique_combos(parent, "Mg:1"))
    summary = _interactive_summary(recipe, class_label, "unique", len(raw))

    records = _write_structures(
        base_combos=list(unique), working_structure=parent,
        combo_to_hash=combo_to_hash, combo_to_canonical=combo_to_canonical,
        class_label=class_label, base_name="POSCAR", output_dir=output_dir,
        scaling=SCALING, mode="unique", write_base_structures=True,
        write_extxyz=False, seeds_per_base=0, perturb_radius=0.0,
        min_rattle=0.0, max_rattle=0.0, distance_scale=DISTANCE_SCALE,
        distance_floor=DISTANCE_FLOOR, sampling_seed=SAMPLING_SEED, summary=summary,
    )
    write_run_outputs(records, summary, output_dir)

    rows, _, summary = _check_output_tree(output_dir, parent, records)
    _require(len(unique) >= 1, "expected at least one unique Mg vacancy")
    _require([row["record_type"] for row in rows] == ["base"] * len(unique),
             "unique mode must write exactly one base record per unique combination")
    _require(summary["base_structures_written"] == len(unique),
             "summary base_structures_written is off")
    _require(summary["seed_structures_written"] == 0, "unique mode wrote seeds")
    _require([tuple(row["removed_indices"]) for row in rows] == list(unique),
             "records do not follow the unique combinations")
    _require(len({row["canonical_hash"] for row in rows}) == len(rows)
             and all(row["canonical_hash"] for row in rows),
             "unique combinations need distinct, non-empty canonical hashes")
    _require(all(row["removed_species"] == ["Mg"] for row in rows), "removed species")
    print("  Assertions passed.")
    return {"case": 1, "description": "Single Mg vacancy, unique mode",
            "raw_combos": len(raw), "unique_combos": len(unique),
            "base_structures_written": summary["base_structures_written"]}


# ---------------------------------------------------------------------------
# Case 2 — Single Se vacancy, seeded mode
# ---------------------------------------------------------------------------

def case_2_single_se_vacancy_seeded(output_dir: str) -> dict:
    _section("Case 2: Single Se vacancy — seeded mode (main._write_structures)")
    seeds_per_base = 4
    parent = _load_parent()
    recipe, class_label, raw, unique, combo_to_hash, combo_to_canonical = (
        _unique_combos(parent, "Se:1"))
    combos_to_run = list(unique[:1])  # one combination keeps the run quick
    summary = _interactive_summary(recipe, class_label, "seeded", len(raw))

    records = _write_structures(
        base_combos=combos_to_run, working_structure=parent,
        combo_to_hash=combo_to_hash, combo_to_canonical=combo_to_canonical,
        class_label=class_label, base_name="POSCAR", output_dir=output_dir,
        scaling=SCALING, mode="seeded", write_base_structures=True,
        write_extxyz=False, seeds_per_base=seeds_per_base,
        perturb_radius=PERTURB_RADIUS, min_rattle=MIN_RATTLE, max_rattle=MAX_RATTLE,
        distance_scale=DISTANCE_SCALE, distance_floor=DISTANCE_FLOOR,
        sampling_seed=SAMPLING_SEED, summary=summary,
    )
    write_run_outputs(records, summary, output_dir)

    rows, structures, summary = _check_output_tree(output_dir, parent, records)
    bases = [row for row in rows if row["record_type"] == "base"]
    seeds = [row for row in rows if row["record_type"] in {"seed", "rejected_seed"}]
    written_seeds = [row for row in seeds if row["record_type"] == "seed"]
    _require(len(bases) == 1 and len(bases) + len(seeds) == len(rows),
             "seeded mode: expected one base record plus seed records")
    _require(summary["base_structures_written"] == 1, "summary base count is off")
    _require(sorted(row["seed_index"] for row in seeds)
             == list(range(1, seeds_per_base + 1)),
             "every seed index 1..n must be tried exactly once")
    _require(summary["seed_structures_written"] == len(written_seeds)
             and summary["seed_structures_rejected_by_distance_filter"]
             == len(seeds) - len(written_seeds),
             "summary seed counters do not match the records")
    _require(len(written_seeds) > 0, "expected at least one written seed")
    amplitudes = np.linspace(MIN_RATTLE, MAX_RATTLE, seeds_per_base)
    base = structures[_folder(bases[0])]
    largest = []
    for row in seeds:
        _require(abs(row["max_random_displacement_A"] - amplitudes[row["seed_index"] - 1])
                 < 1e-12, f"seed {row['seed_index']}: wrong amplitude")
        _require(row["removed_indices"] == bases[0]["removed_indices"],
                 "a seed has other vacancies than its base")
    for row in written_seeds:
        largest.append(_check_rattled(structures[_folder(row)], base, row,
                                      f"seed {row['seed_index']}"))
        print(f"  Seed {row['seed_index']}: amplitude "
              f"{row['max_random_displacement_A']:.4f} Å, largest displacement "
              f"{largest[-1]:.4f} Å")
    _require(len({round(x, 6) for x in largest}) == len(largest),
             "two seeds have the same largest displacement (same random stream?)")
    print("  Assertions passed.")
    return {"case": 2, "description": "Single Se vacancy, seeded mode",
            "unique_combos": len(unique), "combos_processed": len(combos_to_run),
            "seeds_written": len(written_seeds),
            "seeds_rejected": len(seeds) - len(written_seeds)}


# ---------------------------------------------------------------------------
# Case 3 — Single Mg vacancy, migration mode through the .inp runner
# ---------------------------------------------------------------------------

_MIGRATION_INP = """\
[structure]
poscar_file = {poscar}
symprec     = {symprec}
match_tol   = {match_tol}

[defect]
recipe = Mg:1

[migration]
target_family    = direct
hop_cutoff       = 6.0
max_candidates   = 4
max_assignments  = 2
path_images      = {path_images}
saddle_shift     = 0.15
both_saddle_sides = false
sampling_seed    = {seed}
seeds_per_image  = {seeds_per_image}
rattle_all       = true
perturb_radius   = {radius}
min_rattle       = {min_rattle}
max_rattle       = {max_rattle}
distance_scale   = {scale}
distance_floor   = {floor}

[output]
output_dir            = {output_dir}
write_base_structures = true
write_extxyz          = false
"""


def _image_type(image_index: int, n_images: int) -> str:
    if image_index == 0:
        return "path_start"
    if image_index == n_images - 1:
        return "path_end"
    if abs(image_index / (n_images - 1) - 0.5) < 1e-9:
        return "path_saddle"
    return "path_image"


def _nearest_atom_distance(structure: Structure, frac_coords: Sequence[float]) -> float:
    delta = structure.frac_coords - np.asarray(frac_coords)
    delta -= np.round(delta)
    return float(np.linalg.norm(structure.lattice.get_cartesian_coords(delta), axis=1).min())


def case_3_single_mg_vacancy_migration(work_dir: str) -> dict:
    _section("Case 3: Single Mg vacancy — migration mode "
             "(migration_runner.run_migration_from_config)")
    path_images, seeds_per_image = 5, 3
    parent = _load_parent()
    output_dir = os.path.join(work_dir, "output")
    inp = os.path.join(work_dir, "run.inp")
    with open(inp, "w", encoding="utf-8") as handle:
        handle.write(_MIGRATION_INP.format(
            poscar=POSCAR_PATH, symprec=SYMPREC, match_tol=MATCH_TOL,
            path_images=path_images, seed=SAMPLING_SEED, seeds_per_image=seeds_per_image,
            radius=PERTURB_RADIUS, min_rattle=MIN_RATTLE, max_rattle=MAX_RATTLE,
            scale=DISTANCE_SCALE, floor=DISTANCE_FLOOR, output_dir=output_dir))

    run_migration_from_config(inp)

    reference = os.path.join(output_dir, BASE_STRUCTURE_FILE)
    _require(os.path.isfile(reference), f"{BASE_STRUCTURE_FILE} is missing")
    _require(len(Structure.from_file(reference)) == len(parent),
             f"{BASE_STRUCTURE_FILE} is not the defect-free cell")
    os.remove(reference)  # the folder check below expects only structure folders
    rows, structures, summary = _check_output_tree(output_dir, parent)

    bases = [row for row in rows if row["record_type"] == "base"]
    images = [row for row in rows if row["record_type"] in
              {"path_start", "path_image", "path_saddle", "path_end"}]
    seeds = [row for row in rows if row["record_type"].endswith("_seed")]
    written_seeds = [row for row in seeds if not row["record_type"].startswith("rejected_")]
    _require(len(bases) == summary["unique_combinations"] == 1,
             "expected one base structure for the one unique Mg vacancy")
    _require(len(bases) + len(images) + len(seeds) == len(rows),
             f"unexpected record types {sorted({r['record_type'] for r in rows})}")
    _require(len(images) > 0, "expected at least one migration image")
    _require(len(written_seeds) > 0, "expected migration seeds (build_migration_seed_record)")

    # Summary counters agree with the records
    _require(summary["migration_path_images_written"] == len(images),
             "summary migration_path_images_written is off")
    _require(summary["migration_seed_structures_written"] == len(written_seeds),
             "summary migration_seed_structures_written is off")
    _require(summary["migration_seed_structures_rejected"]
             == len(seeds) - len(written_seeds),
             "summary migration_seed_structures_rejected is off")
    _require(len(seeds) == len(images) * seeds_per_image,
             f"{len(seeds)} seed records for {len(images)} images x {seeds_per_image}")

    # Paths: complete, ordered images with consistent indices and fractions
    base = bases[0]
    base_structure = structures[_folder(base)]
    vacancy_frac = base["removed_frac_coords"][0]
    fractions = np.linspace(0.0, 1.0, path_images)
    paths: dict[tuple, list[dict]] = {}
    for row in images:
        key = (row["migration_target_family"], row["path_index"], row["saddle_sign"])
        paths.setdefault(key, []).append(row)
    _require(sorted(k[1] for k in paths) == list(range(1, len(paths) + 1)),
             f"path indices {sorted(k[1] for k in paths)} are not 1..n")
    _require(len(paths) == summary["migration_assignments_kept"],
             "one path per kept assignment expected")
    for key, path in paths.items():
        label = f"{key[0]} path {key[1]}"
        _require(key[0] == "direct", f"{label}: target family is not direct")
        _require(sorted(r["image_index"] for r in path) == list(range(path_images)),
                 f"{label}: image indices are not 0..{path_images - 1}")
        path.sort(key=lambda r: r["image_index"])
        _require(len({tuple(r["migration_source_indices"]) for r in path}) == 1
                 and all(r["migration_vacancy_indices"] == base["removed_indices"]
                         for r in path),
                 f"{label}: source/vacancy indices change along the path")
        for row in path:
            i = row["image_index"]
            _require(abs(row["path_fraction"] - fractions[i]) < 1e-9,
                     f"{label} image {i}: path_fraction {row['path_fraction']}")
            _require(row["record_type"] == _image_type(i, path_images),
                     f"{label} image {i}: record_type {row['record_type']}")
            _require(row["removed_indices"] == base["removed_indices"]
                     and row["canonical_hash"] == base["canonical_hash"],
                     f"{label} image {i}: other combination than its base")
        start, end = structures[_folder(path[0])], structures[_folder(path[-1])]
        _require(_max_displacement(start, base_structure)[0] <= COORD_TOL_A,
                 f"{label}: the start image is not the base structure")
        _require(_nearest_atom_distance(start, vacancy_frac) > 1.0,
                 f"{label}: the vacancy site is occupied at the start")
        _require(_nearest_atom_distance(end, vacancy_frac) <= COORD_TOL_A,
                 f"{label}: the end image does not fill the vacancy site")
        for a, b in pairwise(path):
            _require(_max_displacement(structures[_folder(a)],
                                       structures[_folder(b)])[0] > 0.1,
                     f"{label}: images {a['image_index']} and {b['image_index']} "
                     "are (nearly) identical")
        print(f"  {label}: {path_images} images, source "
              f"{path[0]['migration_source_indices']} -> vacancy "
              f"{path[0]['migration_vacancy_indices']}")

    # Seeds: one set per image, amplitudes in order, rattled copies of their image
    by_image = {(r["migration_target_family"], r["path_index"], r["saddle_sign"],
                 r["image_index"]): r for r in images}
    amplitudes = np.linspace(MIN_RATTLE, MAX_RATTLE, seeds_per_image)
    seed_sets: dict[tuple, list[int]] = {}
    for row in seeds:
        key = (row["migration_target_family"], row["path_index"], row["saddle_sign"],
               row["image_index"])
        _require(key in by_image, f"seed {row['poscar_file']} has no image")
        image = by_image[key]
        _require(row["record_type"].removeprefix("rejected_")
                 == image["record_type"] + "_seed",
                 f"seed record_type {row['record_type']} for a {image['record_type']}")
        _require(abs(row["max_random_displacement_A"] - amplitudes[row["seed_index"] - 1])
                 < 1e-12, f"seed {row['seed_index']} of {key}: wrong amplitude")
        _require(row["path_fraction"] == image["path_fraction"]
                 and row["migration_source_indices"] == image["migration_source_indices"],
                 f"seed of {key}: path fields differ from its image")
        seed_sets.setdefault(key, []).append(row["seed_index"])
        if row in written_seeds:
            _require(_folder(row).startswith(_folder(image) + "_seed"),
                     f"seed folder {_folder(row)} is not named after its image")
            _check_rattled(structures[_folder(row)], structures[_folder(image)], row,
                           f"seed {_folder(row)}")
    _require(set(seed_sets) == set(by_image)
             and all(sorted(v) == list(range(1, seeds_per_image + 1))
                     for v in seed_sets.values()),
             "every image needs seed indices 1..n exactly once")
    print("  Assertions passed.")
    return {"case": 3,
            "description": "Single Mg vacancy, migration mode with rattled seeds per image",
            "unique_combos": summary["unique_combinations"], "paths": len(paths),
            "path_images_written": len(images), "seeds_per_image": seeds_per_image,
            "seeds_written": len(written_seeds),
            "seeds_rejected": len(seeds) - len(written_seeds)}


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main() -> int:
    cases = (
        ("case1_Mg1_unique", case_1_single_mg_vacancy_unique),
        ("case2_Se1_seeded", case_2_single_se_vacancy_seeded),
        ("case3_Mg1_migration", case_3_single_mg_vacancy_migration),
    )
    results = []
    with tempfile.TemporaryDirectory(prefix="vacancy_sim_") as root:
        print(f"\nSimulation output directory: {root}")
        for name, case in cases:
            case_dir = os.path.join(root, name)
            os.makedirs(case_dir)
            started = time.perf_counter()
            try:
                result = case(case_dir)
            except Exception as exc:
                print(f"\nFAILED: {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
                raise
            result["runtime_s"] = round(time.perf_counter() - started, 1)
            results.append(result)

    _section("Simulation complete — summary")
    for result in results:
        print(f"  Case {result['case']}: {result['description']}")
        for key, value in result.items():
            if key not in ("case", "description"):
                print(f"    {key}: {value}")
    print("\nAll 3 simulation cases completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
