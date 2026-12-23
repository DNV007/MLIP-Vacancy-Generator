"""Migration-path runner driven by a .inp configuration file.

Usage
-----
    python -m vacancy_generator.migration_runner generate_migration_images.inp

All parameters are read from the INI-style input file.  No interactive
prompts are issued.  Only the migration-path workflow is supported here;
use ``python -m vacancy_generator`` for the full interactive workflow.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

from pymatgen.core import Structure

from .config import MigrationRunConfig
from .dft_input_check import DftInputError, check_dft_inputs, check_written_structures
from .file_input_package import load_single_point_inputs
from .io import (
    ensure_directory,
    save_json,
    save_metadata_csv,
    write_poscar,
)
from .main import _write_migration_paths
from .recipe import (
    defect_class_label,
    generate_raw_removal_combinations,
    parse_removal_recipe,
)
from .reporting import build_dataset_report, describe_output_summary
from .single_point_inputs import INCAR_NAME, KPOINTS_NAME, POTCAR_NAME
from .structure_utils import (
    get_species_counts,
    print_equivalent_site_groups,
    print_space_group_info,
    print_species_counts,
    propose_supercell_scaling,
)
from .symmetry import (
    build_parent_symmetry_maps,
    keep_only_unique_combinations_by_hash,
)

# The defect-free working cell (the supercell if one was built). Written into the
# output directory itself, not a subfolder, so it is never taken for a structure.
BASE_STRUCTURE_FILE = "base_structure.vasp"

# Files staging writes into the output directory (single_point_inputs.SinglePointInputs).
_STAGED_FILES = (INCAR_NAME, POTCAR_NAME, KPOINTS_NAME)


def check_output_dir_unused(output_dir: str) -> None:
    """
    FileExistsError if *output_dir* already holds structure folders (a subfolder with a
    POSCAR or <name>.json) or staged DFT files. Used with [dft_setup] or [database]:
    a leftover folder would be staged, checked or registered with the new run, and a
    leftover KPOINTS would stay linked although the new inputs have none.
    """
    if not os.path.isdir(output_dir):
        return
    found = []
    for entry in sorted(os.listdir(output_dir)):
        path = os.path.join(output_dir, entry)
        if os.path.isdir(path) and (
                os.path.isfile(os.path.join(path, "POSCAR"))
                or os.path.isfile(os.path.join(path, f"{entry}.json"))):
            found.append(f"{entry}/")
        elif entry in _STAGED_FILES and os.path.lexists(path):
            found.append(entry)
    if found:
        shown = ", ".join(found[:5]) + (f", and {len(found) - 5} more" if len(found) > 5
                                        else "")
        raise FileExistsError(
            f"The output directory {output_dir} already holds structure folders or "
            f"staged DFT files ({shown}). Use a fresh output_dir (or remove the old "
            "one), so that no leftover is staged, checked or entered in the database."
        )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_migration_from_config(config_path: str) -> None:
    """Run the migration-path pipeline using parameters from *config_path*."""
    run_config = MigrationRunConfig.from_inp_file(config_path)
    # Loaded before anything is written, so missing files abort the run early.
    single_point_inputs = None
    if run_config.dft_setup is not None:
        single_point_inputs = load_single_point_inputs(run_config.dft_setup.input_dir)
    database = run_config.database
    if database is not None:
        # Imported only here: the database part needs h5py, the generator does not.
        from .ml_database.register import check_set_name_available

        # A taken set name aborts the run before anything is written.
        check_set_name_available(database.db_path, database.set_name)

    poscar_file = run_config.poscar_file
    symprec = run_config.symprec
    match_tol = run_config.match_tol
    use_supercell = run_config.use_supercell
    min_length = run_config.min_length
    max_atoms = run_config.max_atoms
    recipe_text = run_config.recipe_text
    target_family_mode = run_config.target_family_mode
    hop_cutoff = run_config.hop_cutoff
    max_candidates = run_config.max_candidates
    max_assignments = run_config.max_assignments
    path_images = run_config.path_images
    saddle_shift = run_config.saddle_shift
    both_saddle_sides = run_config.both_saddle_sides
    seeds_per_image = run_config.seeds_per_image
    rattle_all = run_config.rattle_all
    perturb_radius = run_config.perturb_radius
    min_rattle = run_config.min_rattle
    max_rattle = run_config.max_rattle
    distance_scale = run_config.distance_scale
    distance_floor = run_config.distance_floor
    sampling_seed = run_config.sampling_seed
    write_base_structures = run_config.write_base_structures
    write_extxyz = run_config.write_extxyz
    output_dir_raw = run_config.output_dir_raw

    # -- Load structure ------------------------------------------------------
    print(f"\nReading structure from: {poscar_file}")
    try:
        parent_structure = Structure.from_file(poscar_file)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read structure from '{poscar_file}': {exc}"
        ) from exc
    print_species_counts(parent_structure)

    # -- Supercell -----------------------------------------------------------
    scaling: Tuple[int, int, int]
    if use_supercell:
        scaling = propose_supercell_scaling(
            parent_structure,
            min_lattice_length=min_length,
            max_atoms=max_atoms,
        )
        working_structure = parent_structure.copy()
        working_structure.make_supercell(scaling)
        print(
            f"Supercell {scaling}: {len(parent_structure)} -> "
            f"{len(working_structure)} atoms"
        )
    else:
        working_structure = parent_structure
        scaling = (1, 1, 1)

    print_space_group_info(working_structure, symprec)
    print_equivalent_site_groups(working_structure, symprec)

    # -- Defect recipe -------------------------------------------------------
    available = get_species_counts(working_structure)
    recipe = parse_removal_recipe(recipe_text, available)
    class_label = defect_class_label(recipe)
    print(f"\nDefect recipe: {recipe}  |  Class label: {class_label}")

    # -- Check of the DFT inputs (before anything is written) -----------------
    if single_point_inputs is not None:
        for warning in check_dft_inputs(single_point_inputs, working_structure, recipe):
            print(f"WARNING: {warning}")
        print("DFT inputs checked against the structure and the recipe.")

    # -- Symmetry and unique combos ------------------------------------------
    print("Building symmetry maps …")
    symmetry_maps = build_parent_symmetry_maps(working_structure, symprec, match_tol)

    raw_combos = generate_raw_removal_combinations(working_structure, recipe)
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
        f"Raw combos: {len(raw_combos)}  |  "
        f"Symmetry-unique: {len(unique_combos)}"
    )

    # -- Output directory ----------------------------------------------------
    base_name = os.path.splitext(os.path.basename(poscar_file))[0]
    output_dir = output_dir_raw or f"{base_name}_{class_label}_migration_dataset"
    if single_point_inputs is not None or database is not None:
        check_output_dir_unused(output_dir)
    if database is not None:
        from .ml_database.register import check_not_registered

        check_not_registered(output_dir)
    ensure_directory(output_dir)
    print(f"Output directory: {output_dir}")
    write_poscar(working_structure, os.path.join(output_dir, BASE_STRUCTURE_FILE))

    # -- Summary skeleton ----------------------------------------------------
    summary: dict = {
        "config_file": os.path.abspath(config_path),
        "input_file": poscar_file,
        "poscar_file_abs": os.path.abspath(poscar_file),
        "dft_input_dir": (
            os.path.abspath(run_config.dft_setup.input_dir)
            if run_config.dft_setup is not None else None
        ),
        "supercell_scaling": list(scaling),
        "symprec": symprec,
        "site_match_tolerance": match_tol,
        "defect_recipe": recipe,
        "defect_class": class_label,
        "mode": "migration",
        "raw_combinations": len(raw_combos),
        "unique_combinations": len(unique_combos),
        "base_structures_written": 0,
        "migration_hop_cutoff_A": hop_cutoff,
        "migration_max_candidates_per_vacancy": max_candidates,
        "migration_max_assignments_per_combo": max_assignments,
        "migration_path_images": path_images,
        "migration_saddle_shift_A": saddle_shift,
        "migration_write_both_sides": both_saddle_sides,
        "migration_target_family_mode": target_family_mode,
        "migration_seeds_per_image": seeds_per_image,
        "migration_rattle_all": rattle_all,
        "migration_assignments_enumerated": 0,
        "migration_path_images_written": 0,
        "migration_path_families_written": 0,
        "migration_seed_structures_written": 0,
        "migration_seed_structures_rejected": 0,
    }

    # -- Run migration pipeline ----------------------------------------------
    print("\nGenerating migration paths …")
    metadata_records = _write_migration_paths(
        base_combos=unique_combos,
        working_structure=working_structure,
        combo_to_hash=combo_to_hash,
        raw_combo_to_hash={},
        combo_to_canonical=combo_to_canonical,
        class_label=class_label,
        base_name=base_name,
        output_dir=output_dir,
        scaling=scaling,
        write_base_structures=write_base_structures,
        write_extxyz=write_extxyz,
        path_images=path_images,
        saddle_shift=saddle_shift,
        write_both_saddle_sides=both_saddle_sides,
        target_family_mode=target_family_mode,
        hop_cutoff=hop_cutoff,
        max_candidates_per_vacancy=max_candidates,
        max_assignments_per_combo=max_assignments,
        seeds_per_image=seeds_per_image,
        perturb_radius=perturb_radius,
        min_rattle=min_rattle,
        max_rattle=max_rattle,
        distance_scale=distance_scale,
        distance_floor=distance_floor,
        sampling_seed=sampling_seed,
        summary=summary,
        rattle_all=rattle_all,
    )

    # -- Stage shared single-point inputs --------------------------------------
    if single_point_inputs is not None:
        # Every written POSCAR, before staging and registration: a failure leaves the
        # structures for inspection, but nothing that could be submitted.
        n_checked = check_written_structures(single_point_inputs, output_dir)
        print(f"\nDFT inputs checked against {n_checked} written POSCAR(s).")
        print("\nStaging single-point inputs …")
        single_point_inputs.stage(output_dir)
        summary["dft_setup_staged"] = True
    else:
        summary["dft_setup_staged"] = False

    # -- Save outputs --------------------------------------------------------
    metadata_csv_path = os.path.join(output_dir, "metadata.csv")
    metadata_json_path = os.path.join(output_dir, "metadata.json")
    summary_json_path = os.path.join(output_dir, "summary.json")
    report_json_path = os.path.join(output_dir, "report.json")

    save_metadata_csv(metadata_records, metadata_csv_path)
    save_json(metadata_records, metadata_json_path)
    save_json(summary, summary_json_path)

    report = build_dataset_report(metadata_records, summary)
    save_json(report, report_json_path)

    describe_output_summary(metadata_records)
    print(f"\nMetadata  : {metadata_csv_path}")
    print(f"Summary   : {summary_json_path}")
    print(f"Report    : {report_json_path}")

    # -- Enter the run into the ML database (last, so it sees the finished tree) --
    if database is not None:
        from .ml_database.register import register_output_dir

        set_id = register_output_dir(
            output_dir,
            db_path=database.db_path,
            set_name=database.set_name,
            author=database.author,
            description=database.description,
        )
        print(f"Database  : {os.path.abspath(database.db_path)} "
              f"(training set {set_id}, '{database.set_name}')")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m vacancy_generator.migration_runner <config.inp>")
        sys.exit(1)
    try:
        run_migration_from_config(sys.argv[1])
    except (DftInputError, FileExistsError, FileNotFoundError, NotADirectoryError,
            ValueError) as exc:
        # Problems of the inputs (DFT check, reused output_dir, [dft_setup] files,
        # values in the .inp file): a message, not a traceback.
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
