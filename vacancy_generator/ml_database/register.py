"""
Enter one generator output tree into the ML tables: one ml_training_sets row (one
training set = one generator run) and one ml_training_configuration row per
structure folder, all in one transaction.

    python -m vacancy_generator.ml_database.register <output_dir> \\
        --db-path /home/user/ml.db --set-name MgSc2Se4_Mg1_migration --author "A. B."

migration_runner calls register_output_dir itself at the end of a run when the .inp
has `[database] enabled = true`. The database is created from standalone_database/
if the file does not exist yet.

The output tree is read as the runner writes it:
  summary.json             run parameters -> generation_parameters
  base_structure.vasp      the defect-free working cell -> base_structure_hdf5
  <sub>/<sub>.json         generation metadata of one structure (folders without this
                           sidecar are skipped, as in dft_extraction/runner.py)
  <sub>/POSCAR             the structure VASP computes -> structure_hdf5
Every configuration starts as 'pending' with calculation_dir = the resolved folder.
At the end <output_dir>/ml_database.json records the database path and the set id;
collect_result finds the database through it.

Column mapping: documentation/database_decisions.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from pymatgen.core import Structure

from ..io import BASE_STRUCTURE_FILE
from ..structure_hash import structure_hash
from .arrays import structure_to_hdf5_bytes
from .db_interface import (
    ConfigurationSpec,
    TrainingSetSpec,
    VASPDBError,
    check_database,
    create_database,
    create_training_set_with_configurations,
    set_name_exists,
)
from .logging_setup import setup_logging

log = logging.getLogger(__name__)

SUMMARY_JSON = "summary.json"
POSCAR = "POSCAR"
ML_DATABASE_JSON = "ml_database.json"


# ── Checks before anything is written ────────────────────────────────────────

def check_set_name_available(db_path: str | Path, set_name: str) -> None:
    """
    Raise VASPDBError if the database exists and the set name is taken (or the
    database is unusable). A database that does not exist yet is fine: it is created
    at registration.
    """
    if not Path(db_path).exists():
        return
    check_database(db_path)
    if set_name_exists(db_path, set_name):
        raise VASPDBError(f"Training set name {set_name!r} is already taken in {db_path} "
                          "— choose another set_name (a new run is always a new set)")


def check_not_registered(output_dir: str | Path) -> None:
    """Raise VASPDBError if output_dir already holds ml_database.json."""
    marker = Path(output_dir) / ML_DATABASE_JSON
    if marker.exists():
        raise VASPDBError(f"{output_dir} is already registered ({marker} exists) — "
                          "a new run needs a new output directory")


# ── Reading the output tree ───────────────────────────────────────────────────

def find_structure_dirs(output_dir: Path) -> list[tuple[Path, Path]]:
    """
    (structure_dir, sidecar) pairs: every immediate subdirectory holding
    <name>/<name>.json, sorted by name. Same rule as dft_extraction/runner.py.
    """
    pairs = []
    for sub in sorted(p for p in output_dir.iterdir() if p.is_dir()):
        sidecar = sub / f"{sub.name}.json"
        if sidecar.is_file():
            pairs.append((sub, sidecar))
    return pairs


def _load_json(path: Path) -> Any:
    """The JSON content of path; ValueError if it is not valid JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")  # noqa: TRY004
    return data


def _int_list(values: Any) -> tuple[int, ...] | None:
    return None if values is None else tuple(int(v) for v in values)


def _rattling_seed(meta: dict[str, Any], sampling_seed: int | None) -> tuple[int, ...] | None:
    """
    [sampling_seed, combo_index, path_index, image_index, seed_index] of a rattled
    path image (the SeedSequence of main._write_migration_paths), else None. None as
    well if a part is missing (sidecars written before sampling_seed / image_index
    were added to them).
    """
    if meta.get("seed_index") is None or meta.get("migration_target_family") is None:
        return None
    parts = [sampling_seed, meta.get("combo_index"), meta.get("path_index"),
             meta.get("image_index"), meta.get("seed_index")]
    if any(p is None for p in parts):
        return None
    return tuple(int(p) for p in parts)


def read_poscar(structure_dir: Path) -> Structure:
    """The POSCAR of a structure folder (the structure VASP computes)."""
    poscar = structure_dir / POSCAR
    if not poscar.is_file():
        raise FileNotFoundError(f"No {POSCAR} in structure folder {structure_dir}")
    return Structure.from_file(str(poscar))


# ConfigurationSpec field -> sidecar key, for structures on a migration path
# (the columns stay NULL for structures that are not on a path).
_PATH_COLUMNS: dict[str, str] = {
    "path_family": "migration_target_family",
    "path_index": "path_index",
    "image_index": "image_index",
    "path_fraction": "path_fraction",
    "saddle_sign": "saddle_sign",
    "symmetry_multiplicity": "symmetry_multiplicity",
}


def _path_fields(meta: dict[str, Any]) -> dict[str, Any]:
    """The path columns of a structure: from the sidecar on a path, else all None."""
    on_path = meta.get("migration_target_family") is not None
    fields = {col: meta.get(key) if on_path else None for col, key in _PATH_COLUMNS.items()}
    fields["moving_atoms"] = (_int_list(meta.get("migration_source_indices"))
                              if on_path else None)
    return fields


def configuration_spec(
    structure_dir: Path, structure: Structure, meta: dict[str, Any],
    sampling_seed: int | None,
) -> ConfigurationSpec:
    """
    One ml_training_configuration row from a structure folder and its sidecar.
    sampling_seed is the run's seed from summary.json, used if the sidecar has none.
    """
    topology = meta.get("vacancy_topology")
    if meta.get("sampling_seed") is not None:
        sampling_seed = int(meta["sampling_seed"])
    return ConfigurationSpec(
        structure_hdf5=structure_to_hdf5_bytes(structure),
        structure_hash=structure_hash(structure),
        calculation_dir=str(structure_dir.resolve()),
        cell_formula=structure.composition.formula.replace(" ", ""),
        defect_category=f"vacancy_{topology}" if topology else None,
        # The generator's label ("Mg1" = one Mg removed); whether it should number
        # inequivalent sites instead is open (todo/numerical_core.md, point 10).
        defect_site=meta.get("defect_class") or None,
        symmetry_hash=meta.get("canonical_hash") or None,
        actual_defect_sites=_int_list(meta.get("removed_indices")),
        # Column means a standard deviation, the generator uses a maximum
        # displacement (open point in todo/database.md): left empty.
        applied_rattling=None,
        **_path_fields(meta),
        rattling_seed=_rattling_seed(meta, sampling_seed),
        sampling_seed=sampling_seed,
        status="pending",
        notes=meta.get("notes") or None,
    )


def _defect_species(summary: dict[str, Any]) -> str | None:
    recipe = summary.get("defect_recipe") or {}
    return "+".join(sorted(recipe)) or None


def read_base_structure(output_dir: Path) -> Structure:
    base_file = output_dir / BASE_STRUCTURE_FILE
    if not base_file.is_file():
        raise FileNotFoundError(
            f"{base_file} missing — it is written by migration_runner; regenerate the "
            "run with the current version of the generator")
    return Structure.from_file(str(base_file))


# Counters of summary.json that together give the number of structure folders.
_WRITTEN_COUNTERS = ("base_structures_written", "migration_path_images_written",
                     "migration_seed_structures_written")
_METADATA_JSON = "metadata.json"


def _run_folder_names(output_dir: Path) -> set[str] | None:
    """Structure folders this run wrote, from metadata.json (None without it)."""
    path = output_dir / _METADATA_JSON
    if not path.is_file():
        return None
    records = _load_json(path)
    return {Path(r["poscar_file"]).parts[0] for r in records
            if isinstance(r, dict) and r.get("poscar_file")}


def _check_folder_names(output_dir: Path, summary: dict[str, Any],
                        folders: list[tuple[Path, Structure, dict[str, Any]]]) -> None:
    """The folders must be those of metadata.json (when present) and as many as the
    written-structure counters of summary.json."""
    missing = [key for key in _WRITTEN_COUNTERS if key not in summary]
    if missing:
        raise VASPDBError(f"summary.json in {output_dir} lacks {', '.join(missing)} — "
                          "not an output of migration_runner")
    expected = sum(int(summary[key]) for key in _WRITTEN_COUNTERS)
    names = {sub.name for sub, _, _ in folders}
    run_names = _run_folder_names(output_dir)
    if run_names is not None and names != run_names:
        stale, absent = sorted(names - run_names), sorted(run_names - names)
        raise VASPDBError(
            f"Structure folders in {output_dir} do not match this run's metadata.json: "
            f"not from this run (stale?): {stale or 'none'}; missing: {absent or 'none'}"
            " — use a fresh output directory; nothing written")
    if len(folders) != expected:
        raise VASPDBError(
            f"{len(folders)} structure folders in {output_dir}, but summary.json counts "
            f"{expected} ({' + '.join(f'{k} {summary[k]}' for k in _WRITTEN_COUNTERS)})"
            " — stale folders of an earlier run? Use a fresh output directory; "
            "nothing written")


def _check_atom_counts(base: Structure,
                       folders: list[tuple[Path, Structure, dict[str, Any]]]) -> None:
    """Each structure must have len(base) minus its removed sites atoms."""
    wrong = []
    for sub, structure, meta in folders:
        n_expected = len(base) - len(meta.get("removed_indices") or [])
        if len(structure) != n_expected:
            wrong.append(f"{sub.name} ({len(structure)} atoms, expected {n_expected})")
    if wrong:
        raise VASPDBError(
            f"Structures that do not fit {BASE_STRUCTURE_FILE} ({len(base)} atoms minus "
            f"the removed sites): {', '.join(wrong)} — nothing written")


def _check_sampling_seeds(summary: dict[str, Any],
                          folders: list[tuple[Path, Structure, dict[str, Any]]]) -> None:
    """A sidecar's sampling_seed (if it has one) must equal that of summary.json."""
    run_seed = summary.get("sampling_seed")
    other_seed = sorted(
        f"{sub.name} ({meta['sampling_seed']})" for sub, _, meta in folders
        if meta.get("sampling_seed") is not None and meta["sampling_seed"] != run_seed
    )
    if other_seed:
        raise VASPDBError(
            f"Structures whose sampling_seed differs from summary.json's ({run_seed}): "
            f"{', '.join(other_seed)} — not from this run (stale?); use a fresh output "
            "directory; nothing written")


def check_tree_consistency(
    output_dir: Path, summary: dict[str, Any], base: Structure,
    folders: list[tuple[Path, Structure, dict[str, Any]]],
) -> None:
    """
    Raise VASPDBError if the structure folders are not exactly those of this run, e.g.
    stale folders of an earlier run in a reused output directory, which would be
    entered against the wrong base structure:
      - their number must equal the written-structure counters of summary.json, and
        their names those of metadata.json (when present);
      - each structure must have len(base) minus its removed sites atoms;
      - a sidecar's sampling_seed (if it has one) must equal that of summary.json.
    """
    _check_folder_names(output_dir, summary, folders)
    _check_atom_counts(base, folders)
    _check_sampling_seeds(summary, folders)


def training_set_spec(
    output_dir: Path, summary: dict[str, Any], n_configurations: int, *,
    base_structure: Structure, set_name: str, author: str, description: str | None,
) -> TrainingSetSpec:
    base_source = summary.get("poscar_file_abs")
    if base_source is None:
        log.warning("summary.json has no poscar_file_abs — base_structure_source left empty")
    return TrainingSetSpec(
        set_name=set_name,
        author=author,
        description=description,
        dft_input_dir=summary.get("dft_input_dir"),
        base_structure_source=base_source,
        base_structure_hdf5=structure_to_hdf5_bytes(base_structure),
        defect_study=True,
        defect_type="vacancy",
        defect_species=_defect_species(summary),
        generation_method=summary.get("mode") or "migration",
        generation_parameters=json.dumps(summary),
        target_n_structures=n_configurations,
        actual_n_structures=n_configurations,
        status="calculating",
    )


# ── Registration ──────────────────────────────────────────────────────────────

def register_output_dir(
    output_dir: str | Path,
    *,
    db_path: str | Path,
    set_name: str,
    author: str,
    description: str | None = None,
) -> int:
    """
    Enter the output tree as one new training set; returns its MLTrainingSetId.

    Everything is read and converted first, then written in one transaction, then
    ml_database.json is written. A tree that is already registered, a taken
    set_name, structure folders that are not exactly those of this run
    (check_tree_consistency) or an already entered calculation folder raise
    VASPDBError and write nothing; a missing file raises FileNotFoundError, unusable metadata ValueError.
    """
    output_dir = Path(output_dir).resolve()
    db_path = Path(db_path).resolve()
    if not set_name.strip() or not author.strip():
        raise ValueError("set_name and author must not be empty")
    if not output_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {output_dir}")
    check_not_registered(output_dir)
    check_set_name_available(db_path, set_name)

    summary_path = output_dir / SUMMARY_JSON
    if not summary_path.is_file():
        raise FileNotFoundError(f"{summary_path} missing — not a generator output tree?")
    summary = _read_json(summary_path)
    sampling_seed = summary.get("sampling_seed")   # sidecar value preferred (configuration_spec)

    pairs = find_structure_dirs(output_dir)
    if not pairs:
        raise ValueError(f"No structure folders (<name>/<name>.json) in {output_dir}")
    base = read_base_structure(output_dir)
    folders = [(sub, read_poscar(sub), _read_json(sidecar)) for sub, sidecar in pairs]
    check_tree_consistency(output_dir, summary, base, folders)
    configurations = [configuration_spec(sub, structure, meta, sampling_seed)
                      for sub, structure, meta in folders]
    training_set = training_set_spec(output_dir, summary, len(configurations),
                                     base_structure=base, set_name=set_name,
                                     author=author, description=description)

    if db_path.exists():
        check_database(db_path)
    else:
        create_database(db_path)
        log.info("New database %s created", db_path)
    set_id = create_training_set_with_configurations(db_path, training_set, configurations)

    marker = {"db_path": str(db_path), "MLTrainingSetId": set_id}
    (output_dir / ML_DATABASE_JSON).write_text(json.dumps(marker, indent=2) + "\n",
                                               encoding="utf-8")
    log.info("Registered %s as training set %d (%r, %d configurations) in %s",
             output_dir, set_id, set_name, len(configurations), db_path)
    return set_id


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser(
        prog="python -m vacancy_generator.ml_database.register",
        description="Enter a generator output directory as a new training set",
    )
    parser.add_argument("output_dir")
    parser.add_argument("--db-path",     required=True)
    parser.add_argument("--set-name",    required=True)
    parser.add_argument("--author",      required=True)
    parser.add_argument("--description", default=None)
    args = parser.parse_args(argv)

    try:
        register_output_dir(args.output_dir, db_path=args.db_path,
                            set_name=args.set_name, author=args.author,
                            description=args.description)
    except (OSError, ValueError, VASPDBError) as exc:
        log.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
