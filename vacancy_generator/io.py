"""File writing, metadata record construction, and CSV/JSON serialisation."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Structure

from ._compat import ASE_ADAPTOR_AVAILABLE, ASE_IO_AVAILABLE
from .records import (
    BaseRecord,
    ComboContext,
    MigrationRecord,
    MigrationSeedRecord,
    SeedRecord,
)

# The defect-free working cell (the supercell if one was built), written by the
# migration runner into the output directory itself, not a subfolder, so it is
# never taken for a structure.
BASE_STRUCTURE_FILE = "base_structure.vasp"

# Canonical CSV column order for human-readable spreadsheet output.
_METADATA_FIELD_ORDER = [
    "record_type",
    "defect_class",
    "combo_index",
    "seed_index",
    "sampling_seed",
    "canonical_hash",
    "poscar_file",
    "extxyz_file",
    "distance_filter_passed",
    "distance_filter_reason",
    "removed_indices",
    "canonical_removed_indices",
    "removed_species",
    "removed_frac_coords",
    "vacancy_topology",
    "n_removed_total",
    "supercell_scaling",
    "perturb_radius_A",
    "max_random_displacement_A",
    "perturbed_atom_indices",
    "migration_target_family",
    "migration_target_points_A",
    "path_index",
    "path_fraction",
    "image_index",
    "migration_source_indices",
    "migration_vacancy_indices",
    "saddle_sign",
    "symmetry_multiplicity",
    "path_t_max",
    "dataset_type",
    "notes",
]


# ---------------------------------------------------------------------------
# Directory and filename helpers
# ---------------------------------------------------------------------------

def ensure_directory(path: str) -> None:
    """Create a directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def structure_filename(base_name: str,
                       class_label: str,
                       combo_index: int,
                       seed_index: Optional[int],
                       extension: str = ".vasp",
                       include_base_name: bool = True) -> str:
    """Build a readable filename for one output structure."""
    prefix = f"{base_name}_" if include_base_name else ""
    if seed_index is None:
        return f"{prefix}{class_label}_base{combo_index:04d}{extension}"
    return f"{prefix}{class_label}_base{combo_index:04d}_seed{seed_index:03d}{extension}"


def migration_filename(base_name: str,
                       class_label: str,
                       combo_index: int,
                       target_family: str,
                       path_index: int,
                       image_index: int,
                       saddle_sign: int,
                       extension: str = ".vasp",
                       seed_index: Optional[int] = None,
                       include_base_name: bool = True) -> str:
    """Build a filename for one migration-path image (or a rattled seed of one)."""
    sign_text = "p" if saddle_sign >= 0 else "m"
    family_text = target_family.replace(" ", "-")
    prefix = f"{base_name}_" if include_base_name else ""
    base = (
        f"{prefix}{class_label}_base{combo_index:04d}"
        f"_{family_text}_path{path_index:04d}_{sign_text}img{image_index:03d}"
    )
    if seed_index is not None:
        base += f"_seed{seed_index:03d}"
    return base + extension


# ---------------------------------------------------------------------------
# Structure writers
# ---------------------------------------------------------------------------

def write_poscar(structure: Structure, path: str) -> None:
    """Write a structure in VASP POSCAR format."""
    structure.to(fmt="poscar", filename=path)


def maybe_write_extxyz(structure: Structure, path: str) -> bool:
    """Write extxyz if ASE support is available. Returns True on success."""
    if not (ASE_ADAPTOR_AVAILABLE and ASE_IO_AVAILABLE):
        return False
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(structure)
    ase.io.write(path, atoms, format="extxyz")
    return True


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def save_metadata_csv(records: List[object],
                      path: str,
                      field_order: Optional[List[str]] = None) -> None:
    """Save metadata to CSV with a canonical, human-friendly column order.

    Accepts any object exposing ``to_dict()`` (the record dataclasses in
    :mod:`.records`, or :class:`~.dft_extraction.records.DftResultRecord`) as
    well as plain dicts (e.g. SOAP rows). ``None`` values are rendered by
    :mod:`csv` as empty strings, matching the previous ``""`` sentinel behaviour.

    ``field_order`` overrides the generation-metadata column order for tables
    with a different shape; keys absent from it are appended alphabetically.
    """
    if not records:
        return

    order = _METADATA_FIELD_ORDER if field_order is None else field_order
    rows = [r.to_dict() if hasattr(r, "to_dict") else r for r in records]
    all_keys = {key for row in rows for key in row}
    extra_keys = sorted(all_keys - set(order))
    fieldnames = [f for f in order if f in all_keys] + extra_keys

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value: Any) -> Any:
    """Fallback serialiser for numpy types that ``json`` cannot handle natively."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def _to_serialisable(data: object) -> object:
    """Recursively convert records to plain dicts for serialisation.

    Duck-typed on ``to_dict()`` so any record dataclass works here, not just the
    generation-time :class:`MetadataRecord` hierarchy.
    """
    if hasattr(data, "to_dict"):
        return data.to_dict()
    if isinstance(data, (list, tuple)):
        return [_to_serialisable(item) for item in data]
    return data


def save_json(data: object, path: str) -> None:
    """Save Python data (records, lists of records, or plain data) to JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_to_serialisable(data), handle, indent=2, default=_json_default)


# ---------------------------------------------------------------------------
# Metadata record builders
# ---------------------------------------------------------------------------

def _round_target_points(target_points: Optional[List[np.ndarray]]) -> List[list]:
    """Round migration target points and convert to plain nested lists."""
    if not target_points:
        return []
    return [np.round(tp, 8).tolist() for tp in target_points]


# The field helpers below only collect keyword arguments: the JSON key order follows
# the record dataclass, the CSV column order _METADATA_FIELD_ORDER.

def _file_fields(poscar_name: str, extxyz_name: Optional[str]) -> Dict[str, str]:
    return {"poscar_file": poscar_name, "extxyz_file": extxyz_name or ""}


def _filter_fields(passed: bool, reason: Optional[dict]) -> Dict[str, Any]:
    """Result of the min-distance filter."""
    return {
        "distance_filter_passed": passed,
        "distance_filter_reason": json.dumps(reason) if reason else "",
    }


def _perturbation_fields(perturb_radius: float, amplitude: float,
                         perturbed_indices: List[int]) -> Dict[str, Any]:
    return {
        "perturb_radius_A": perturb_radius,
        "max_random_displacement_A": float(amplitude),
        "perturbed_atom_indices": perturbed_indices,
    }


def _migration_fields(path_index: int,
                      image_index: int,
                      path_fraction: float,
                      source_indices: Tuple[int, ...],
                      vacancy_indices: Tuple[int, ...],
                      target_family: str,
                      target_points: Optional[List[np.ndarray]],
                      saddle_sign: int,
                      symmetry_multiplicity: Optional[int],
                      path_t_max: Optional[float]) -> Dict[str, Any]:
    """Fields of a migration-path image, shared by the image and its rattled seeds."""
    return {
        "migration_target_family": target_family,
        "migration_target_points_A": _round_target_points(target_points),
        "path_index": path_index,
        "image_index": image_index,
        "path_fraction": float(path_fraction),
        "migration_source_indices": list(source_indices),
        "migration_vacancy_indices": list(vacancy_indices),
        "saddle_sign": saddle_sign,
        "symmetry_multiplicity": symmetry_multiplicity,
        "path_t_max": path_t_max,
    }


def build_base_record(ctx: ComboContext,
                      poscar_name: str,
                      extxyz_name: Optional[str],
                      passed: bool = True,
                      reason: Optional[dict] = None) -> BaseRecord:
    """Build the metadata record for an unperturbed base defect structure
    (``passed`` / ``reason``: min-distance filter; failed -> ``rejected_base``)."""
    return BaseRecord(
        **ctx.common_fields(),
        record_type="base" if passed else "rejected_base",
        **_file_fields(poscar_name, extxyz_name),
        **_filter_fields(passed, reason),
    )


def build_seed_record(ctx: ComboContext,
                      seed_offset: int,
                      perturb_radius: float,
                      amplitude: float,
                      perturbed_indices: List[int],
                      passed: bool,
                      reason: Optional[dict],
                      poscar_name: str,
                      extxyz_name: Optional[str]) -> SeedRecord:
    """Build the metadata record for one rattled seed (accepted or rejected)."""
    return SeedRecord(
        **ctx.common_fields(),
        record_type="seed" if passed else "rejected_seed",
        seed_index=seed_offset,
        **_file_fields(poscar_name, extxyz_name),
        **_perturbation_fields(perturb_radius, amplitude, perturbed_indices),
        **_filter_fields(passed, reason),
    )


def build_migration_record(
    ctx: ComboContext,
    poscar_name: str,
    extxyz_name: Optional[str],
    path_index: int,
    image_index: int,
    path_fraction: float,
    source_indices: Tuple[int, ...],
    vacancy_indices: Tuple[int, ...],
    target_family: str,
    target_points: Optional[List[np.ndarray]],
    saddle_sign: int,
    record_type: str,
    symmetry_multiplicity: Optional[int] = None,
    path_t_max: Optional[float] = None,
    passed: bool = True,
    reason: Optional[dict] = None,
) -> MigrationRecord:
    """Build metadata for one migration-path image (``passed`` / ``reason``: result of
    the min-distance filter; a failed image becomes ``rejected_<record_type>``)."""
    return MigrationRecord(
        **ctx.common_fields(),
        record_type=record_type if passed else f"rejected_{record_type}",
        **_file_fields(poscar_name, extxyz_name),
        **_filter_fields(passed, reason),
        **_migration_fields(path_index, image_index, path_fraction, source_indices,
                            vacancy_indices, target_family, target_points, saddle_sign,
                            symmetry_multiplicity, path_t_max),
    )


def build_migration_seed_record(
    ctx: ComboContext,
    seed_offset: int,
    poscar_name: str,
    extxyz_name: Optional[str],
    path_index: int,
    image_index: int,
    path_fraction: float,
    source_indices: Tuple[int, ...],
    vacancy_indices: Tuple[int, ...],
    target_family: str,
    target_points: Optional[List[np.ndarray]],
    saddle_sign: int,
    base_record_type: str,
    perturb_radius: float,
    amplitude: float,
    perturbed_indices: List[int],
    passed: bool,
    reason: Optional[dict],
    symmetry_multiplicity: Optional[int] = None,
    path_t_max: Optional[float] = None,
) -> MigrationSeedRecord:
    """Build metadata for one rattled seed of a migration-path image."""
    return MigrationSeedRecord(
        **ctx.common_fields(),
        record_type=f"{base_record_type}_seed" if passed else f"rejected_{base_record_type}_seed",
        seed_index=seed_offset,
        **_file_fields(poscar_name, extxyz_name),
        **_perturbation_fields(perturb_radius, amplitude, perturbed_indices),
        **_filter_fields(passed, reason),
        **_migration_fields(path_index, image_index, path_fraction, source_indices,
                            vacancy_indices, target_family, target_points, saddle_sign,
                            symmetry_multiplicity, path_t_max),
    )
