"""Output summaries, dataset statistics, SOAP distance reports and the run's output files."""

from __future__ import annotations

import os
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Structure

from ._compat import ASE_ADAPTOR_AVAILABLE, DSCRIBE_AVAILABLE
from .diversity import defect_local_soap_vectors
from .io import save_json, save_metadata_csv
from .records import MetadataRecord
from .structure_ops import remove_sites_from_structure


def _count_written(records: Sequence[MetadataRecord]) -> int:
    """Records of written structures (everything but ``rejected_*``)."""
    return sum(1 for r in records if not r.record_type.startswith("rejected_"))


def describe_output_summary(records: Sequence[MetadataRecord]) -> None:
    """Print a short summary of what was written to disk."""
    print("\nGeneration summary:")
    if not records:
        print("  No structures were written.")
        return

    by_type = Counter(record.record_type for record in records)
    for key in sorted(by_type):
        print(f"  {key}: {by_type[key]}")

    print(f"  Total written structures: {_count_written(records)}")


def build_dataset_report(records: Sequence[MetadataRecord], summary: dict) -> dict:
    """Build a compact report of uniqueness and diversity statistics."""
    report: dict = {
        "total_records": len(records),
        "written_records": _count_written(records),
        "record_type_counts": dict(Counter(r.record_type for r in records)),
        "unique_canonical_hashes": len(
            {r.canonical_hash for r in records if r.canonical_hash}
        ),
        "canonical_hash_counts": dict(
            Counter(r.canonical_hash for r in records if r.canonical_hash)
        ),
        "vacancy_topology_counts": dict(
            Counter(r.vacancy_topology for r in records if r.vacancy_topology)
        ),
        "seeded_or_mlip_with_soap": bool(summary.get("defect_local_soap_diversity_used")),
        "soap_settings": summary.get("soap_settings"),
    }

    migration_records = [r for r in records if r.record_type.startswith("path_")]
    if migration_records:
        report["migration_target_family_counts"] = dict(
            Counter(
                r.migration_target_family
                for r in migration_records
                if r.migration_target_family
            )
        )
        report["migration_path_index_counts"] = dict(
            Counter(
                f"{r.migration_target_family or ''}_{r.path_index if r.path_index is not None else ''}"
                for r in migration_records
            )
        )
    return report


def empty_soap_stats() -> dict:
    """SOAP distance statistics of a run without SOAP distances."""
    return {
        "soap_distance_pairs": 0,
        "soap_distance_min": None,
        "soap_distance_mean": None,
        "soap_distance_max": None,
    }


def build_soap_distance_report(
    working_structure: Structure,
    base_combos: List[Tuple[int, ...]],
    combo_to_hash: Dict[Tuple[int, ...], str],
    species: Sequence[str],
    soap_config: dict,
) -> Tuple[List[dict], dict]:
    """Compute pairwise SOAP distances for selected base defects."""
    if len(base_combos) < 2:
        return [], empty_soap_stats()
    if not (DSCRIBE_AVAILABLE and ASE_ADAPTOR_AVAILABLE):
        return [], empty_soap_stats()

    defect_structures = [remove_sites_from_structure(working_structure, combo)
                         for combo in base_combos]
    vectors = defect_local_soap_vectors(
        defect_structures,
        working_structure,
        base_combos,
        species,
        r_cut=soap_config["r_cut"],
        n_max=soap_config["n_max"],
        l_max=soap_config["l_max"],
        sigma=soap_config["sigma"],
    )

    rows: List[dict] = []
    distances: List[float] = []
    for i in range(len(base_combos)):
        for j in range(i + 1, len(base_combos)):
            dist = float(np.linalg.norm(vectors[i] - vectors[j]))
            distances.append(dist)
            rows.append({
                "index_i": i,
                "index_j": j,
                "combo_i": list(base_combos[i]),
                "combo_j": list(base_combos[j]),
                "canonical_hash_i": combo_to_hash.get(base_combos[i], ""),
                "canonical_hash_j": combo_to_hash.get(base_combos[j], ""),
                "soap_distance": dist,
            })

    stats = {
        "soap_distance_pairs": len(rows),
        "soap_distance_min": float(min(distances)) if distances else None,
        "soap_distance_mean": float(np.mean(distances)) if distances else None,
        "soap_distance_max": float(max(distances)) if distances else None,
    }
    return rows, stats


def write_run_outputs(
    records: Sequence[MetadataRecord],
    summary: dict,
    output_dir: str,
    extra_report: Optional[dict] = None,
    soap_rows: Optional[List[dict]] = None,
) -> Dict[str, str]:
    """Write metadata.csv, metadata.json, summary.json, (with ``soap_rows``)
    soap_distances.csv and report.json (``extra_report`` merged into the report), in
    this order, into ``output_dir``. Returns the paths by file name."""
    paths = {name: os.path.join(output_dir, name) for name in (
        "metadata.csv", "metadata.json", "summary.json", "soap_distances.csv",
        "report.json")}
    save_metadata_csv(records, paths["metadata.csv"])
    save_json(records, paths["metadata.json"])
    save_json(summary, paths["summary.json"])
    if soap_rows is not None:
        save_metadata_csv(soap_rows, paths["soap_distances.csv"])
    report = build_dataset_report(records, summary)
    if extra_report:
        report.update(extra_report)
    save_json(report, paths["report.json"])
    return paths
