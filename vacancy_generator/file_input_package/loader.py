"""Read the shared single-point inputs from a folder."""

from __future__ import annotations

import os

from ..single_point_inputs import (
    INCAR_NAME,
    JOB_NAME,
    KPOINTS_NAME,
    POTCAR_NAME,
    SinglePointInputs,
)


def load_single_point_inputs(input_dir: str) -> SinglePointInputs:
    """Load INCAR, POTCAR, single_point.job and, if present, KPOINTS.

    Raises:
        NotADirectoryError: *input_dir* is not a folder.
        FileNotFoundError: required files are missing (all are listed).
        ValueError: no KPOINTS file and no KSPACING in the INCAR.
    """
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"[dft_setup] input_dir is not a folder: {input_dir}")

    missing = [
        name
        for name in (INCAR_NAME, POTCAR_NAME, JOB_NAME)
        if not os.path.isfile(os.path.join(input_dir, name))
    ]
    if missing:
        raise FileNotFoundError(
            f"[dft_setup] missing in input_dir '{input_dir}': {', '.join(missing)}"
        )

    def _read(name: str) -> bytes:
        with open(os.path.join(input_dir, name), "rb") as fh:
            return fh.read()

    has_kpoints = os.path.isfile(os.path.join(input_dir, KPOINTS_NAME))
    return SinglePointInputs(
        incar=_read(INCAR_NAME),
        potcar=_read(POTCAR_NAME),
        job=_read(JOB_NAME),
        kpoints=_read(KPOINTS_NAME) if has_kpoints else None,
    )
