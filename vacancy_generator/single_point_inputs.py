"""Shared VASP inputs for the single-point calculations of one dataset.

``SinglePointInputs`` holds file *contents*, not paths, so it does not depend on
where they come from. ``file_input_package`` builds it from a folder; a database
loader only has to return the same object and the rest of the workflow is unchanged.

The job script is not one of these files: ``ml_database.submit`` writes it into each
structure folder at submission.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

from .vasp_files import read_incar_text

INCAR_NAME = "INCAR"
POTCAR_NAME = "POTCAR"
KPOINTS_NAME = "KPOINTS"


@dataclass(frozen=True)
class SinglePointInputs:
    """Contents of the files every single-point calculation shares.

    Raises ``ValueError`` on construction if there is neither a KPOINTS file nor
    a ``KSPACING`` entry in the INCAR.
    """

    incar: bytes
    potcar: bytes
    kpoints: Optional[bytes] = None

    def __post_init__(self) -> None:
        incar_tags = read_incar_text(self.incar.decode("utf-8", errors="replace"))
        if self.kpoints is None and "KSPACING" not in incar_tags:
            raise ValueError(
                "No KPOINTS given and the INCAR has no KSPACING entry: provide "
                "a KPOINTS file or add KSPACING to the INCAR."
            )

    def files(self) -> Dict[str, bytes]:
        """Map each file name to its contents; KPOINTS only if given."""
        files = {
            INCAR_NAME: self.incar,
            POTCAR_NAME: self.potcar,
        }
        if self.kpoints is not None:
            files[KPOINTS_NAME] = self.kpoints
        return files

    def stage(self, output_dir: str) -> None:
        """Write the files once into *output_dir* and link them into every
        structure subfolder directly under it.

        The links are relative, so the output tree can be moved or copied.
        """
        files = self.files()
        for name, content in files.items():
            with open(os.path.join(output_dir, name), "wb") as fh:
                fh.write(content)

        for entry in sorted(os.listdir(output_dir)):
            structure_dir = os.path.join(output_dir, entry)
            if not os.path.isdir(structure_dir):
                continue
            for name in files:
                link_path = os.path.join(structure_dir, name)
                if not os.path.lexists(link_path):
                    os.symlink(os.path.join("..", name), link_path)
