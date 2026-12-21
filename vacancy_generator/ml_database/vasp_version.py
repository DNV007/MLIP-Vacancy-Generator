# coding: utf-8
# Copied from vasp_pipeline/core/vasp_version.py (convergence_calcs, commit c595414, 2026-12-21).
# Source file had no uncommitted changes at copy time.
# Changes: only the parsing part is copied (VaspVersion, parse_vasp_version,
#   read_vasp_version). record_vasp_version() and log_vasp_version() are left out,
#   together with the imports they need (sqlite3, core.db_interface), because they
#   read and write the vasp_pipeline database. The module docstring is unchanged.
"""
VASP version of a calculation, from the first line of its OUTCAR.

VASP writes the build as the OUTCAR's first line, e.g.

    vasp.6.4.2 20Jul23 (build Nov 09 2023 13:56:57) complex
    vasp.5.4.4.18Apr17-6-g9f103f2a35 (build Mar 13 2019 13:44:24) complex  parallel

The version (major.minor.patch) goes into dft_calculations.vasp_version and the
whole line into vasp_header, which also says complex (vasp_std / vasp_ncl) or
gamma-only (vasp_gam). It is recorded for every calculation that wrote an OUTCAR,
failed ones included.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# The header is the first line; reading a few kB avoids loading large MD OUTCARs.
_HEADER_BYTES = 8192
_VERSION_RE = re.compile(r"^\s*vasp\.(\d+\.\d+\.\d+)\S*(?:\s.*)?$", re.MULTILINE)


@dataclass(frozen=True)
class VaspVersion:
    version: str   # '6.4.2'
    header: str    # the full header line, stripped


def parse_vasp_version(outcar_text: str) -> VaspVersion | None:
    """Return the VASP version from the OUTCAR header, or None when absent."""
    match = _VERSION_RE.search(outcar_text[:_HEADER_BYTES])
    if match is None:
        return None
    return VaspVersion(version=match.group(1), header=match.group(0).strip())


def read_vasp_version(outcar_path: str | Path) -> VaspVersion | None:
    """Read only the start of an OUTCAR and return its VASP version (None when absent)."""
    with open(outcar_path, "rb") as fh:
        head = fh.read(_HEADER_BYTES).decode("utf-8", errors="replace")
    return parse_vasp_version(head)
