"""Fixtures shared by several test files (plain helpers: helpers.py)."""

from __future__ import annotations

import pytest
from helpers import POSCAR_PATH
from pymatgen.core import Structure


@pytest.fixture(scope="session")
def poscar_structure() -> Structure:
    """vacancy_generator/POSCAR (Mg8 Sc16 Se32). Shared: never modify it in a test."""
    return Structure.from_file(str(POSCAR_PATH))
