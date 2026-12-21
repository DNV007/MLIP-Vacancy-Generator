#!/bin/bash
# create_conda_env.sh — conda environment with every Python package this repo needs
#
# Usage (once; re-running updates the packages of an existing environment):
#   bash python_dependencies/create_conda_env.sh                 # env "vacancy_generator"
#   bash python_dependencies/create_conda_env.sh my_env          # other name
#   PYTHON_VERSION=3.12 bash python_dependencies/create_conda_env.sh
#   NO_DSCRIBE=1 bash python_dependencies/create_conda_env.sh     # without SOAP pruning
#
# Then: conda activate vacancy_generator
# The package list is the same as in create_venv.sh: change both together.

set -euo pipefail

# ── Settings ──────────────────────────────────────────────────────────────────

ENV_NAME="${1:-vacancy_generator}"
PYTHON_VERSION="${PYTHON_VERSION:-3.13}"     # >= 3.11 (datetime.UTC, kw_only dataclasses)

# Runtime:
#   numpy, pymatgen (structures, symmetry; brings spglib and scipy)
#   h5py      HDF5 structure blobs of the ML database (vacancy_generator/ml_database)
#   ase       .extxyz export, SOAP pruning (optional in the code, installed here)
#   dscribe   SOAP descriptors for diversity pruning (optional, NO_DSCRIBE=1 skips it)
# sqlite3 is part of the Python standard library.
# Development: pytest (tests/), ruff (lint)
PACKAGES=("python=${PYTHON_VERSION}" "numpy" "pymatgen" "h5py" "ase>=3.23" "pytest>=8.0" "ruff")
if [ "${NO_DSCRIBE:-0}" != "1" ]; then
    PACKAGES+=("dscribe")
fi

# ── conda ─────────────────────────────────────────────────────────────────────

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found (load the conda/miniforge module or install miniforge)" >&2
    exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "conda env $ENV_NAME exists — updating packages"
    conda install -y -n "$ENV_NAME" -c conda-forge --override-channels "${PACKAGES[@]}"
else
    echo "Creating conda env $ENV_NAME"
    conda create -y -n "$ENV_NAME" -c conda-forge --override-channels "${PACKAGES[@]}"
fi

# ── Check ─────────────────────────────────────────────────────────────────────

if conda run -n "$ENV_NAME" python - <<'EOF'
import sqlite3
import sys

import ase
import h5py
import numpy
import pymatgen.core

assert sys.version_info >= (3, 11), f"Python {sys.version} < 3.11"
sqlite3.connect(":memory:").execute("SELECT 1")
try:
    import dscribe  # noqa: F401
    soap = "dscribe installed"
except ImportError:
    soap = "no dscribe (SOAP pruning off)"
print(f"OK: Python {sys.version.split()[0]}, numpy {numpy.__version__}, "
      f"pymatgen {pymatgen.core.__version__}, ase {ase.__version__}, "
      f"h5py {h5py.__version__}, SQLite {sqlite3.sqlite_version}, {soap}")
EOF
then
    echo "Environment ready: conda activate $ENV_NAME"
else
    echo "ERROR: the environment does not import the packages (see above)." >&2
    exit 1
fi
