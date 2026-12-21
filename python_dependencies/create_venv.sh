#!/bin/bash
# create_venv.sh — Python virtual environment with every package this repo needs
#
# Usage (once; re-running updates the packages of an existing venv):
#   bash python_dependencies/create_venv.sh                  # venv at ~/vacancy_generator_env
#   bash python_dependencies/create_venv.sh /path/to/venv    # venv elsewhere
#   PYTHON=python3.12 bash python_dependencies/create_venv.sh       # other interpreter
#   PYTHON_MODULE=devel/python/3.13.3 bash python_dependencies/create_venv.sh
#                                    # cluster: load this module first (e.g. JUSTUS 2)
#   NO_DSCRIBE=1 bash python_dependencies/create_venv.sh     # without SOAP pruning
#
# Then: source ~/vacancy_generator_env/bin/activate
# The package list is the same as in create_conda_env.sh: change both together.

set -euo pipefail

# ── Settings ──────────────────────────────────────────────────────────────────

VENV_DIR="${1:-$HOME/vacancy_generator_env}"
PYTHON="${PYTHON:-python3}"                  # >= 3.11 (datetime.UTC, kw_only dataclasses)

# Runtime:
#   numpy, pymatgen (structures, symmetry; brings spglib and scipy)
#   h5py      HDF5 structure blobs of the ML database (vacancy_generator/ml_database)
#   ase       .extxyz export, SOAP pruning (optional in the code, installed here)
#   dscribe   SOAP descriptors for diversity pruning (optional, NO_DSCRIBE=1 skips it)
# sqlite3 is part of the Python standard library.
# Development: pytest (tests/), ruff (lint)
PACKAGES=("numpy" "pymatgen" "h5py" "ase>=3.23" "pytest>=8.0" "ruff")
if [ "${NO_DSCRIBE:-0}" != "1" ]; then
    PACKAGES+=("dscribe")
fi

# ── Python (optionally from an environment module) ────────────────────────────

if [ -n "${PYTHON_MODULE:-}" ]; then
    # `module` is a shell function that non-interactive shells may not have
    if ! type module >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        source /etc/profile
    fi
    if ! type module >/dev/null 2>&1; then
        echo "ERROR: PYTHON_MODULE is set, but the 'module' command is not available" >&2
        exit 1
    fi
    module purge
    module load "$PYTHON_MODULE"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "ERROR: $PYTHON not found" >&2
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "ERROR: $PYTHON is $("$PYTHON" --version 2>&1); Python >= 3.11 is needed" >&2
    exit 1
fi
echo "Python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"

# ── Virtual environment ───────────────────────────────────────────────────────

if [ -d "$VENV_DIR" ]; then
    echo "Venv exists at $VENV_DIR — updating packages"
else
    echo "Creating venv at $VENV_DIR"
    "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
# Packages without a prebuilt wheel for this Python version are compiled from source.
# dscribe then needs a C++ compiler (takes minutes), h5py the HDF5 library and headers.
if ! python -m pip install --upgrade "${PACKAGES[@]}"; then
    deactivate
    cat >&2 <<EOF
ERROR: pip install failed (see above). If a package failed to build ("Failed to build
h5py"), there is no prebuilt wheel for $("$PYTHON" --version 2>&1). Either
  - use a Python version with wheels: PYTHON=python3.13 bash $0 ...
  - or provide HDF5 for the h5py build: Fedora "sudo dnf install hdf5-devel",
    Debian/Ubuntu "sudo apt install libhdf5-dev", cluster "module load <hdf5 module>"
    (then set HDF5_DIR to its install prefix if h5py does not find it)
  - or use create_conda_env.sh, conda-forge has binaries for all packages.
EOF
    exit 1
fi

# ── Check ─────────────────────────────────────────────────────────────────────

if python - <<'EOF'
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
    deactivate
    echo "Venv ready: source $VENV_DIR/bin/activate"
else
    deactivate
    echo "ERROR: the venv does not import the packages (see above)." >&2
    exit 1
fi
