#!/bin/bash
# create_venv_py3-13.sh — Python 3.13 virtual environment with every package this repo needs
#
# Same packages as create_venv.sh, but always Python 3.13 (the version on our cluster),
# plus a lower bound on numba (dscribe needs it), so that pip does not pick an old numba
# that cannot be built on Python 3.13.
# Tested 2026-12-30 locally (Python 3.13.18 from uv): all tests and both simulations green.
#
# Usage (once; re-running updates the packages of an existing venv):
#   bash python_dependencies/create_venv_py3-13.sh                # venv at ~/vacancy_generator_env_py3-13
#   bash python_dependencies/create_venv_py3-13.sh /path/to/venv  # venv elsewhere
#   PYTHON_MODULE=devel/python/3.13.3 bash python_dependencies/create_venv_py3-13.sh
#                                    # cluster: load this module first (e.g. JUSTUS 2)
#   NO_DSCRIBE=1 bash python_dependencies/create_venv_py3-13.sh   # without SOAP pruning
#
# Where Python 3.13 comes from (first match):
#   1. PYTHON_MODULE (environment module, cluster)
#   2. python3.13 on PATH (e.g. Fedora: sudo dnf install python3.13)
#   3. uv: a Python 3.13 that uv manages, installed with `uv python install 3.13`
#      if it is not there yet (into uv's own folder, ~/.local/share/uv/python; no link
#      in ~/.local/bin)
#
# Then: source ~/vacancy_generator_env_py3-13/bin/activate
# The package list is the same as in create_venv.sh / create_conda_env.sh (plus numba):
# a change there has to be copied here too.

set -euo pipefail

# ── Settings ──────────────────────────────────────────────────────────────────

VENV_DIR="${1:-$HOME/vacancy_generator_env_py3-13}"
PY_VERSION="3.13"

# Runtime:
#   numpy, pymatgen (structures, symmetry; brings spglib and scipy)
#   h5py      HDF5 structure blobs of the ML database (vacancy_generator/ml_database)
#   ase       .extxyz export, SOAP pruning (optional in the code, installed here)
#   dscribe   SOAP descriptors for diversity pruning (optional, NO_DSCRIBE=1 skips it)
#   numba     needed by dscribe; without the lower bound the resolver can pick
#             numba 0.53, which does not build on Python 3.13 (3.13 support: numba 0.61)
# sqlite3 is part of the Python standard library.
# Development: pytest (tests/), ruff (lint)
PACKAGES=("numpy" "pymatgen" "h5py" "ase>=3.23" "pytest>=8.0" "ruff")
if [ "${NO_DSCRIBE:-0}" != "1" ]; then
    PACKAGES+=("dscribe" "numba>=0.61")
fi

# ── Python 3.13 ───────────────────────────────────────────────────────────────

PYTHON=""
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
    PYTHON="$(command -v python3 || true)"
elif command -v "python${PY_VERSION}" >/dev/null 2>&1 \
        && "python${PY_VERSION}" -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" 2>/dev/null; then
    PYTHON="$(command -v "python${PY_VERSION}")"
elif command -v uv >/dev/null 2>&1; then
    if ! PYTHON="$(uv python find --managed-python "$PY_VERSION" 2>/dev/null)"; then
        echo "Installing Python $PY_VERSION with uv"
        uv python install --no-bin "$PY_VERSION"   # no python3.13 link in ~/.local/bin
        PYTHON="$(uv python find --managed-python "$PY_VERSION")"
    fi
else
    cat >&2 <<EOF
ERROR: no Python $PY_VERSION found. Either
  - load it on the cluster:  PYTHON_MODULE=devel/python/3.13.3 bash $0
  - install it:              sudo dnf install python3.13  (Fedora)
  - or install uv (https://docs.astral.sh/uv/), which downloads Python $PY_VERSION itself
EOF
    exit 1
fi

if [ -z "$PYTHON" ] || ! "$PYTHON" -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))"; then
    echo "ERROR: ${PYTHON:-python3} is $("${PYTHON:-python3}" --version 2>&1), not Python $PY_VERSION" >&2
    exit 1
fi
echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"

# ── Virtual environment ───────────────────────────────────────────────────────

if [ -d "$VENV_DIR" ]; then
    if [ ! -f "$VENV_DIR/pyvenv.cfg" ] || [ ! -f "$VENV_DIR/bin/activate" ]; then
        echo "ERROR: $VENV_DIR exists but is not a (complete) venv; delete it or choose another path" >&2
        exit 1
    fi
    if ! "$VENV_DIR/bin/python" -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))"; then
        echo "ERROR: $VENV_DIR is not a working Python $PY_VERSION venv. It was made with another" >&2
        echo "       Python, or its Python is gone (module not loaded: set PYTHON_MODULE; uv" >&2
        echo "       Python removed). Delete it or choose another path." >&2
        exit 1
    fi
    echo "Venv exists at $VENV_DIR — updating packages"
else
    echo "Creating venv at $VENV_DIR"
    "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
if ! python -m pip install --upgrade "${PACKAGES[@]}"; then
    deactivate
    cat >&2 <<EOF
ERROR: pip install failed (see above). If h5py failed to build, provide HDF5:
Fedora "sudo dnf install hdf5-devel", Debian/Ubuntu "sudo apt install libhdf5-dev",
cluster "module load <hdf5 module>" (then set HDF5_DIR if h5py does not find it).
Without SOAP pruning: NO_DSCRIBE=1 bash $0 ...
EOF
    exit 1
fi

# ── Check ─────────────────────────────────────────────────────────────────────

if NO_DSCRIBE="${NO_DSCRIBE:-0}" python - <<'EOF'
import os
import sqlite3
import sys

import ase
import h5py
import numpy
import pymatgen.core

assert sys.version_info[:2] == (3, 13), f"Python {sys.version} is not 3.13"
sqlite3.connect(":memory:").execute("SELECT 1")
if os.environ["NO_DSCRIBE"] == "1":
    soap = "no dscribe (SOAP pruning off)"
else:
    import dscribe  # noqa: F401  (must import: a broken numba fails here)
    import numba
    soap = f"dscribe installed (numba {numba.__version__})"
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
