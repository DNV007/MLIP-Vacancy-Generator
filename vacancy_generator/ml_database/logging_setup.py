"""Configure root logger for jobs running under SLURM.

Copied from vasp_pipeline core/logging_setup.py (../convergence_calcs/
vasp_workflow_refactor, commit c595414, 2026-12-21), unchanged.
"""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure the root logger to write to stdout.

    SLURM job scripts export PYTHONUNBUFFERED=1 so every log line is flushed
    immediately into the job's stdout log file without buffering.
    """
    logging.basicConfig(
        stream=sys.stdout,
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
