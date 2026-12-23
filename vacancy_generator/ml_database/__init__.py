"""Write generated structures and their VASP single points into the ML tables.

Standalone for now (``standalone_database/``); modelled on vasp_pipeline so both can
be merged later. Modules:

- ``db_interface``  all SQL, typed dataclasses (connection part copied from vasp_pipeline)
- ``register``      one generator output tree -> one training set + its configurations
- ``submit``        writes each folder's job script and submits it to SLURM (CLI)
- ``collect_result`` run by each job after VASP: OUTCAR -> result columns
- ``outcar``, ``cost``, ``slurm``, ``vasp_version``, ``precheck``  copied from vasp_pipeline
- ``arrays``        .npy / HDF5 conversions of forces, stress and structures

Nothing heavy is imported here, so ``python -m`` of a submodule stays cheap.
"""
