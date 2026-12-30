# MLIP Vacancy Generator

Generates vacancy and vacancy-migration structures for DFT single points, whose
results become training data for machine-learned interatomic potentials (MACE
fine-tuning for MD and diffusion coefficients).

From a parent crystal structure (POSCAR) it builds:

- vacancy structures, all combinations or only the symmetry-unique ones,
- interpolated migration paths of an atom hopping into a vacancy (direct, or curved
  through a tetrahedral / octahedral pocket),
- rattled copies of these structures,
- optionally only one of each set of symmetry-equivalent paths, each reduced to the
  part that symmetry does not repeat (`[migration] symmetry_reduction`; the example
  input gives 63 structures instead of 289),
- a minimum-distance check of every structure (rattled or not): a structure with two
  atoms too close is not written, with a warning for unrattled ones, since the DFT
  calculation may crash,

and writes one folder per structure, ready for a VASP single point. With the
database enabled, every structure and, after its job, its DFT result (energies,
forces, stress) is stored in an SQLite database.

**Scope (2026-12):** a standalone module. Input comes from files, output goes to the
two ML tables `ml_training_sets` and `ml_training_configuration`. It will later be
merged into the VASP pipeline (`convergence_calcs/vasp_workflow_refactor`) and take
its input from the database. Current goal (MVP): make it work for the example input,
see `todo/MVP.md`. Status and plans: `todo/TODO.txt`.

---

## Installation

There is nothing to `pip install`; run everything from the repo root (or put the
repo root on `PYTHONPATH`). Create a Python environment with all packages:

```bash
bash python_dependencies/create_conda_env.sh          # conda env "vacancy_generator"
# or
bash python_dependencies/create_venv.sh               # venv at ~/vacancy_generator_env
PYTHON_MODULE=devel/python/3.13.3 bash python_dependencies/create_venv.sh   # cluster
```

| Package | Needed for |
|---|---|
| `pymatgen`, `numpy` | everything |
| `h5py` | the database (`[database]`, `collect_result`) |
| `ase` | optional: `.extxyz` export, SOAP pruning |
| `dscribe` | optional: SOAP diversity pruning (needs a numba that supports your NumPy; `create_venv_py3-13.sh` pins `numba>=0.61`) |
| `pytest`, `ruff` | tests, lint |

Python ≥ 3.11.

### Python 3.13

The cluster uses Python 3.13 (module `devel/python/3.13.3` on JUSTUS 2). Everything
was tested on 3.13 (2026-12-30, Python 3.13.18: all tests and both simulations
pass; dscribe imports and computes SOAP vectors, the SOAP pruning itself is only
tested with a stub). `create_venv_py3-13.sh` makes a venv with exactly this version:

```bash
bash python_dependencies/create_venv_py3-13.sh                # venv at ~/vacancy_generator_env_py3-13
PYTHON_MODULE=devel/python/3.13.3 bash python_dependencies/create_venv_py3-13.sh   # cluster
NO_DSCRIBE=1 bash python_dependencies/create_venv_py3-13.sh   # without SOAP pruning
source ~/vacancy_generator_env_py3-13/bin/activate
```

A venv always uses the Python it was made from; it cannot bring its own. The script
takes Python 3.13 from `PYTHON_MODULE` if set, else `python3.13` on `PATH`
(Fedora: `sudo dnf install python3.13`), else from [uv](https://docs.astral.sh/uv/),
which installs it with `uv python install 3.13` if needed.

Differences from `create_venv.sh`: Python 3.13 is enforced, and `numba>=0.61` is added.
Without that bound pip picks numba 0.53 for dscribe, which cannot be built on Python
3.13. With a current numba (0.68), dscribe also works with NumPy 2.5.

---

## Workflow

```
1. generate      python -m vacancy_generator.migration_runner my_run.inp
                 -> one folder per structure (POSCAR + metadata JSON)
                 -> INCAR, POTCAR, (KPOINTS) linked into each folder
                 -> with [database]: training set + one 'pending' row per structure
2. submit        python -m vacancy_generator.ml_database.submit my_run.inp [--max-jobs N]
                 -> single_point.job generated in each folder, sbatch, job id in the database
3. collect       the job runs collect_result right after VASP
                 -> energies, forces, stress, convergence, cost into the database
```

### 1. Generate

The config-file runner is the main entry point:

```bash
cp generate_migration_images.inp my_run.inp     # edit the values
python -m vacancy_generator.migration_runner my_run.inp
```

Every key, the output files and the folder layout are described in
**[README_inputfile.md](README_inputfile.md)**. The most important sections:

- `[structure]`, `[supercell]`, `[defect]`, `[migration]`, `[output]`: what to generate
- `[dft_setup]`: folder with `INCAR`, `POTCAR` (and optional `KPOINTS`), linked into
  every structure folder
- `[database]`: `db_path`, `set_name`, `author`; enters the run into the database
- `[slurm]`: job settings (`vasp_module`, `slurm_ntasks`, `slurm_time_single_point`,
  `venv_path`, ...), used by the submit step

Use a new output folder for every run, and don't move it after it is registered.

There is also an interactive generator that asks for every parameter
(`python -m vacancy_generator`). It has all modes (`raw`, `unique`, `seeded`, `mlip`,
`migration`) but no DFT staging or database yet. The modes and most of its prompts
come from the old script, described in
[documentation/legacy_v3_script_guide.md](documentation/legacy_v3_script_guide.md)
(the migration prompts are not in there). Its migration mode also asks
"Reduce migration paths by symmetry?" (default no) and then for the tolerance.

### 2. Submit

On the cluster login node, with the same input file:

```bash
python -m vacancy_generator.ml_database.submit my_run.inp --dry-run      # checks + what would be submitted
python -m vacancy_generator.ml_database.submit my_run.inp --max-jobs 100 # keep up to 100 jobs of the set in SLURM
```

It finds the training set by `set_name`, checks the environment (`sbatch`, the VASP
module, the venv and its packages) and the structure folders, then writes a job
script `single_point.job` from `[slurm]` into each folder that needs a run, submits
it and stores the job id. Completed structures and jobs still in the queue are
skipped; a job that ended without its result in the database is collected from its
finished OUTCAR, or submitted again if there is none; failed ones only with
`--rerun-failed`. Jobs are submitted held and released once recorded, and only one
call runs at a time. With `--max-jobs N`, running it again (by hand or from cron)
tops the queue up to N jobs of the set. Details:
[README_inputfile.md](README_inputfile.md), "Submitting the calculations".

### 3. Collect

`collect_result` finds the database through `../ml_database.json` and its row through
the folder path, and stores the three energies, forces, stress (ASE convention,
eV/Å³), SCF convergence, largest force, cores and run time and the gzipped OUTCAR.
Exit code 1: nothing could be written; 2: the calculation failed. A result can be
collected again at any time:

```bash
python -m vacancy_generator.ml_database.collect_result --vasp-exit 0 --calc-dir <structure folder>
```

Without a database, `python -m vacancy_generator.dft_extraction.runner <output_dir>`
reads the finished `vasprun.xml` files into `dft_results.csv/.json` instead.

---

## Repository layout

| Path | Contents |
|---|---|
| `vacancy_generator/` | the package: generation, `config.py` (`.inp` parsing), `migration_runner.py`, `migration_symmetry.py` (symmetry reduction of migration paths) |
| `vacancy_generator/ml_database/` | database writer: `db_interface.py` (all SQL), `register.py`, `submit.py` (job submission), `collect_result.py`; parsers, SLURM interface and environment checks copied from vasp_pipeline |
| `vacancy_generator/dft_extraction/` | older result extraction to CSV/JSON (pymatgen) |
| `vacancy_generator/file_input_package/` | loads the DFT input files from a folder |
| `standalone_database/` | SQL schema of the two ML tables |
| `generate_migration_images.inp` | example input file |
| `input_files/` | example DFT inputs (dummies for now) |
| `example_files/` | real VASP files for tests: `OUTCAR_example`, and `4x4x4/` (a complete single point of the perfect MgSc2Se4 cell: inputs incl. POTCAR, outputs) |
| `python_dependencies/` | environment setup scripts |
| `documentation/` | decisions and reasons (`database_decisions.md`, `code_simplification_2026-12-24.md`), old script guide |
| `todo/` | open work: `MVP.md` (current scope, what is left), `TODO.txt` (scope, status), `numerical_core.md`, `database.md`, `next_steps.txt` |
| `tests/` | pytest suite (shared code in `helpers.py`, `conftest.py`), `simulation.py` (real generator runs, output checked), `pipeline_simulation.py` (whole pipeline on a fake cluster) |
| `generate_vacancy_structures_for_MLIP_dataset*.py`, `README6.md`, `structure_generation/` | older standalone scripts, not used by the package |

---

## Tests

```bash
python -m pytest tests/ -q        # unit and integration tests
python tests/simulation.py        # three real generator runs, output checked (~8 s)
python tests/pipeline_simulation.py  # whole pipeline on a fake cluster (63 structures, ~4 min; --full: no symmetry reduction, 289 structures)
```

---

## Further documentation

- [README_inputfile.md](README_inputfile.md): every input key, output files, naming
- [documentation/database_decisions.md](documentation/database_decisions.md): database
  schema and writer, each decision with its reason
- [todo/](todo/): known bugs (by priority) and open points
- [CLAUDE.md](CLAUDE.md): code architecture in detail
