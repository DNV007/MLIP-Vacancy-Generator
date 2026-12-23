# Database decisions

Decisions about the two ML tables `ml_training_sets` and
`ml_training_configuration`, and about the code that writes them
(`vacancy_generator/ml_database/`, section "Writing the database"), with the
reasons. How to use it: `README.md` and `README_inputfile.md`. Open questions are in
`todo/database.md`; the numbers in brackets are the point numbers of that
review.

## Scope

- **The module is standalone for now** (2026-12-18). Input comes from files, output
  goes only to the two ML tables. Later a database interface provides the input and
  connects the module to the other workflows.
- **The MVP is about acquiring data** (2026-12-20): generate structures, run the
  single points, store the results. How training datasets are put together from them
  comes later.
- **Only NVT for now** (15). Strained cells, which constant pressure (NPT) would
  need, are left out. Reason: keep the MVP simple. `applied_strain` stays in the
  table, empty.
- **Diffusion coefficients and model versions are not stored in these tables** (17).
  They are results of a trained model, not training data.

## Schema files

The standalone tables are copies, the originals in `vasp_database/schema/` are
unchanged:

| Original | Standalone copy in `standalone_database/` |
|---|---|
| `11_create_table_ml_training_sets.sql` | `11_create_table_ml_training_sets_standalone.sqlite` |
| `12_create_table_ml_training_configuration.sql` | `12_create_table_ml_training_configuration_standalone.sqlite` |

They contain SQL text, like the originals. Both tables belong in one database,
because each configuration references its training set:

```bash
cat standalone_database/*_standalone.sqlite | sqlite3 <new_database>.db
```

The writer does the same automatically (`db_interface.create_database`) when
`db_path` doesn't exist yet, so building it by hand is only needed for tests or
inspection.

## Both tables

### Columns are grouped by kind of data
Chemical/physical data, structural data, quality and metadata, marked by comments in
the schema files.

### `MaterialId` and `DFTSetupId` are optional
They stay empty in standalone runs and are filled once the database interface
exists, so they are kept rather than removed. Their `REFERENCES` clauses are taken
out: with foreign keys switched on, SQLite rejects every insert if the referenced table
doesn't exist, even when the key is empty. They have to be restored at integration.

## `ml_training_sets`

### One training set per generator run
Reason: path numbers are only unique within one run. With other settings, the same
`path_index` can mean a different hop. Whether a new run with the same parameters may
extend an existing set is still open, see `todo/database.md`.

### The cell that was used is stored, not the unit cell (4)
`base_structure_hdf5` is now the defect-free cell the structures were generated from,
i.e. the supercell if one was built.

- Reason: the atom indices in `ml_training_configuration` refer to this cell. With
  only the unit cell stored they couldn't be traced back.
- The unit cell is identified by the input structure (`base_structure_source`, the
  absolute path of the file), later by the foreign keys.

### The DFT settings are recorded as a path (9)
New column `dft_input_dir`: absolute path to the folder with INCAR, POTCAR and KPOINTS (`single_point.job` until
2026-12-22; the job script is now generated, see "Submitting the calculations").

- Reason: enough for the MVP. Integration into the relaxation pipeline follows once
  the MVP works, then `DFTSetupId` takes over.
- Known drawback: if the files in that folder are changed or moved, the settings of
  older data are lost. Use a new folder for new settings.

## `ml_training_configuration`

### Defect category and site (1)
Chemical/physical data.

- `defect_category`: kind of defect including its topology, e.g. `vacancy_single`,
  `vacancy_cluster_2`, `interstitial_single`. One column, because the topology fits
  into the category. For vacancies it is `vacancy_` + `vacancy_topology` from the
  generator.
- `defect_site`: e.g. `Mg1` or `Mg2`. It contains the removed species, so there is no
  separate column for that.
- `symmetry_hash`: the generator's `canonical_hash`, which marks two defects as the
  same defect. It was already planned in `todo/TODO.txt`. Only comparable within the same
  base structure.

### Migration path (3)
Structural data. All columns are empty if the structure is not on a path. The values
come from the `.json` file the generator writes into each structure folder:

| Column | Key in the `.json` file |
|---|---|
| `path_family` | `migration_target_family` |
| `path_index` | `path_index` |
| `image_index` | `image_index` (missing for unrattled images, see `todo/numerical_core.md`) |
| `path_fraction` | `path_fraction` |
| `moving_atoms` | `migration_source_indices` |
| `saddle_sign` | `saddle_sign` |

`path_index` starts again at 1 for each defect and path family, so a path is
identified by `MLTrainingSetId` + `symmetry_hash` + `path_family` + `path_index`.

### Rattling seed (5)
Metadata. New column `rattling_seed`, so a rattled structure can be reproduced. It
holds a list, because the generator seeds each structure with several numbers. For
migration images: `[sampling_seed, combo_index, path_index, image_index, seed_index]`.
The seeded and mlip modes create their seeds differently; their format is open.

### The structure hash (7)
`structure_hash` is computed by `vacancy_generator/structure_hash.py`:

- **Precision 0.01 Å.** A finer one would let nearly identical structures count as
  different and make the sampling too dense. Angles of the cell are rounded to 0.01°.
- **The rounding grid is slightly shifted.** Symmetric positions like 0.25 would
  otherwise lie exactly on a rounding boundary, and numerical noise would give
  identical structures different hashes.
- **Lattice and species are included**, so the same positions in another cell or with
  other elements give another hash.
- **Atoms are sorted by species and rounded coordinates**, so the order in the file
  doesn't matter.
- **It only finds exact duplicates.** Two very similar structures can still get
  different hashes if a coordinate lies next to a rounding boundary, so "too similar"
  is judged by a distance instead (`min_soap_distance`). Shifted copies of
  a structure also count as different; equivalent defects are found by `symmetry_hash`.

### The calculation folder is an absolute path (6)
`calculation_dir` stays as it was. Reason: easier to find on an HPC, and calculations
are not moved afterwards. A path relative to the dataset folder was considered and
rejected.

### Each calculation can only be entered once
`calculation_dir` has a unique index. Reason: running the writer twice would otherwise
silently double the dataset.

### All three energies are stored (10)
`energy_eV` is replaced by three columns, named as in `dft_single_points` of the main
database:

| Column | Meaning |
|---|---|
| `free_energy_eV` | F (TOTEN), consistent with the forces |
| `energy_without_entropy_eV` | energy without the electronic entropy term |
| `total_energy_eV` | E(sigma->0) |

Reason: with Gaussian smearing VASP reports three different energies, and which one
is used can then be decided later without new calculations.

### Forces follow the atom order of the structure (12)
Row *i* of `forces_eV_per_A` belongs to atom *i* of `structure_hdf5`.

### Forces and stress are stored as `.npy` with 64-bit floats (12)
Reason: NumPy's `.npy` format stores shape and data type along with the numbers, so the
arrays can be read back without extra information.

### ENCUT needs no check here (11)
Stress is only reliable with a high enough ENCUT. ENCUT comes from the convergence
tests of the pipeline, so nothing is stored or checked for it in these tables.

## Writing the database (2026-12-21)

### Code is copied from vasp_pipeline, not imported
`outcar.py`, `cost.py`, `slurm.py`, `vasp_version.py` (parsing part), `logging_setup.py`
and the connection part of `db_interface.py` in `vacancy_generator/ml_database/` are
copies from `convergence_calcs/vasp_workflow_refactor/vasp_pipeline/core/` (commit
c595414), each with a header saying what changed. Reason: once the standalone module is
finished it is integrated into that pipeline. Copies keep this repo working on its own,
and at the merge they are replaced by imports. Importing now would not work cleanly:
that package uses the top-level name `core` and needs its folder on the path.
Keep the new code close to vasp_pipeline's patterns for the same reason: all SQL in
`db_interface.py`, typed dataclasses, one transaction per write.

### Each job writes its own result, right after VASP
As in vasp_pipeline: `single_point.job` runs
`python -m vacancy_generator.ml_database.collect_result --vasp-exit $VASP_EXIT` after VASP.
It finds its row through the unique `calculation_dir`; since the job script is generated
(2026-12-22) it also gets `--db-path` directly. Reasons: `calculated_at` is the real finish time, and
there's no extra step to forget. Many jobs writing at once is safe with vasp_pipeline's
connection settings (rollback journal instead of WAL, 60 s busy timeout, foreign keys on).
(`ml_database.json` was meant to keep a shared, hand-written job script free of the
database path; with generated scripts that reason is gone, the file stays for other tools.)

### Rows are created by the generator run
With `[database]` in the `.inp`, the run checks first that `set_name` is free (so a clash
stops it before any output), then writes the set and one `pending` row per structure in
one transaction at the end. `register` does the same for an existing output folder.
The defect-free cell is written to `base_structure.vasp` in the output folder.

### Status values as in `dft_calculations`
pending, running, completed, failed, cancelled. `completed` needs VASP exit 0, a
converged SCF in the last step, all three energies and one force row per atom.

### Stress in the ASE convention (11)
`stress = -(VASP "in kB" line) × 0.1 GPa`, in eV/Å^3, reordered from VASP's
XX YY ZZ XY YZ ZX to Voigt xx yy zz yz xz xy. Reason: that is what ASE's VASP reader
gives, and MACE reads ASE's stress. Checked against ASE on `example_files/OUTCAR_example`.

### Structures as HDF5: lattice, species, fractional coordinates (12)
Three datasets: `lattice` (3x3, Å, rows a b c), `species` (element symbols),
`frac_coords` (n x 3), attribute `format = vacancy_generator.structure.v1`. Atom order is
kept, so row *i* of the forces belongs to atom *i*. Provisional until real data exists.
Needs `h5py`, only when the database is used.

### `cpu` cost = wall time × cores
As in vasp_pipeline. The old comment said wall time / cores.

### Registration refuses an inconsistent output folder
Folder names must match `metadata.json`, the count must match `summary.json`, and each
structure must have the atoms of the base cell minus the removed ones. Reason: leftover
folders of an earlier run in the same output folder would otherwise be stored with atom
indices that refer to a different base cell. Use a fresh output folder for every run.

### Each collect replaces the whole result
A rerun overwrites all result columns; a missing OUTCAR clears them and sets `failed`.
collect also checks that the folder's POSCAR still has the registered `structure_hash`.
Any unexpected error after the row is found sets it to `failed` and logs the command to
collect again. The output tree must not be moved after registration (absolute paths).

## Checking the DFT inputs (2026-12-22)

### Check, don't reorder
The POTCAR comes from the same folder as the input structure and is only linked into the
calculation folders; the generator keeps the atom order. So the element order is checked
(input structure before writing, every written POSCAR before staging), never changed. A
mismatch is a problem of the inputs and has to be fixed outside this module.

### A failed check means no calculation
Problems are collected into one error; the run stops with exit code 1. Before writing:
no output folder. After writing: nothing staged or registered. Stricter than
vasp_pipeline's precheck where that would otherwise let a wrong calculation run:
a POTCAR without element headers and too many MAGMOM values are errors (VASP ignores
extra values at the end, so moments after a removed atom shift silently).

### Rules
POTCAR order; MAGMOM count = atoms of the vacancy cells (ISPIN = 2 / non-collinear);
no NELECT; fresh start (ISTART 0, ICHARG unset/0/2, no non-self-consistent run);
NSW = 0 and IBRION = -1 if set; ISIF = 0 only a warning (no stress, MACE can train
without); duplicate tags rejected; LDAUL/U/J one value per POTCAR block; numbers and
logicals read from the first token. Code copied from vasp_pipeline (`vasp_files.py`)
and adapted (`dft_input_check.py`).

### A run with DFT inputs or database needs a fresh output folder
Leftovers of an earlier run (structure folders, staged INCAR/POTCAR/KPOINTS/job script)
would be checked, staged or submitted together with the new ones.

## Submitting the calculations (2026-12-22)

### Adapted from vasp_pipeline's single point
`python -m vacancy_generator.ml_database.submit <run.inp>` follows
`single_point/run_single_point.py`: the job script is generated per structure from a
template (`[slurm]` keys named as in vasp_pipeline's `pipeline.inp`), each row gets an
action (submit / skip / wait / rerun) from its status and SLURM, and the SLURM job id is
stored (`slurm_job_id`, `submitted_at`). Reason: the module is merged into that pipeline
later. `single_point.job` is therefore no longer an input file.

### The submit input requires the database
It reads the generator's `.inp`; `[database]` (`db_path`, `set_name`) is required.

### Deviations from vasp_pipeline, and why
- Failed / cancelled calculations are resubmitted only with `--rerun-failed`: an
  unconverged SCF usually fails again.
- Each job is submitted on hold, recorded in the database, then released. A failed
  submission never touches the old result, and a job lost between sbatch and the database
  write is found by its unique name (`vasp_sp_s<set>_c<config>`) and recorded next time.
- One submit call at a time (lock file next to the database).
- A job that ended without a result but left a finished OUTCAR is collected, not
  resubmitted (resubmitting would delete the finished output).
- `running` is set by the submit command from squeue, not by the job.
- The environment check runs the job's own setup (module purge/load, venv) and imports
  `collect_result`, so a job can't fail only after VASP has run.

### No migration for databases from before this change
No real data exists yet; an older database is reported as outdated and has to be built
anew.

## Individual jobs, no job arrays (2026-12-23)

### Cluster limits (JUSTUS 2, checked 2026-12-23)
| Limit | Value | Command |
|---|---|---|
| Jobs submitted per user (QOS `normal`, `admin`) | none | `sacctmgr show qos format=name,maxsubmitjobsperuser,maxjobsperuser` |
| Jobs running per user (QOS) | none | same |
| Jobs held by the scheduler (`MaxJobCount`) | 60000 | `scontrol show config \| grep -iE 'MaxArraySize\|MaxJobCount'` |
| Tasks per job array (`MaxArraySize`) | 1001 | same |
| Limits per user account (association) | not checked yet | `sacctmgr show assoc where user=$USER format=account,user,maxsubmit,maxjobs,grptres` |

### Decision
One SLURM job per structure, as in vasp_pipeline. Reasons: no per-user limit, and the
example needs 349 jobs (1060 with all path families) of roughly half an hour each
(`example_files/4x4x4`: 1641 s on 24 cores for the 56-atom cell), far below
`MaxJobCount`. An array would not lower the per-user count anyway (each task counts as a
job on most clusters), is limited to 1001 tasks, and would need `<array>_<task>` ids, a
task-to-folder list and new status/resubmit logic that vasp_pipeline doesn't have.
Arrays become worth it only for thousands of short jobs or when a cluster asks for them.

### `--max-jobs N` keeps at most N jobs of the set in the queue
Optional (default: submit everything). Each call submits only as many as are needed to
bring the set's queued + running jobs up to N, so repeated calls (by hand or cron) work
like an array's `%N` throttle. Use: first tests (`--max-jobs 1`), fair share, courtesy
to other users.

## Testing the whole pipeline without a cluster (2026-12-23)
`tests/pipeline_simulation.py` runs generation, registration, submission and collection
with the real inputs of `example_files/4x4x4` (INCAR with `ICHARG = 2`) on a fake cluster
(fake sbatch/squeue/sacct/scontrol/module and a fake VASP that writes a 55-atom OUTCAR
from the real one). Reason: everything except SLURM itself and VASP can be checked before
the first real job, including reruns, the lock and the job limit. Not covered: whether
`module` works inside a real batch job, and real run times.
