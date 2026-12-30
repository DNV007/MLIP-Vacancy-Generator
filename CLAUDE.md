# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo does

A vacancy-defect structure generator for materials science. Given a parent
crystal structure (POSCAR), it generates candidate defect structures for DFT
labelling and MLIP (machine-learned interatomic potential) training datasets:
raw or symmetry-deduplicated vacancy combinations, randomly rattled seeds
near each defect, and interpolated migration/hop-path images between a
vacancy and a candidate diffusing atom. It writes structure files (`.vasp`,
optionally `.extxyz`) plus metadata (CSV/JSON) describing every structure it
produced. The migration runner can also stage shared DFT reference files
(POTCAR/INCAR/KPOINTS) into the output tree — see `[dft_setup]` below — and
`ml_database.submit` submits one VASP single point per structure to SLURM (job
script generated from `[slurm]`); it does not generate per-structure INCAR/KPOINTS
content. Once a user has submitted VASP jobs
from the staged output tree, `vacancy_generator.dft_extraction` (see below)
parses the finished `vasprun.xml` results back into a separate results
table — everything past that (MLIP fitting, benchmarking) is still not
built (see `todo/next_steps.txt` for the roadmap).

The actual package lives in `vacancy_generator/`; the repo root also has
older standalone scripts (`generate_vacancy_structures_for_MLIP_datasetv3.py`,
`...v6.py`) and a separate `structure_generation/` helper that predate the
package and are not part of its import graph.

## Commands

Run all from the repo root (`/home/utzinator/Documents/Git/MLIP-Vacancy-Generator`).
There is no `pyproject.toml`/`setup.py` — this is not `pip install`-able;
run everything against the checked-out source with `PYTHONPATH`/cwd set to
the repo root.

```bash
# Interactive generator (prompts for every parameter)
python -m vacancy_generator
# or, from inside vacancy_generator/: python main.py

# Config-file-driven migration-path generation (no prompts, scriptable)
python -m vacancy_generator.migration_runner generate_migration_images.inp

# Submit the single points of a registered run to SLURM (same .inp; [database] +
# [slurm] required); --max-jobs N, --rerun-failed, --dry-run
python -m vacancy_generator.ml_database.submit generate_migration_images.inp

# Harvest finished VASP results (vasprun.xml) from a generation output tree,
# after the user has run the staged slurm jobs; writes dft_results.csv/.json
python -m vacancy_generator.dft_extraction.runner <output_dir>

# Run the pytest suite
python3 -m pytest tests/ -q

# Run a single test
python3 -m pytest tests/test_vacancy_generator.py::TestIO::test_structure_filename_base -q

# End-to-end smoke test (3 real pipeline runs against vacancy_generator/POSCAR,
# no pytest/assertions — just exercises unique/seeded/migration modes and prints progress)
python tests/simulation.py

# Whole standalone pipeline on a fake cluster (real POTCAR/INCAR/KPOINTS from
# example_files/4x4x4, ICHARG changed to 2; generation, DB, submit rounds, fake VASP,
# collect_result, checks). Default: the example as it is (symmetry_reduction = true,
# 63 structures, ~4 min, mostly the submit rounds); --full = symmetry_reduction = false
# (289 structures), --keep keeps the temp folder
python tests/pipeline_simulation.py

# Lint (ruff, no committed config — defaults apply). The plain check reports many
# UP findings from older code; the pyflakes rules are clean:
ruff check --select F vacancy_generator tests
```

Environments: `python_dependencies/create_conda_env.sh` (conda-forge) and
`python_dependencies/create_venv.sh` (venv + pip) install everything below; both
hold the same package list, so change them together.
`python_dependencies/create_venv_py3-13.sh` (user decision 2026-12-30: a separate
script, `create_venv.sh` stays as it is) makes a Python 3.13 venv (the cluster's
version; Python from `PYTHON_MODULE`, `python3.13` on PATH or uv) with the same
packages plus `numba>=0.61`, without which pip picks numba 0.53 for dscribe, which does not
build on 3.13; copy package-list changes there too. Everything passes on 3.13.18
(2026-12-30), see README.md, "Python 3.13".

Required packages: `pymatgen`, `numpy`. Optional: `ase` (enables `.extxyz`
export), `dscribe` (enables SOAP-based diversity pruning), `h5py` (needed only
by `ml_database/`, i.e. when `[database]` is enabled). Availability is
probed once in `_compat.py` (`ASE_ADAPTOR_AVAILABLE`, `ASE_IO_AVAILABLE`,
`DSCRIBE_AVAILABLE`) and checked everywhere else instead of re-importing.
`dscribe` does not import in the ASE env (its Numba needs NumPy <= 2.4, the env has
2.5), so the SOAP path is only tested with a stub. With numba 0.68 (the 3.13 venv) it
imports with NumPy 2.5.

`pytest tests/ -q`, `python tests/simulation.py` and `python tests/pipeline_simulation.py`
are green (695 tests pass; all 3 simulation cases complete; all pipeline checks pass).
Shared test code: `tests/helpers.py` (paths `REPO`/`POSCAR_PATH`/`OUTCAR_EXAMPLE`/
`INPUT_DIR`, `fake_potcar`, `write_inputs`, `write_inp`, `combo_context`, `query`/
`execute`; stdlib-only at import) and `tests/conftest.py` (session fixture
`poscar_structure`); single test files still run on their own. `tests/simulation.py`
calls the real entry points (`main._write_structures`,
`migration_runner.run_migration_from_config`) and checks their written output (~8 s; own `_require`, not
`assert`). If you change the `build_*_record` signatures in `io.py` or the
`MetadataRecord`/`ComboContext` shape in `records.py`, update `helpers.combo_context`
and the attribute access in the tests (`record.record_type`, not `record["record_type"]`).

## Workflow for every code change

Use agents for each step (user decision 2026-12-23):

1. **Pre-review**: an agent reads the affected code and the plan, and lists the files
   to change, open questions, risks and the tests needed. Open decisions go to the
   user before implementing.
2. **Implementation**: an agent implements the agreed plan, including tests.
3. **Review**: a separate agent reviews the diff (correctness, edge cases, closeness
   to vasp_pipeline, CLAUDE.md rules). The findings are fixed, then reviewed again
   if needed.
4. **Testing**: all test files in parallel, plus `tests/simulation.py` and
   `tests/pipeline_simulation.py` (see Commands; `PYTHONDONTWRITEBYTECODE=1`,
   `-p no:cacheprovider`).
5. **Documentation**: once everything is green, update `README*.md`, `CLAUDE.md`,
   `documentation/` (decisions and their reasons) and `todo/` (close or change the
   items).

The user commits; never commit or push without being asked.

## Architecture

### Two entry points, one shared pipeline

- **`main.py`** — interactive CLI (`python -m vacancy_generator`). Prompts
  the user through every choice (mode, defect recipe, supercell, rattling,
  migration parameters, SOAP pruning) via `input_helpers.py`, then drives
  generation through `_write_structures` (raw/unique/seeded/mlip modes) or
  `_write_migration_paths` (migration mode).
- **`migration_runner.py`** — non-interactive, `.inp`-file-driven entry
  point (`python -m vacancy_generator.migration_runner <file>.inp`) for
  scripted/repeatable migration-path generation. Delegates config parsing
  to `config.py` (see `README_inputfile.md` for the full key reference) and
  calls into the same underlying migration-building code as `main.py`'s
  migration mode.

Both entry points converge on the same lower-level modules — there is no
separate logic path per entry point beyond argument sourcing (prompts vs.
config file). `main.py`'s interactive prompts have no equivalent of
`config.py`/`[dft_setup]` — DFT reference-file staging is currently
`migration_runner`-only.

### `config.py`: typed `.inp` parsing

`MigrationRunConfig.from_inp_file()` turns the `.inp` file into one frozen
dataclass, range-checked once in `_validate()`. Parsing never touches the files
the config points to. `[dft_setup]` becomes an `Optional[DftSetup]` holding only
`input_dir`; it is `None` when the section is absent or `enabled = false`.
`[slurm]` becomes an `Optional[SlurmSetup]` (keys named as in vasp_pipeline's
`pipeline.inp`; only `ml_database.submit` reads it, which requires `vasp_module`).
All values go through `_read`: a wrong type or a bare `%` gives a one-line `ValueError`
naming `[section] key`. `SlurmSetup` fallbacks are its dataclass defaults, so a new
field needs a default.

### Single-point inputs: `file_input_package/` + `single_point_inputs.py`

The shared VASP inputs come from a folder for now and from the database later
(see `todo/TODO.txt`), so source and staging are separate:

- **`single_point_inputs.SinglePointInputs`** holds file *contents* (INCAR,
  POTCAR, optional KPOINTS), not paths. The job script is not an input: `submit`
  generates it per structure folder; a `single_point.job` in `input_dir` is ignored
  with a warning. It requires a
  `KSPACING` line in the INCAR if there is no KPOINTS. `stage(output_dir)` writes
  each file once into `output_dir` and adds a **relative** symlink (`../INCAR`) to
  every structure subfolder, so the output tree can be moved or copied.
- **`file_input_package.load_single_point_inputs(input_dir)`** builds that object
  from a folder with exactly those file names. A database loader should return
  the same object; only the one call in `migration_runner.py` then changes.
- The runner loads the inputs before writing anything, so missing files abort
  the run without leaving output behind.
- **`dft_input_check.py` checks, never fixes** (atoms are not reordered; the POTCAR
  is only linked). `check_dft_inputs` runs before `ensure_directory` (working
  structure + recipe), `check_written_structures` after generation and before
  staging/registration (every folder's `POSCAR`). Rules: POTCAR blocks = species
  blocks (no headers is an error), MAGMOM count = vacancy-cell atoms (too many is an
  error too), no duplicate tags, no NELECT, ICHARG only 0/2, no ISTART 1/2/3, NSW 0 /
  IBRION -1 if set, LDAUL/U/J one value per POTCAR block, readable numbers/logicals
  (first token). All problems go into one `DftInputError`. With `[dft_setup]` or
  `[database]` the runner refuses an `output_dir` that already holds structure
  folders or staged files (`check_output_dir_unused`, `FileExistsError`). `main()`
  prints these and the input-loading/`.inp` `ValueError`s and exits 1. The parsers it uses are copied from vasp_pipeline into `vasp_files.py`
  (origin header there). The example `input_files/POTCAR` is a dummy, so the example
  run stops at this check on purpose; tests write a fake POTCAR with `TITEL` lines.

### `dft_extraction/`: harvesting finished VASP results

A separate subpackage, run independently and later than everything above —
after a user has taken the staged output tree, submitted VASP single-point
jobs from each per-structure subfolder, and those jobs have finished.
`python -m vacancy_generator.dft_extraction.runner <output_dir>` walks
`output_dir` **one level deep**: every immediate subdirectory that has a
matching `<subfolder>.json` sidecar (the generation-time metadata record
`main.py`/`migration_runner.py` already wrote there) is treated as one
structure; subdirectories without one are silently skipped rather than
treated as failed calculations.

- **Results are a separate table, not merged into the generation-time
  CSV/JSON.** `dft_results.csv`/`.json` are written fresh into `output_dir`,
  joined to the generation metadata only by the `poscar_file` key — read
  verbatim from the sidecar JSON (`extract.read_join_key`), never
  reconstructed from folder names. This was a deliberate choice over
  updating the existing rows in place: the generation output is a completed
  artifact by the time extraction runs, DFT jobs finish at different times,
  and two keyed tables is literally the shape a future SQL schema takes
  (see "Where things are heading" below) — no rework needed at that point.
- **`DftResultRecord`** (`dft_extraction/records.py`) is a plain dataclass,
  deliberately *not* part of the `MetadataRecord` hierarchy in `records.py`
  — it only reuses that module's `_sanitise()` helper so its own `to_dict()`
  follows the same numpy-free-flattening convention and drops straight into
  the existing `save_metadata_csv`/`save_json` from `io.py` (those two
  functions duck-type on `hasattr(obj, "to_dict")` rather than
  `isinstance(_, MetadataRecord)` specifically so unrelated record types
  like this one can reuse them). It has its own hand-maintained
  `DFT_FIELD_ORDER`, passed via `save_metadata_csv`'s `field_order` param —
  `_METADATA_FIELD_ORDER` itself is untouched.
- **`status` vs. `converged` are deliberately separate fields.** `status`
  (`"ok"`/`"missing"`/`"unparsable"`/`"unconverged"`) is job state; `converged`
  is strictly the physical question of whether the SCF loop reached `EDIFF`
  (`Vasprun.converged_electronic`). `extract_one` always returns a record —
  a missing or malformed `vasprun.xml` becomes a row with an explanatory
  `error` string instead of raising, so an incomplete/failed slurm job stays
  visible in the output table rather than silently vanishing. The only case
  `extract_one` raises is an unusable sidecar JSON itself (no `poscar_file`
  key), since without a join key no meaningful row can be produced;
  `runner.extract_all` catches that specifically and continues.
- **Uses pymatgen's `Vasprun`, not ASE**, even though `ase` is available
  elsewhere in this repo for `.extxyz` export. `Vasprun` exposes
  `converged_electronic`, `.parameters` (`EDIFF`/`SIGMA`), and
  `ionic_steps[-1]["e_fr_energy"]`/`["forces"]`/`["stress"]` directly, all
  needed for the convergence check; pymatgen is also already this repo's
  hard dependency (see Commands above), so this avoids making `ase` a hard
  dependency for one submodule while `_compat.py` treats it as optional
  everywhere else. `e_fr_energy` (VASP's TOTEN / force-consistent free
  energy) is deliberately used as `energy_eV`, not the sigma→0 extrapolated
  energy — the reasoning being that VASP forces are the analytic gradient of
  TOTEN, not of the extrapolated energy, and MLIP training (MACE/ACE) wants
  the energy/forces gradient-consistent. With Gaussian smearing (`ISMEAR=0`,
  the smearing this repo's calculations use) the two energies do differ
  non-trivially, unlike tetrahedron-method (`ISMEAR=-5`) runs where the
  entropy term is zero and the distinction is moot.
- **Forces are never stored inline** in `DftResultRecord`/the CSV — an Nx3
  array in one cell isn't readable and is exactly the kind of column a SQL
  migration would normalize out anyway. `extract_one` writes them to a
  per-structure `dft_forces.json` sidecar (inside `structure_dir`, alongside
  `vasprun.xml`) and stores only the relative path in `forces_file`. That
  path is derived from `structure_dir`'s own location, not from
  `poscar_file`'s directory component — the two are not guaranteed to match
  (see the `poscar_file`-read-verbatim point above), so deriving it from the
  wrong one would silently point `forces_file` at a file that doesn't exist.
- The sidecar-write and all `Vasprun` parsing happen inside one `try/except`
  in `extract_one` — a failure at either step downgrades the row to
  `status="unparsable"` with an `error` message rather than raising, keeping
  `extract_all`'s contract that one bad structure never aborts the whole run.

### `ml_database/`: writing the two ML tables (SQLite)

Writes generator output and DFT results into `ml_training_sets` and
`ml_training_configuration` (schema: `standalone_database/`, decisions:
`documentation/database_decisions.md`, "Writing the database").

- **Copied, not imported, from vasp_pipeline** (`../convergence_calcs/vasp_workflow_refactor`):
  `outcar.py`, `cost.py`, `slurm.py`, `vasp_version.py`, `logging_setup.py`, the
  environment checks in `precheck.py`, the job template / `_action` in `submit.py` and
  the connection part of `db_interface.py` (`_connect`, `_transaction`, `read_only`). Each
  has a header naming its origin and changes. Keep them close to the originals; this
  module is to be merged into that pipeline, where the copies become imports.
- **All SQL in `db_interface.py`**, typed frozen dataclasses, one transaction per write
  (`BEGIN IMMEDIATE`, rollback journal, 60 s busy timeout, foreign keys on).
- **Rows are created at generation time**: with `[database]` in the `.inp`,
  `migration_runner` checks the `set_name` before writing anything, then
  `register.register_output_dir` writes the set plus one `pending` row per structure in
  one transaction and leaves `<output_dir>/ml_database.json` (db path + set id). The
  runner always writes the defect-free cell to `<output_dir>/base_structure.vasp`
  (`io.BASE_STRUCTURE_FILE`; `register.py` imports it, so `ml_database` depends on the
  generator's `io` module — keep in mind for the merge).
- **Submission** (`submit.py`, adapted from vasp_pipeline's
  `single_point/run_single_point.py`; env checks in `precheck.py`, copied from its
  `core/precheck.py`): `python -m vacancy_generator.ml_database.submit <run.inp>` takes
  a flock on `<db_path>.submit.lock`, finds the set by `set_name`, runs the
  environment / database / folder checks (the job's python is tested by running the
  job's real preamble; any error: nothing submitted), lists the user's queue once
  (`squeue -u`), then goes through the rows in `config_index` order (each re-read)
  with an `_action` table (completed: skip; job still in SLURM: skip, pending ->
  running, release if held; job ended + finished OUTCAR: collect in-process; job
  ended otherwise: resubmit; pending without job: submit; failed/cancelled: only with
  `--rerun-failed`). A submission is `sbatch --hold` -> ONE transaction
  (`record_submission(..., reset=rerun)`) -> `scontrol release`; a queued job whose
  name (`vasp_sp_s<set>_c<config>`) the row does not know is recorded, not
  resubmitted. `--max-jobs N` caps the set's jobs in SLURM (pending incl. held +
  running, counted from the squeue snapshot by job id / name): a call submits at most
  N minus that (reruns count), so repeated / cron calls top the queue up to N.
  Individual jobs, no job arrays (user decision 2026-12-23; JUSTUS 2 has no per-user
  QOS job limit, MaxJobCount 60000, MaxArraySize 1001; see README_inputfile.md).
  `slurm.py` stays verbatim: `--hold`, release and the queue listing live in submit.py.
- **Each job writes its own result**: the generated `single_point.job` runs
  `python3 -m vacancy_generator.ml_database.collect_result --calc-dir ... --db-path ...
  --vasp-exit $VASP_EXIT` after VASP; it finds the row by the resolved
  `calculation_dir` and parses the OUTCAR (energies, forces, stress, SCF, cost,
  gzipped OUTCAR). Exit 1 on errors, 2 if not `completed`, as in vasp_pipeline.
- `arrays.py`: stress kB -> eV/Å^3 in the ASE convention, `.npy` float64 blobs, and the
  (provisional) HDF5 structure layout. Atom order is never changed.
- `dft_extraction/` (pymatgen, CSV/JSON) predates this and overlaps with it; whether
  to keep it is open (`todo/database.md`).

### Generation pipeline (conceptual flow)

1. **`recipe.py`** parses a defect recipe (`"Mg:1, Se:2"`) into removal
   counts and enumerates every raw combination of parent-structure site
   indices satisfying it.
2. **`symmetry.py`** builds the parent structure's symmetry operations,
   canonicalizes each raw combination to a symmetry-invariant representative,
   and hashes it — this is the mechanism for **exact** deduplication ("are
   these two vacancy patterns identical under parent symmetry?"). This is
   distinct from and unrelated to SOAP-based diversity pruning.
   It also holds `ParentSymmetry` (operations `ops[k]` together with their site
   maps `maps[k]`, from `build_parent_symmetry`), `combo_stabilizer` (operations
   that keep a vacancy set), and for the migration symmetry reduction
   `StructureDuplicateFilter` (structure-level duplicate check: hash shortcut for
   tolerances >= 0.02 Å, sorted pair distances, then `StructureMatcher`) with
   `stol_for_tolerance` (Å tolerance -> `stol = tol / (V/N)^(1/3)`).
3. **`structure_ops.py`** removes sites to build the defect structure,
   classifies vacancy topology (single vs. cluster), rattles atoms near
   vacancies, and applies a minimum-interatomic-distance sanity filter
   (`structure_passes_min_distance_filter`: pair minimum =
   max(`distance_floor`, `distance_scale` × (r_A + r_B))). Since 2026-12-24 it
   checks every structure before it is written, not only rattled copies: unrattled
   path images (`_MigrationWriter.passes_distance_filter`) and base structures
   (`_check_base_structure`, all modes) too. A failing unrattled structure prints one
   warning (`_distance_warning`: atom pair, distance, allowed minimum, "the DFT
   calculation may crash"), gets no folder (so no DB row), is kept as a
   `rejected_<type>` record and its rattled copies are skipped; a rejected base also
   rejects the combination's start images (`rejected_starts`, no repeated warning).
   Counters in `summary.json`: `README_inputfile.md`, "Distance filter".
4. **`diversity.py`** optionally down-selects a large candidate set: either
   a random cap, or (if `dscribe`+`ase` are available) defect-local SOAP
   descriptors evaluated at the removed-site positions with farthest-point
   sampling, to keep a diverse subset instead of every duplicate-adjacent
   candidate.
5. **`migration.py`** (migration mode only) finds same-species atoms near
   a vacancy as hop candidates, enumerates source→vacancy assignments, and
   interpolates path images (linear, or curved through a tetrahedral/
   octahedral interstitial pocket) with an optional perpendicular
   saddle-point shift.
   **`migration_symmetry.py`** (only with `[migration] symmetry_reduction = true`,
   default false = POSCARs/folders/seeds byte-identical to before, metadata/summary
   gain new keys; user decisions 2026-12-24) plans before anything is written which
   paths are written and over which part of the path. `reduce_migration_paths` groups
   hops into classes under the operations that keep the vacancy set (index orbits)
   and merges classes when an operation maps one hop's curve reversed onto another
   (e.g. screw/glide). Equivalent hops' paths are defined as the symmetry image of the
   representative's (bump and pocket point included, since the per-hop bump heuristic
   is not symmetric). `max_assignments` applies to the merged classes. Path reduction
   is a generic check, not a hard-coded half: every operation that maps the hop's
   (vacancy, source) pairs onto themselves with vacancy and source swapped induces
   t -> 1 - t, verified on the curve; the verified maps form a group
   (`close_time_group`), `fundamental_segment` gives the smallest `[0, t_max]`, and
   the `path_images` points are spread over it. Without enough symmetry t_max = 1.
   Shifts t -> t + b (multi-hop paths) raise NotImplementedError. A whole path is
   dropped only if it maps completely onto a kept path. `main._plan_migration_paths`
   enumerates (uncapped, bound `MAX_ENUMERATED_ASSIGNMENTS` = 10,000 in
   `migration.py`) and reduces all combinations before the first folder (path
   numbering for the option on and off: `migration_symmetry.enumerate_paths`);
   `_write_migration_paths` then only verifies with the structure check
   (`StructureDuplicateFilter`, `symmetry_tolerance_A`, default 0.1 Å;
   `_verify_time_group` / `_same_sites` site by site): reduced path maps onto the rest
   (else full path), start image = base (no own folder, the base gets a `notes`
   entry; its rattled copies are kept), end image = start (then skipped with its
   seeds). Nothing is merged image by image. Each path structure gets
   `symmetry_multiplicity` (hop class size x t-orbit size; record field, `.json`,
   metadata, DB column; NULL without the option and for bases) and `path_t_max`
   (metadata/summary only). Decisions: `documentation/database_decisions.md`,
   "Symmetry reduction"; key reference: `README_inputfile.md`. The interactive
   migration mode asks for both (prompt "Reduce migration paths by symmetry?",
   default no).
6. **`records.py`** + **`io.py`** turn each generated structure into a
   metadata record and write it to disk (see below).
7. **`reporting.py`** aggregates the written records into `summary.json`
   and `report.json`, and prints the terminal run summary
   (`write_run_outputs`, shared by `main.py` and `migration_runner.py`).

`structure_utils.py` holds the shared low-level geometry helpers (fractional
coordinate wrapping, minimum-image distances, supercell-size proposals) used
throughout the pipeline.

### Metadata records: `records.py` / `io.py` split

This is the part most likely to need attention when adding a new field or a
new record type:

- **`records.py`** defines the record dataclass hierarchy — pure,
  numpy-free, no file I/O — plus `ComboContext`:
  - `MetadataRecord` → `BaseRecord` → `SeedRecord`
  - `BaseRecord` → `MigrationRecord` → `MigrationSeedRecord`
  - All `@dataclass(kw_only=True)`, so required fields can be added at any
    level without tripping Python's "non-default field after a default
    field" ordering rule. Fields genuinely inapplicable to a record type
    (e.g. `path_index` on a `BaseRecord`) default to `None` rather than a
    fake `""`/`0` sentinel — `to_dict()` then omits/nulls them correctly in
    JSON, and CSV renders `None` as an empty string.
  - `ComboContext` is a frozen dataclass bundling the ~9 values that are
    constant across every record built for one vacancy combination in a
    single loop iteration (`class_label`, `combo`, `canonical_combo`,
    `combo_hash`, `removed_species`, `removed_frac_coords`,
    `vacancy_topology`, `scaling`, `sampling_seed`). Its `common_fields()` method returns the
    shared metadata dict every builder needs, avoiding re-deriving/re-passing
    the same values at each of the ~6 builder call sites per loop iteration.
- **`io.py`** holds the four builder functions (`build_base_record`,
  `build_seed_record`, `build_migration_record`, `build_migration_seed_record`)
  — each takes a `ComboContext` plus its own distinguishing fields — and the
  file-writing/serialisation layer (`write_poscar`, `maybe_write_extxyz`,
  `save_metadata_csv`, `save_json`). `save_metadata_csv`/`save_json` accept
  either record dataclass instances or plain dicts (needed because SOAP
  distance-report rows in `reporting.py` are still plain dicts) and convert
  via `.to_dict()` at the serialisation boundary — nothing upstream of that
  boundary needs to know CSV/JSON exist.
- `_METADATA_FIELD_ORDER` in `io.py` is a hand-maintained list controlling
  CSV column order; it is **not** derived from the dataclass fields, so a
  new field added to `records.py` needs a corresponding entry here or it
  will sort to the end of the CSV instead of its intended position.

`main.py`'s two orchestration loops (`_write_structures`,
`_write_migration_paths`) build one `ComboContext` per vacancy combination
(`_make_combo_context`) and pass it into every builder call for that iteration.
Writing a structure plus its record goes through `_write_record` /
`_write_base_structure`. The writer code still lives in `main.py`
(`migration_runner` imports `main._write_migration_paths`); moving it out is an open
cleanup in `todo/numerical_core.md`.

Open work is tracked in `todo/`: `MVP.md` (current scope: the standalone module must
work for the example input; later it becomes a module of vasp_pipeline, so design for
that; check it before starting new work), `TODO.txt` (scope and status), `numerical_core.md`
(structure-generation bugs by priority, deferred cleanups), `database.md` (ML tables,
writing results). Check `numerical_core.md` before a broader refactor pass in this
area, since it may already list the issue. Database decisions and their reasons are in
`documentation/database_decisions.md`; the 2026-12-24 simplification review
(what was left and why) in `documentation/code_simplification_2026-12-24.md`.
`README.md` is the user-facing overview (install, workflow, layout); the guide to
the old v3 script is kept in `documentation/legacy_v3_script_guide.md`.

### Where things are heading

`todo/next_steps.txt` documents the intended larger pipeline (this generator is
step 1 of 5). DFT calculation setup (POTCAR/INCAR/KPOINTS/SLURM staging,
`[dft_setup]`) and a first cut of data extraction (`dft_extraction/`, above)
are now built; isolated-atom reference energies, MLIP generation, and
benchmarking are still unbuilt. Also noted there: metadata records are
eventually meant to be written into a proper database rather than CSV/JSON
(the `dataset_type` field — train/validation/test split label, currently
always `"unassigned"` — exists for this future use and needs an actual
assignment strategy, e.g. a Pareto-style split function). The generation
metadata and `dft_extraction`'s results table are already two separate
CSV/JSON tables joined by `poscar_file` specifically so that migration is a
matter of pointing both at SQL tables with a foreign key, not a schema
redesign. Keep this direction in mind when touching `records.py`/`io.py`/
`dft_extraction/records.py`: the dataclass + `to_dict()` boundary was chosen
specifically so a future SQL-writing layer can consume the same objects
without another metadata-modeling rewrite.
